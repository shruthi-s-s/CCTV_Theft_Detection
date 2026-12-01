
import argparse
import hashlib
import json
import random
import shutil
from collections import deque
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

from torch.utils.data import Dataset, DataLoader

from theft_detection import (
    ObjectDetector,
    Tracker,
    FeatureExtractor,
    FEATURE_SIZE,
    SEQUENCE_LENGTH,
    POSE_MODEL,
    FEATURE_MODEL
)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
DATA = ROOT / "training_data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CACHE = DATA / "feature_cache"

MANIFEST = DATA / "expanded_manifest.json"
TEST_MANIFEST = RESULTS / "test_manifest.json"

SEED = 42
EPOCHS = 60
PATIENCE = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

MAX_WINDOWS_PER_VIDEO = 160
WINDOW_STRIDE = 4
CACHE_VERSION = "v3"

EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv"
}

CLASSES = {
    0: "normal",
    1: "shoplifting"
}


def file_hash(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )

    temp.replace(path)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def get_videos(folder):
    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(folder)

    return sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )


def prepare_dataset():

    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    if MANIFEST.exists():
        print("Expanded dataset manifest already exists.")
        print("Existing split preserved.")
        return read_json(MANIFEST)

    rng = random.Random(SEED)

    grouped = {}

    print("Scanning complete dataset...")

    for label, name in CLASSES.items():

        videos = get_videos(DATASET / name)

        print(name, "videos:", len(videos))

        for index, path in enumerate(videos, 1):

            digest = file_hash(path)

            grouped.setdefault(digest, []).append({
                "path": path.relative_to(ROOT).as_posix(),
                "label": label,
                "sha256": digest
            })

            if index % 50 == 0:
                print("Scanned:", index, "/", len(videos))

    excluded = set()

    input_video = ROOT / "videos" / "input.mp4"

    if input_video.exists():
        excluded.add(file_hash(input_video))

    previous_test = set()

    if TEST_MANIFEST.exists():

        old_test = read_json(TEST_MANIFEST)

        previous_test.update(
            item["sha256"] for item in old_test
        )

        backup = RESULTS / "previous_test_manifest.json"

        if not backup.exists():
            shutil.copy2(TEST_MANIFEST, backup)

    previous_training = set()

    old_manifest = DATA / "manifest.json"

    if old_manifest.exists():

        for item in read_json(old_manifest):

            if item.get("sha256"):
                previous_training.add(item["sha256"])

            source = Path(item.get("source", ""))

            if source.is_file():
                previous_training.add(file_hash(source))

    for split in ["train", "val"]:

        for name in ["normal", "suspicious"]:

            folder = DATA / split / name

            if folder.exists():

                for path in get_videos(folder):
                    previous_training.add(file_hash(path))

    if previous_training & previous_test:
        raise RuntimeError(
            "Previous training/test overlap detected."
        )

    unique = {0: [], 1: []}
    duplicates = 0
    conflicts = 0

    for digest, entries in grouped.items():

        if digest in excluded:
            continue

        labels = {item["label"] for item in entries}

        if len(labels) != 1:
            conflicts += 1
            continue

        item = entries[0]

        unique[item["label"]].append(item)

        duplicates += len(entries) - 1

    manifest = []

    for label, entries in unique.items():

        rng.shuffle(entries)

        total = len(entries)

        target_test = round(total * TEST_RATIO)
        target_val = round(total * VAL_RATIO)

        reserved_test = [
            item for item in entries
            if item["sha256"] in previous_test
        ]

        old_training = [
            item for item in entries
            if item["sha256"] in previous_training
        ]

        fresh = [
            item for item in entries
            if item["sha256"] not in previous_test
            and item["sha256"] not in previous_training
        ]

        additional_test = max(
            0, target_test - len(reserved_test)
        )

        if len(fresh) < additional_test + target_val:
            raise RuntimeError(
                "Insufficient fresh videos for held-out splits."
            )

        test = reserved_test + fresh[:additional_test]

        remaining = fresh[additional_test:]

        val = remaining[:target_val]

        train = old_training + remaining[target_val:]

        for split, selected in [
            ("train", train),
            ("val", val),
            ("test", test)
        ]:

            for item in selected:

                record = dict(item)
                record["split"] = split
                manifest.append(record)

            print(
                f"{split}/{CLASSES[label]}: "
                f"{len(selected)} videos"
            )

    hashes = [item["sha256"] for item in manifest]

    if len(hashes) != len(set(hashes)):
        raise RuntimeError("Duplicate split entries.")

    save_json(MANIFEST, manifest)

    test_entries = [
        item for item in manifest
        if item["split"] == "test"
    ]

    save_json(TEST_MANIFEST, test_entries)

    print("\nDataset preparation completed.")
    print("Eligible unique videos:", len(manifest))
    print("Duplicates excluded:", duplicates)
    print("Conflicting labels excluded:", conflicts)
    print("Training manifest:", MANIFEST)
    print("Test manifest:", TEST_MANIFEST)

    return manifest


def validate_manifest(manifest):

    seen = set()

    for item in manifest:

        path = ROOT / item["path"]

        if not path.is_file():
            raise FileNotFoundError(path)

        digest = file_hash(path)

        if digest != item["sha256"]:
            raise RuntimeError(
                f"Video changed: {path}"
            )

        if digest in seen:
            raise RuntimeError(
                f"Duplicate video: {path}"
            )

        seen.add(digest)

    for split in ["train", "val", "test"]:

        labels = {
            item["label"]
            for item in manifest
            if item["split"] == split
        }

        if labels != {0, 1}:
            raise RuntimeError(
                f"Both classes required in {split}"
            )


def extract_video(path, detector, extractor):

    tracker = Tracker()

    histories = {}
    last_seen = {}
    sequences = []

    rng = random.Random(SEED)
    total_windows = 0

    with av.open(str(path)) as source:

        for frame_id, frame in enumerate(
            source.decode(video=0)
        ):

            rgb = frame.to_ndarray(format="rgb24")

            detections = detector.detect(rgb)

            tracks = tracker.update(
                detections, frame_id
            )

            visible = [
                track for track in tracks
                if track["last_seen"] == frame_id
                and track["hits"] >= 2
            ]

            for track in visible:

                pid = track["id"]

                history = histories.setdefault(
                    pid,
                    deque(maxlen=SEQUENCE_LENGTH)
                )

                if frame_id - last_seen.get(pid, -2) > 1:
                    history.clear()

                last_seen[pid] = frame_id

                features = extractor.extract(rgb, track)

                if features is None:
                    history.clear()
                    continue

                history.append(features)

                if len(history) != SEQUENCE_LENGTH:
                    continue

                if frame_id % WINDOW_STRIDE != 0:
                    continue

                sequence = np.stack(history).astype(
                    np.float16
                )

                total_windows += 1

                # Reservoir sampling:
                # limit memory without ignoring the end of a video.
                if len(sequences) < MAX_WINDOWS_PER_VIDEO:

                    sequences.append(sequence)

                else:

                    index = rng.randrange(total_windows)

                    if index < MAX_WINDOWS_PER_VIDEO:
                        sequences[index] = sequence

            for pid in list(last_seen):

                if frame_id - last_seen[pid] > 150:

                    last_seen.pop(pid, None)
                    histories.pop(pid, None)

    if not sequences:

        return np.empty(
            (0, SEQUENCE_LENGTH, FEATURE_SIZE),
            dtype=np.float16
        )

    return np.asarray(
        sequences, dtype=np.float16
    )


def feature_signature():

    value = "|".join([
        CACHE_VERSION,
        file_hash(POSE_MODEL),
        file_hash(FEATURE_MODEL),
        str(FEATURE_SIZE),
        str(SEQUENCE_LENGTH),
        str(WINDOW_STRIDE),
        str(MAX_WINDOWS_PER_VIDEO)
    ])

    return hashlib.sha256(
        value.encode()
    ).hexdigest()[:16]


def prepare_features(
    manifest, detector, extractor
):

    CACHE.mkdir(parents=True, exist_ok=True)

    signature = feature_signature()

    selected = [
        item for item in manifest
        if item["split"] in ["train", "val"]
    ]

    records = []
    failures = []

    for index, item in enumerate(selected, 1):

        path = ROOT / item["path"]

        cache_path = CACHE / (
            f"{signature}_{item['sha256']}.npy"
        )

        print(
            f"[{index}/{len(selected)}] "
            f"{item['split']} | {path.name}"
        )

        try:

            if cache_path.exists():

                features = np.load(
                    cache_path,
                    mmap_mode="r",
                    allow_pickle=False
                )

                print("Using cached features.")

            else:

                features = extract_video(
                    path, detector, extractor
                )

                temp = cache_path.with_suffix(".tmp")

                with temp.open("wb") as file:
                    np.save(file, features)

                temp.replace(cache_path)

            if len(features) == 0:

                failures.append({
                    "video": item["path"],
                    "reason": "No usable person sequences"
                })

                print("No usable sequences.")
                continue

            record = dict(item)

            record["cache"] = str(cache_path)
            record["windows"] = len(features)

            records.append(record)

            print("Windows:", len(features))

        except Exception as error:

            failures.append({
                "video": item["path"],
                "reason": str(error)
            })

            print("FAILED:", error)

    save_json(
        RESULTS / "feature_extraction_report.json",
        {
            "usable_videos": len(records),
            "failed_videos": failures,
            "records": records
        }
    )

    return records


class VideoBagDataset(Dataset):

    def __init__(self, records, split):

        self.records = [
            item for item in records
            if item["split"] == split
        ]

        if not self.records:
            raise RuntimeError(
                f"No usable videos in {split}"
            )

        if {r["label"] for r in self.records} != {0, 1}:
            raise RuntimeError(
                f"Both classes required in {split}"
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        item = self.records[index]

        windows = np.load(
            item["cache"],
            allow_pickle=False
        ).astype(np.float32)

        return (
            torch.from_numpy(windows),
            torch.tensor(item["label"], dtype=torch.long)
        )


def collate_bags(batch):

    return batch


class ActionClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.projection = nn.Sequential(
            nn.LayerNorm(FEATURE_SIZE),
            nn.Linear(FEATURE_SIZE, 128),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(64, 2)
        )

    def forward(self, x):

        x = self.projection(x)

        x, _ = self.lstm(x)

        return self.classifier(x[:, -1, :])


def bag_logits(model, windows):

    logits = model(windows)

    suspicious_margin = (
        logits[:, 1] - logits[:, 0]
    )

    # Multiple-instance learning:
    # positive video labels do not imply
    # every person or every window is suspicious.
    k = max(
        1,
        int(np.ceil(len(windows) * 0.10))
    )

    top_scores = torch.topk(
        suspicious_margin, k
    ).values

    score = top_scores.mean()

    return torch.stack([
        torch.zeros_like(score),
        score
    ])


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    tp = int(np.sum(
        (actual == 1) & (predicted == 1)
    ))

    tn = int(np.sum(
        (actual == 0) & (predicted == 0)
    ))

    fp = int(np.sum(
        (actual == 0) & (predicted == 1)
    ))

    fn = int(np.sum(
        (actual == 1) & (predicted == 0)
    ))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-8)
    )

    f2 = (
        5 * precision * recall
        / max(4 * precision + recall, 1e-8)
    )

    return {
        "accuracy": (tp + tn) / max(len(actual), 1),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "f2": f2,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


def validate_model(model, dataset):

    model.eval()

    actual = []
    scores = []

    with torch.no_grad():

        for windows, label in dataset:

            logits = bag_logits(model, windows)

            score = torch.softmax(
                logits, dim=0
            )[1].item()

            actual.append(label.item())
            scores.append(score)

    predicted = (
        np.asarray(scores) >= 0.50
    ).astype(int)

    return calculate_metrics(actual, predicted)


def train_classifier(overwrite=False):

    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    model_path = MODELS / "action_classifier.pt"
    onnx_path = MODELS / "action_classifier.onnx"

    if (
        model_path.exists() or onnx_path.exists()
    ) and not overwrite:

        print("Existing trained model found.")
        print("Use --train --overwrite to retrain.")
        return

    manifest = prepare_dataset()

    validate_manifest(manifest)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    detector = ObjectDetector()
    extractor = FeatureExtractor()

    records = prepare_features(
        manifest, detector, extractor
    )

    train_data = VideoBagDataset(records, "train")
    val_data = VideoBagDataset(records, "val")

    loader = DataLoader(
        train_data,
        batch_size=min(BATCH_SIZE, 4),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_bags
    )

    model = ActionClassifier()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    counts = torch.tensor([
        sum(
            r["label"] == label
            for r in train_data.records
        )
        for label in [0, 1]
    ], dtype=torch.float32)

    weights = counts.sum() / (
        2 * counts.clamp(min=1)
    )

    # Moderate additional weight for missed suspicious videos.
    weights[1] *= 1.25

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    best_score = -1.0
    best_state = None
    stale_epochs = 0
    history = []

    checkpoint = MODELS / "training_checkpoint.pt"

    fingerprint = hashlib.sha256(
        json.dumps(
            manifest,
            sort_keys=True
        ).encode()
    ).hexdigest()

    fingerprint += feature_signature()

    start_epoch = 0

    if checkpoint.exists():

        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        if state.get("fingerprint") == fingerprint:

            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])

            best_state = state["best_state"]
            best_score = state["best_score"]
            stale_epochs = state["stale_epochs"]
            history = state["history"]

            start_epoch = state["epoch"] + 1

            print("Resuming from epoch", start_epoch + 1)

    for epoch in range(start_epoch, EPOCHS):

        if stale_epochs >= PATIENCE:
            break

        model.train()

        losses = []

        for batch in loader:

            optimizer.zero_grad()

            predictions = []
            labels = []

            for windows, label in batch:

                predictions.append(
                    bag_logits(model, windows)
                )

                labels.append(label)

            logits = torch.stack(predictions)
            labels = torch.stack(labels)

            loss = criterion(logits, labels)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            optimizer.step()

            losses.append(loss.item())

        metrics = validate_model(
            model, val_data
        )

        score = (
            0.70 * metrics["f2"]
            + 0.30 * metrics["specificity"]
        )

        scheduler.step(score)

        record = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            **metrics
        }

        history.append(record)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {record['loss']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.2%} | "
            f"Precision: {metrics['precision']:.2%} | "
            f"Recall: {metrics['recall']:.2%} | "
            f"F1: {metrics['f1']:.2%} | "
            f"F2: {metrics['f2']:.2%}"
        )

        if score > best_score + 0.0001:

            best_score = score

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            stale_epochs = 0

        else:

            stale_epochs += 1

        temp_checkpoint = checkpoint.with_suffix(".tmp")

        torch.save({
            "fingerprint": fingerprint,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_state": best_state,
            "best_score": best_score,
            "stale_epochs": stale_epochs,
            "history": history
        }, temp_checkpoint)

        temp_checkpoint.replace(checkpoint)

        save_json(
            RESULTS / "training_history.json",
            history
        )

        if stale_epochs >= PATIENCE:

            print("Early stopping activated.")
            break

    if best_state is None:
        raise RuntimeError("No trained checkpoint available.")

    model.load_state_dict(best_state)
    model.eval()

    dummy = torch.zeros(
        1, SEQUENCE_LENGTH, FEATURE_SIZE
    )

    temporary_onnx = (
        MODELS / "action_classifier_new.onnx"
    )

    torch.onnx.export(
        model,
        dummy,
        str(temporary_onnx),
        input_names=["sequence"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False
    )

    session = ort.InferenceSession(
        str(temporary_onnx),
        providers=["CPUExecutionProvider"]
    )

    actual = session.run(
        None,
        {"sequence": dummy.numpy()}
    )[0]

    with torch.no_grad():
        expected = model(dummy).numpy()

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-3,
        atol=1e-4
    )

    for path in [model_path, onnx_path]:

        if path.exists():

            backup = path.with_name(
                path.stem + "_backup" + path.suffix
            )

            if not backup.exists():
                shutil.copy2(path, backup)

    torch.save(model.state_dict(), model_path)

    temporary_onnx.replace(onnx_path)

    # Old calibration cannot be reused for a new classifier.
    settings = MODELS / "action_settings.json"

    if settings.exists():
        settings.unlink()

    save_json(
        RESULTS / "training_report.json",
        {
            "training_videos": len(train_data),
            "validation_videos": len(val_data),
            "reserved_test_videos": sum(
                item["split"] == "test"
                for item in manifest
            ),
            "epochs_completed": len(history),
            "best_validation_selection_score": best_score,
            "classifier_sha256": file_hash(onnx_path),
            "training_method": "multiple_instance_learning",
            "validation_method": "sampled_video_bag",
            "source_recording_independence_verified": False,
            "history": history
        }
    )

    checkpoint.unlink(missing_ok=True)

    print("\nTraining completed.")
    print("ONNX model:", onnx_path)
    print("Run evaluate.py --calibrate before final testing.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prepare", action="store_true"
    )

    parser.add_argument(
        "--train", action="store_true"
    )

    parser.add_argument(
        "--overwrite", action="store_true"
    )

    args = parser.parse_args()

    if args.prepare:
        prepare_dataset()

    if args.train:
        train_classifier(args.overwrite)

    if not args.prepare and not args.train:
        parser.print_help()


if __name__ == "__main__":
    main()
