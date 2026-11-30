
import argparse
import random
import shutil
import hashlib
import json

from pathlib import Path
from collections import deque

import av
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from theft_detection import (
    ObjectDetector,
    Tracker,
    FeatureExtractor,
    FEATURE_SIZE,
    SEQUENCE_LENGTH
)


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset"
DATA = ROOT / "training_data"
MODELS = ROOT / "models"

TRAIN_PER_CLASS = 40
VAL_PER_CLASS = 10

SEED = 42
EPOCHS = 30
BATCH_SIZE = 32

EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv"
}


# ==================================================
# DATASET PREPARATION
# ==================================================

def file_hash(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def get_videos(folder):

    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(folder)

    return sorted([
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    ])


def prepare_dataset():

    rng = random.Random(SEED)

    sources = {
        "normal": get_videos(
            DATASET / "normal"
        ),
        "suspicious": get_videos(
            DATASET / "shoplifting"
        )
    }

    grouped = {}

    print("Checking exact duplicate videos...")

    for label, paths in sources.items():

        for path in paths:

            digest = file_hash(path)

            grouped.setdefault(
                digest, []
            ).append((label, path))

    excluded = set()

    test_video = ROOT / "videos" / "input.mp4"

    if test_video.exists():
        excluded.add(file_hash(test_video))

    # Protect a previously selected evaluation set.
    test_manifest = ROOT / "results" / "test_manifest.json"

    if test_manifest.exists():

        entries = json.loads(
            test_manifest.read_text(encoding="utf-8")
        )

        excluded.update(
            item["sha256"] for item in entries
        )

    unique = {
        "normal": [],
        "suspicious": []
    }

    duplicates = 0
    conflicts = 0

    for digest, entries in grouped.items():

        if digest in excluded:
            continue

        labels = {
            label for label, path in entries
        }

        if len(labels) > 1:

            conflicts += 1
            continue

        label, path = entries[0]

        unique[label].append(path)

        duplicates += len(entries) - 1

    required = TRAIN_PER_CLASS + VAL_PER_CLASS

    for label, paths in unique.items():

        print(label, "unique videos:", len(paths))

        if len(paths) < required:

            raise RuntimeError(
                f"Not enough videos for {label}"
            )

    for split in ["train", "val"]:

        for label in ["normal", "suspicious"]:

            folder = DATA / split / label

            folder.mkdir(
                parents=True,
                exist_ok=True
            )

            if any(folder.iterdir()):

                raise RuntimeError(
                    f"Folder already contains files: {folder}"
                )

    manifest = []

    for label, paths in unique.items():

        rng.shuffle(paths)

        train = paths[:TRAIN_PER_CLASS]

        val = paths[
            TRAIN_PER_CLASS:
            TRAIN_PER_CLASS + VAL_PER_CLASS
        ]

        for split, selected in [
            ("train", train),
            ("val", val)
        ]:

            destination = DATA / split / label

            for index, source in enumerate(
                selected, start=1
            ):

                target = destination / (
                    f"{label}_{index:04d}"
                    f"{source.suffix.lower()}"
                )

                shutil.copy2(source, target)

                manifest.append({
                    "source": str(source),
                    "destination": str(target),
                    "label": label,
                    "split": split,
                    "sha256": file_hash(source)
                })

            print(
                f"{split}/{label}: "
                f"{len(selected)} videos copied"
            )

    (DATA / "manifest.json").write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    print("Exact duplicates removed:", duplicates)
    print("Conflicting label groups:", conflicts)
    print("Dataset preparation completed.")


# ==================================================
# FEATURE SEQUENCE EXTRACTION
# ==================================================

def extract_video(path, detector, extractor):

    tracker = Tracker()

    history = deque(
        maxlen=SEQUENCE_LENGTH
    )

    sequences = []
    previous_id = None

    with av.open(str(path)) as source:

        for frame_id, frame in enumerate(
            source.decode(video=0)
        ):

            rgb = frame.to_ndarray(
                format="rgb24"
            )

            detections = detector.detect(rgb)

            tracks = tracker.update(
                detections, frame_id
            )

            visible = [
                t for t in tracks
                if t["last_seen"] == frame_id
                and t["hits"] >= 2
            ]

            if not visible:

                history.clear()
                previous_id = None
                continue

            person = max(
                visible,
                key=lambda t: (
                    (t["box"][2] - t["box"][0])
                    * (t["box"][3] - t["box"][1])
                )
            )

            if person["id"] != previous_id:
                history.clear()

            previous_id = person["id"]

            features = extractor.extract(
                rgb, person
            )

            if features is None:

                history.clear()
                continue

            history.append(features)

            if len(history) == SEQUENCE_LENGTH:

                if frame_id % 4 == 0:

                    sequences.append(
                        np.stack(history)
                    )

    return sequences


def load_dataset(split, detector, extractor):

    X = []
    Y = []

    for label, name in enumerate(
        ["normal", "suspicious"]
    ):

        folder = DATA / split / name

        videos = get_videos(folder)

        if not videos:

            raise RuntimeError(
                f"No videos in {folder}"
            )

        class_count = 0

        for path in videos:

            print("Extracting:", path.name)

            sequences = extract_video(
                path, detector, extractor
            )

            X.extend(sequences)

            Y.extend(
                [label] * len(sequences)
            )

            class_count += len(sequences)

        if class_count == 0:

            raise RuntimeError(
                f"No usable sequences in {folder}"
            )

        print(
            f"{split}/{name}: "
            f"{class_count} sequences"
        )

    return (
        torch.tensor(
            np.asarray(X),
            dtype=torch.float32
        ),
        torch.tensor(
            Y,
            dtype=torch.long
        )
    )


# ==================================================
# LSTM ARCHITECTURE
# ==================================================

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

        return self.classifier(
            x[:, -1, :]
        )


# ==================================================
# TRAINING
# ==================================================

def train_classifier(overwrite=False):

    MODELS.mkdir(exist_ok=True)

    model_path = MODELS / "action_classifier.pt"
    onnx_path = MODELS / "action_classifier.onnx"

    if not overwrite:

        if model_path.exists() or onnx_path.exists():

            print(
                "Existing trained classifier found."
            )

            print(
                "Use --train --overwrite "
                "only if you want to retrain."
            )

            return

    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    detector = ObjectDetector()
    extractor = FeatureExtractor()

    print("Preparing training sequences...")

    X_train, Y_train = load_dataset(
        "train", detector, extractor
    )

    print("Preparing validation sequences...")

    X_val, Y_val = load_dataset(
        "val", detector, extractor
    )

    loader = DataLoader(
        TensorDataset(X_train, Y_train),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = ActionClassifier()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    counts = torch.bincount(
        Y_train, minlength=2
    ).float()

    weights = counts.sum() / (
        2 * counts.clamp(min=1)
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    best_f1 = -1.0

    best_state = None

    for epoch in range(EPOCHS):

        model.train()

        losses = []

        for x, y in loader:

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        model.eval()

        with torch.no_grad():

            pred = model(X_val).argmax(dim=1)

        tp = int(
            ((pred == 1) & (Y_val == 1)).sum()
        )

        fp = int(
            ((pred == 1) & (Y_val == 0)).sum()
        )

        fn = int(
            ((pred == 0) & (Y_val == 1)).sum()
        )

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)

        f1 = (
            2 * precision * recall
            / max(precision + recall, 1e-8)
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {np.mean(losses):.4f} | "
            f"Precision: {precision:.3f} | "
            f"Recall: {recall:.3f} | "
            f"F1: {f1:.3f}"
        )

        if f1 > best_f1:

            best_f1 = f1

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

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

    import onnxruntime as ort

    session = ort.InferenceSession(
        str(temporary_onnx),
        providers=["CPUExecutionProvider"]
    )

    session.run(
        None,
        {"sequence": dummy.numpy()}
    )

    torch.save(
        model.state_dict(),
        model_path
    )

    temporary_onnx.replace(onnx_path)

    print("Training completed.")
    print("Best validation window F1:", best_f1)
    print("ONNX classifier exported.")


# ==================================================
# COMMAND LINE
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prepare",
        action="store_true"
    )

    parser.add_argument(
        "--train",
        action="store_true"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true"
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
