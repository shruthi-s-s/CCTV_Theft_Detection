
import argparse
import hashlib
import json
import random
import re
import shutil
import time

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort

from torch.utils.data import Dataset

from theft_detection import (
    FEATURE_SIZE,
    SEQUENCE_LENGTH,
    POSE_MODEL,
    FEATURE_MODEL,
)


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "training_data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CACHE = DATA / "feature_cache"

ORIGINAL_MANIFEST = DATA / "expanded_manifest.json"
MANIFEST = DATA / "compact_manifest.json"

SEED = 42

EPOCHS = 50
PATIENCE = 10
BATCH_SIZE = 4

LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.002

TRAIN_WINDOWS = 128
MAX_WINDOWS_PER_VIDEO = 160
WINDOW_STRIDE = 4
CACHE_VERSION = "v3"

VISUAL_SIZE = 576
POSE_SIZE = 51

TOP_RATIO = 0.10

NEGATIVE_WEIGHT = 0.40
RANKING_WEIGHT = 0.15
SPARSITY_WEIGHT = 0.02
RANKING_MARGIN = 1.0

CLASSES = {
    0: "normal",
    1: "shoplifting"
}


# ==================================================
# UTILITIES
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


def save_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def atomic_torch_save(state, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(state, temporary)

    temporary.replace(path)


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


def get_device():

    if torch.cuda.is_available():

        return torch.device("cuda")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):

        return torch.device("mps")

    return torch.device("cpu")


def cpu_state_dict(model):

    return {
        key: value.detach().cpu().clone()
        for key, value
        in model.state_dict().items()
    }


def source_group(item):

    stem = Path(
        item["path"]
    ).stem.lower()

    match = re.match(
        r"^(main[\s_-]*\d+)",
        stem
    )

    if match:

        return re.sub(
            r"[\s_-]+",
            "",
            match.group(1)
        )

    return re.sub(
        r"[\s_-]+(?:trim|clip|part)"
        r"[\s_-]*\d+.*$",
        "",
        stem
    )


# ==================================================
# FEATURE CACHE
# ==================================================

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


def valid_cache(path):

    path = Path(path)

    if not path.is_file():

        return False

    try:

        array = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False
        )

        return (
            array.ndim == 3
            and array.shape[1:] == (
                SEQUENCE_LENGTH,
                FEATURE_SIZE
            )
            and 0 < len(array)
            <= MAX_WINDOWS_PER_VIDEO
            and bool(
                np.isfinite(array).all()
            )
        )

    except (
        OSError,
        ValueError,
        EOFError
    ):

        return False


def cache_for(signature, item):

    path = CACHE / (
        f"{signature}_{item['sha256']}.npy"
    )

    recovered = path.with_name(
        path.stem + "_recovered.npy"
    )

    if valid_cache(path):

        return path

    if valid_cache(recovered):

        return recovered

    return path


# ==================================================
# DATASET VALIDATION
# ==================================================

def validate_manifest(manifest):

    if not isinstance(manifest, list):

        raise ValueError(
            "Manifest must contain a list."
        )

    hashes = set()
    groups = {}
    counts = Counter()

    for item in manifest:

        split = item["split"]
        label = item["label"]

        if split not in (
            "train",
            "val",
            "test"
        ):

            raise ValueError(
                f"Invalid split: {split}"
            )

        if label not in (0, 1):

            raise ValueError(
                f"Invalid label: {label}"
            )

        path = ROOT / item["path"]

        if not path.is_file():

            raise FileNotFoundError(path)

        digest = file_hash(path)

        if digest != item["sha256"]:

            raise RuntimeError(
                f"Video changed: {path}"
            )

        if digest in hashes:

            raise RuntimeError(
                f"Duplicate video: {path}"
            )

        hashes.add(digest)

        group = source_group(item)

        if (
            group in groups
            and groups[group] != split
        ):

            raise RuntimeError(
                f"Recording group leakage: {group}"
            )

        groups[group] = split

        counts[(split, label)] += 1

    for split in (
        "train",
        "val",
        "test"
    ):

        if (
            counts[(split, 0)] == 0
            or counts[(split, 1)] == 0
        ):

            raise RuntimeError(
                f"Both classes required: {split}"
            )

    return True


# ==================================================
# DATASET AUDIT
# ==================================================

def audit_dataset():

    signature = feature_signature()

    reports = {}

    for manifest_path in [
        ORIGINAL_MANIFEST,
        MANIFEST
    ]:

        if not manifest_path.exists():

            print(
                "Missing manifest:",
                manifest_path
            )

            continue

        manifest = read_json(
            manifest_path
        )

        hashes = defaultdict(list)
        groups = defaultdict(list)

        missing = []
        changed = []
        missing_cache = []

        counts = Counter()

        print("\n" + "=" * 60)

        print(
            "AUDITING:",
            manifest_path.name
        )

        print("=" * 60)

        for index, item in enumerate(
            manifest,
            1
        ):

            counts[
                (
                    item["split"],
                    item["label"]
                )
            ] += 1

            path = ROOT / item["path"]

            if not path.is_file():

                missing.append(
                    item["path"]
                )

                continue

            digest = file_hash(path)

            if digest != item["sha256"]:

                changed.append(
                    item["path"]
                )

            hashes[digest].append(item)

            groups[
                source_group(item)
            ].append(item)

            if item["split"] in (
                "train",
                "val"
            ):

                if not valid_cache(
                    cache_for(signature, item)
                ):

                    missing_cache.append(
                        item["path"]
                    )

            if index % 100 == 0:

                print(
                    f"Checked {index}/"
                    f"{len(manifest)} videos"
                )

        duplicates = {
            digest: [
                item["path"]
                for item in items
            ]
            for digest, items in hashes.items()
            if len(items) > 1
        }

        conflicting_labels = {
            digest: [
                {
                    "path": item["path"],
                    "label": item["label"]
                }
                for item in items
            ]
            for digest, items in hashes.items()
            if len({
                item["label"]
                for item in items
            }) > 1
        }

        exact_split_overlap = {
            digest: [
                {
                    "path": item["path"],
                    "split": item["split"]
                }
                for item in items
            ]
            for digest, items in hashes.items()
            if len({
                item["split"]
                for item in items
            }) > 1
        }

        group_overlap = {
            group: [
                {
                    "path": item["path"],
                    "split": item["split"]
                }
                for item in items
            ]
            for group, items in groups.items()
            if len({
                item["split"]
                for item in items
            }) > 1
        }

        report = {
            "total_videos": len(manifest),
            "source_groups": len(groups),
            "class_counts": {
                f"{split}/{CLASSES[label]}": count
                for (split, label), count
                in counts.items()
            },
            "missing_files": missing,
            "changed_files": changed,
            "exact_duplicates": duplicates,
            "conflicting_labels": conflicting_labels,
            "exact_cross_split_overlap": (
                exact_split_overlap
            ),
            "recording_group_overlap": group_overlap,
            "missing_feature_cache": missing_cache,
            "limitations": [
                "Source groups inferred from filenames.",
                "Near-duplicate detection not performed.",
                "Video labels not manually verified."
            ]
        }

        reports[
            manifest_path.name
        ] = report

        print("Videos:", len(manifest))

        print(
            "Source groups:",
            len(groups)
        )

        print(
            "Missing files:",
            len(missing)
        )

        print(
            "Changed files:",
            len(changed)
        )

        print(
            "Exact duplicate groups:",
            len(duplicates)
        )

        print(
            "Conflicting labels:",
            len(conflicting_labels)
        )

        print(
            "Exact cross-split duplicates:",
            len(exact_split_overlap)
        )

        print(
            "Cross-split recording groups:",
            len(group_overlap)
        )

        print(
            "Missing caches:",
            len(missing_cache)
        )

    save_json(
        RESULTS / "dataset_audit.json",
        reports
    )

    print(
        "\nAudit report:",
        RESULTS / "dataset_audit.json"
    )

    return reports


# ==================================================
# PREPARE EXISTING DATASET
# ==================================================

def prepare_dataset():

    if not MANIFEST.exists():

        raise FileNotFoundError(
            "Existing compact_manifest.json "
            "was not found."
        )

    manifest = read_json(MANIFEST)

    validate_manifest(manifest)

    signature = feature_signature()

    counts = Counter()

    missing = []

    for item in manifest:

        counts[
            (
                item["split"],
                item["label"]
            )
        ] += 1

        if item["split"] in (
            "train",
            "val"
        ):

            path = cache_for(
                signature,
                item
            )

            if not valid_cache(path):

                missing.append(
                    item["path"]
                )

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    for split in (
        "train",
        "val",
        "test"
    ):

        for label in (0, 1):

            print(
                f"{split}/{CLASSES[label]}: "
                f"{counts[(split, label)]}"
            )

    print(
        "Total videos:",
        len(manifest)
    )

    print(
        "Missing cached videos:",
        len(missing)
    )

    if missing:

        save_json(
            RESULTS / "missing_cache.json",
            missing
        )

        raise RuntimeError(
            "Missing or invalid feature cache. "
            "Training stopped to avoid silently "
            "excluding videos."
        )

    print(
        "Existing feature cache verified."
    )

    print(
        "New feature extraction required: 0"
    )

    print(
        "Existing dataset split preserved."
    )

    return manifest


# ==================================================
# VIDEO BAG DATASET
# ==================================================

class VideoBagDataset(Dataset):

    def __init__(
        self,
        manifest,
        split,
        mode="combined",
        shuffle_labels=False,
        augment=True
    ):

        self.split = split

        self.mode = mode

        self.augment = (
            augment and split == "train"
        )

        self.records = [
            dict(item)
            for item in manifest
            if item["split"] == split
        ]

        if not self.records:

            raise RuntimeError(
                f"Empty dataset: {split}"
            )

        if shuffle_labels:

            labels = [
                item["label"]
                for item in self.records
            ]

            rng = random.Random(SEED)

            rng.shuffle(labels)

            for item, label in zip(
                self.records,
                labels
            ):

                item["label"] = label

        signature = feature_signature()

        self.cache_paths = []

        for item in self.records:

            path = cache_for(
                signature,
                item
            )

            if not valid_cache(path):

                raise RuntimeError(
                    f"Invalid cache: {path}"
                )

            self.cache_paths.append(path)

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        windows = np.load(
            self.cache_paths[index],
            mmap_mode="r",
            allow_pickle=False
        )

        if (
            self.split == "train"
            and len(windows) > TRAIN_WINDOWS
        ):

            indices = np.random.choice(
                len(windows),
                TRAIN_WINDOWS,
                replace=False
            )

            windows = windows[indices]

        windows = windows.astype(
            np.float32,
            copy=True
        )

        if self.augment:

            visual = windows[
                ..., :VISUAL_SIZE
            ]

            noise = np.random.normal(
                0,
                0.01,
                visual.shape
            ).astype(np.float32)

            visual += noise

            channel_mask = (
                np.random.rand(VISUAL_SIZE)
                > 0.05
            ).astype(np.float32)

            visual *= channel_mask

        if self.mode == "visual_only":

            windows[..., VISUAL_SIZE:] = 0

        elif self.mode in (
            "pose_only",
            "pose_motion"
        ):

            windows[..., :VISUAL_SIZE] = 0

        elif self.mode == "shuffled_time":

            rng = np.random.default_rng(
                SEED + index
            )

            order = rng.permutation(
                SEQUENCE_LENGTH
            )

            windows = windows[:, order, :]

        return (
            torch.from_numpy(windows),
            torch.tensor(
                self.records[index]["label"],
                dtype=torch.long
            )
        )


# ==================================================
# BASELINE LSTM
# ==================================================

class LSTMClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.projection = nn.Sequential(
            nn.LayerNorm(FEATURE_SIZE),
            nn.Linear(FEATURE_SIZE, 128),
            nn.ReLU(),
            nn.Dropout(0.15)
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.45),
            nn.Linear(64, 2)
        )

    def forward(self, x):

        x = self.projection(x)

        x, _ = self.lstm(x)

        return self.classifier(
            x[:, -1, :]
        )


# ==================================================
# BEHAVIOR-FIRST LSTM
# ==================================================

class BehaviorClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.visual_branch = nn.Sequential(
            nn.LayerNorm(576),
            nn.Linear(576, 64),
            nn.GELU(),
            nn.Dropout(0.30)
        )

        # 51 original pose features
        # 34 displacement features
        # 34 acceleration features
        # 12 body relationship features
        # Total = 131

        self.pose_branch = nn.Sequential(
            nn.Linear(131, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.20)
        )

        self.fusion = nn.Sequential(
            nn.Linear(160, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20)
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            batch_first=True
        )

        self.attention = nn.Sequential(
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.45),
            nn.Linear(64, 2)
        )

    def behavior_features(self, pose):

        points = pose.reshape(
            pose.shape[0],
            pose.shape[1],
            17,
            3
        )

        xy = points[..., :2]

        confidence = points[..., 2:3]

        valid = (
            confidence >= 0.30
        ).to(xy.dtype)

        xy = xy * valid

        # Consecutive-frame displacement.
        # Not physical velocity because
        # cached timestamps are unavailable.

        velocity = (
            xy[:, 1:]
            - xy[:, :-1]
        )

        velocity = velocity * (
            valid[:, 1:]
            * valid[:, :-1]
        )

        velocity = torch.cat(
            [
                torch.zeros_like(
                    xy[:, :1]
                ),
                velocity
            ],
            dim=1
        )

        # Second-order displacement.

        acceleration = (
            velocity[:, 1:]
            - velocity[:, :-1]
        )

        acceleration_valid = (
            valid[:, 2:]
            * valid[:, 1:-1]
            * valid[:, :-2]
        )

        acceleration_valid = torch.cat(
            [
                torch.zeros_like(
                    valid[:, :1]
                ),
                acceleration_valid
            ],
            dim=1
        )

        acceleration = (
            acceleration
            * acceleration_valid
        )

        acceleration = torch.cat(
            [
                torch.zeros_like(
                    xy[:, :1]
                ),
                acceleration
            ],
            dim=1
        )

        # COCO keypoint relationships.

        pairs = [
            (9, 11),
            (10, 12),
            (9, 12),
            (10, 11),
            (9, 5),
            (10, 6),
            (9, 7),
            (10, 8),
            (7, 5),
            (8, 6),
            (5, 11),
            (6, 12)
        ]

        distances = []

        for a, b in pairs:

            difference = (
                xy[:, :, a]
                - xy[:, :, b]
            )

            distance = torch.sqrt(
                torch.sum(
                    difference * difference,
                    dim=-1,
                    keepdim=True
                ) + 1e-8
            )

            pair_valid = (
                valid[:, :, a]
                * valid[:, :, b]
            )

            distances.append(
                distance * pair_valid
            )

        geometry = torch.cat(
            distances,
            dim=-1
        )

        velocity = velocity.reshape(
            pose.shape[0],
            pose.shape[1],
            34
        )

        acceleration = acceleration.reshape(
            pose.shape[0],
            pose.shape[1],
            34
        )

        return torch.cat(
            [
                pose,
                velocity,
                acceleration,
                geometry
            ],
            dim=-1
        )

    def forward(self, x):

        visual = x[..., :576]

        pose = x[..., 576:]

        behavior = self.behavior_features(
            pose
        )

        visual = self.visual_branch(
            visual
        )

        behavior = self.pose_branch(
            behavior
        )

        fused = torch.cat(
            [
                visual,
                behavior
            ],
            dim=-1
        )

        fused = self.fusion(fused)

        sequence, _ = self.lstm(fused)

        weights = torch.softmax(
            self.attention(sequence),
            dim=1
        )

        context = (
            sequence * weights
        ).sum(dim=1)

        maximum = sequence.max(
            dim=1
        ).values

        combined = torch.cat(
            [
                context,
                maximum
            ],
            dim=-1
        )

        return self.classifier(combined)


# ==================================================
# MODEL FACTORY
# ==================================================

def create_model(name):

    if name == "lstm":

        return LSTMClassifier()

    if name == "behavior_lstm":

        return BehaviorClassifier()

    raise ValueError(
        f"Unknown architecture: {name}"
    )


# ==================================================
# MULTIPLE INSTANCE LEARNING
# ==================================================

def top_window_score(margins):

    count = max(
        1,
        int(
            np.ceil(
                margins.numel() * TOP_RATIO
            )
        )
    )

    return torch.topk(
        margins,
        count
    ).values.mean()


def bag_logits(model, windows):

    logits = model(windows)

    margins = (
        logits[:, 1]
        - logits[:, 0]
    )

    score = top_window_score(
        margins
    )

    return torch.stack([
        torch.zeros_like(score),
        score
    ])


# ==================================================
# IMPROVED TRAINING OBJECTIVE
# ==================================================

def training_loss(
    model,
    batch,
    device,
    improved=True
):

    bag_predictions = []
    bag_labels = []

    negative_losses = []

    positive_scores = []
    negative_scores = []

    sparsity_losses = []

    for windows, label in batch:

        windows = windows.to(device)

        target = int(label.item())

        logits = model(windows)

        margins = (
            logits[:, 1]
            - logits[:, 0]
        )

        bag_score = top_window_score(
            margins
        )

        bag_predictions.append(
            bag_score
        )

        bag_labels.append(
            float(target)
        )

        if not improved:

            continue

        if target == 0:

            # Normal-video instance supervision.

            individual_losses = (
                F.binary_cross_entropy_with_logits(
                    margins,
                    torch.zeros_like(margins),
                    reduction="none"
                )
            )

            # Online hard-negative mining.

            hard_count = max(
                1,
                int(
                    np.ceil(
                        margins.numel() * 0.20
                    )
                )
            )

            hard_losses = torch.topk(
                individual_losses,
                hard_count
            ).values

            negative_losses.append(
                0.50 * individual_losses.mean()
                + 0.50 * hard_losses.mean()
            )

            negative_scores.append(
                bag_score
            )

        else:

            positive_scores.append(
                bag_score
            )

            sparsity_losses.append(
                torch.sigmoid(
                    margins
                ).mean()
            )

    bag_predictions = torch.stack(
        bag_predictions
    )

    targets = torch.tensor(
        bag_labels,
        dtype=torch.float32,
        device=device
    )

    smoothed_targets = (
        targets * 0.95 + 0.025
    )

    classification_loss = (
        F.binary_cross_entropy_with_logits(
            bag_predictions,
            smoothed_targets
        )
    )

    if not improved:

        return classification_loss

    zero = classification_loss.new_zeros(())

    negative_loss = (
        torch.stack(
            negative_losses
        ).mean()
        if negative_losses
        else zero
    )

    sparsity_loss = (
        torch.stack(
            sparsity_losses
        ).mean()
        if sparsity_losses
        else zero
    )

    if positive_scores and negative_scores:

        positive = torch.stack(
            positive_scores
        )

        negative = torch.stack(
            negative_scores
        )

        ranking_loss = F.relu(
            RANKING_MARGIN
            - positive[:, None]
            + negative[None, :]
        ).mean()

    else:

        ranking_loss = zero

    total = (
        classification_loss
        + NEGATIVE_WEIGHT * negative_loss
        + RANKING_WEIGHT * ranking_loss
        + SPARSITY_WEIGHT * sparsity_loss
    )

    return total


# ==================================================
# BALANCED BATCHES
# ==================================================

def balanced_batches(dataset, seed):

    normal = []
    suspicious = []

    for index, item in enumerate(
        dataset.records
    ):

        if item["label"] == 0:

            normal.append(index)

        else:

            suspicious.append(index)

    if not normal or not suspicious:

        raise RuntimeError(
            "Both classes are required."
        )

    rng = random.Random(seed)

    rng.shuffle(normal)
    rng.shuffle(suspicious)

    count = max(
        len(normal),
        len(suspicious)
    )

    # Oversample minority class when necessary.

    while len(normal) < count:

        normal.append(
            rng.choice(normal)
        )

    while len(suspicious) < count:

        suspicious.append(
            rng.choice(suspicious)
        )

    half_batch = max(
        1,
        BATCH_SIZE // 2
    )

    for start in range(
        0,
        count,
        half_batch
    ):

        indices = (
            normal[start:start + half_batch]
            +
            suspicious[start:start + half_batch]
        )

        rng.shuffle(indices)

        yield [
            dataset[index]
            for index in indices
        ]


# ==================================================
# METRICS
# ==================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)

    predicted = np.asarray(predicted)

    tp = int(np.sum(
        (actual == 1)
        & (predicted == 1)
    ))

    tn = int(np.sum(
        (actual == 0)
        & (predicted == 0)
    ))

    fp = int(np.sum(
        (actual == 0)
        & (predicted == 1)
    ))

    fn = int(np.sum(
        (actual == 1)
        & (predicted == 0)
    ))

    accuracy = (
        (tp + tn)
        / max(len(actual), 1)
    )

    precision = (
        tp / max(tp + fp, 1)
    )

    recall = (
        tp / max(tp + fn, 1)
    )

    specificity = (
        tn / max(tn + fp, 1)
    )

    f1 = (
        2 * precision * recall
        / max(
            precision + recall,
            1e-8
        )
    )

    f2 = (
        5 * precision * recall
        / max(
            4 * precision + recall,
            1e-8
        )
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "f2": f2,
        "false_positive_rate": (
            1 - specificity
        ),
        "false_negative_rate": (
            1 - recall
        ),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


def calculate_auc(labels, scores):

    labels = np.asarray(labels)

    scores = np.asarray(scores)

    positive = scores[labels == 1]

    negative = scores[labels == 0]

    if (
        len(positive) == 0
        or len(negative) == 0
    ):

        return 0.5

    comparisons = (
        positive[:, None]
        - negative[None, :]
    )

    return float(
        np.mean(
            (comparisons > 0)
            + 0.5 * (comparisons == 0)
        )
    )


def selection_score(metrics):

    return (
        0.50 * metrics["f1"]
        + 0.25 * metrics["recall"]
        + 0.25 * metrics["specificity"]
    )


def validate_model(model, dataset):

    model.eval()

    device = next(
        model.parameters()
    ).device

    labels = []
    scores = []

    with torch.no_grad():

        for windows, label in dataset:

            windows = windows.to(device)

            logits = model(windows)

            margins = (
                logits[:, 1]
                - logits[:, 0]
            )

            score = torch.sigmoid(
                top_window_score(margins)
            ).item()

            labels.append(
                int(label.item())
            )

            scores.append(score)

    predicted = (
        np.asarray(scores) >= 0.50
    ).astype(int)

    metrics = calculate_metrics(
        labels,
        predicted
    )

    metrics["auc"] = calculate_auc(
        labels,
        scores
    )

    return metrics


def print_metrics(metrics):

    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "auc"
    ):

        if key in metrics:

            print(
                f"{key.upper():12s}: "
                f"{metrics[key] * 100:.2f}%"
            )


# ==================================================
# TRAINING FINGERPRINT
# ==================================================

def training_fingerprint(
    manifest,
    architecture,
    improved
):

    configuration = {
        "manifest": manifest,
        "feature_signature": feature_signature(),
        "architecture": architecture,
        "improved_objective": improved,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "train_windows": TRAIN_WINDOWS,
        "negative_weight": NEGATIVE_WEIGHT,
        "ranking_weight": RANKING_WEIGHT,
        "sparsity_weight": SPARSITY_WEIGHT,
        "ranking_margin": RANKING_MARGIN,
        "top_ratio": TOP_RATIO,
        "version": "behavior_training_v1"
    }

    value = json.dumps(
        configuration,
        sort_keys=True
    )

    return hashlib.sha256(
        value.encode()
    ).hexdigest()


# ==================================================
# TRAIN ONE MODEL
# ==================================================

def train_one_model(
    name,
    train_data,
    val_data,
    device,
    manifest,
    improved=True,
    resume=False
):

    set_seed(SEED)

    started = time.perf_counter()

    model = create_model(name).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler
        .ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3,
            min_lr=1e-6
        )
    )

    objective_name = (
        "improved"
        if improved
        else "baseline"
    )

    run_name = (
        f"{name}_{objective_name}"
    )

    checkpoint_path = (
        MODELS
        / f"checkpoint_{run_name}.pt"
    )

    candidate_path = (
        MODELS
        / f"candidate_{run_name}.pt"
    )

    fingerprint = training_fingerprint(
        manifest,
        name,
        improved
    )

    best_score = -1.0

    best_epoch = 0

    best_metrics = None

    best_state = None

    stale_epochs = 0

    start_epoch = 0

    history = []

    if resume and checkpoint_path.exists():

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )

        if (
            checkpoint["fingerprint"]
            != fingerprint
        ):

            raise RuntimeError(
                "Checkpoint configuration changed. "
                "Run without --resume."
            )

        model.load_state_dict(
            checkpoint["model"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler"]
        )

        best_state = checkpoint[
            "best_state"
        ]

        best_score = checkpoint[
            "best_score"
        ]

        best_epoch = checkpoint[
            "best_epoch"
        ]

        best_metrics = checkpoint[
            "best_metrics"
        ]

        stale_epochs = checkpoint[
            "stale_epochs"
        ]

        history = checkpoint[
            "history"
        ]

        start_epoch = checkpoint[
            "epoch"
        ]

        print(
            "Resuming from epoch:",
            start_epoch + 1
        )

    print("\n" + "=" * 60)

    print(
        "TRAINING:",
        run_name.upper()
    )

    print("=" * 60)

    print("Device:", device)

    print(
        "Training videos:",
        len(train_data)
    )

    print(
        "Validation videos:",
        len(val_data)
    )

    print(
        "Maximum epochs:",
        EPOCHS
    )

    print(
        "Improved objective:",
        improved
    )

    for epoch in range(
        start_epoch,
        EPOCHS
    ):

        if stale_epochs >= PATIENCE:

            break

        set_seed(SEED + epoch)

        model.train()

        losses = []

        epoch_started = (
            time.perf_counter()
        )

        for batch_index, batch in enumerate(
            balanced_batches(
                train_data,
                SEED + epoch
            ),
            1
        ):

            optimizer.zero_grad(
                set_to_none=True
            )

            loss = training_loss(
                model,
                batch,
                device,
                improved=improved
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite training loss."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            losses.append(
                float(loss.item())
            )

            if batch_index % 20 == 0:

                print(
                    f"Epoch {epoch + 1:02d} | "
                    f"Batch {batch_index:03d} | "
                    f"Loss {np.mean(losses):.4f}"
                )

        metrics = validate_model(
            model,
            val_data
        )

        score = selection_score(
            metrics
        )

        scheduler.step(score)

        entry = {
            "epoch": epoch + 1,
            "training_loss": float(
                np.mean(losses)
            ),
            "selection_score": score,
            "learning_rate": float(
                optimizer.param_groups[0]["lr"]
            ),
            "epoch_seconds": (
                time.perf_counter()
                - epoch_started
            ),
            **metrics
        }

        history.append(entry)

        print("\n" + "-" * 60)

        print(
            f"Epoch {epoch + 1}/{EPOCHS}"
        )

        print(
            f"Loss: "
            f"{entry['training_loss']:.4f}"
        )

        print_metrics(metrics)

        if score > best_score + 0.0001:

            best_score = score

            best_epoch = epoch + 1

            best_metrics = dict(metrics)

            best_state = cpu_state_dict(
                model
            )

            stale_epochs = 0

            atomic_torch_save(
                best_state,
                candidate_path
            )

            print(
                "New best validation model."
            )

        else:

            stale_epochs += 1

            print(
                f"No improvement: "
                f"{stale_epochs}/{PATIENCE}"
            )

        checkpoint = {
            "fingerprint": fingerprint,
            "epoch": epoch + 1,
            "model": cpu_state_dict(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_state": best_state,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "stale_epochs": stale_epochs,
            "history": history
        }

        atomic_torch_save(
            checkpoint,
            checkpoint_path
        )

        save_json(
            RESULTS / f"history_{run_name}.json",
            history
        )

        if stale_epochs >= PATIENCE:

            print(
                "Early stopping activated."
            )

            break

    if best_state is None:

        raise RuntimeError(
            "No valid trained model."
        )

    atomic_torch_save(
        best_state,
        candidate_path
    )

    report = {
        "architecture": name,
        "objective": objective_name,
        "candidate_path": str(candidate_path),
        "best_epoch": best_epoch,
        "selection_score": best_score,
        "best_validation_metrics": best_metrics,
        "training_seconds": (
            time.perf_counter() - started
        ),
        "parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
        ),
        "history": history
    }

    save_json(
        RESULTS / f"report_{run_name}.json",
        report
    )

    checkpoint_path.unlink(
        missing_ok=True
    )

    return report


# ==================================================
# FEATURE DIAGNOSTICS
# ==================================================

def diagnose_features():

    manifest = prepare_dataset()

    device = get_device()

    experiments = [
        (
            "combined",
            "combined",
            "lstm",
            False
        ),
        (
            "visual_only",
            "visual_only",
            "lstm",
            False
        ),
        (
            "pose_only",
            "pose_only",
            "lstm",
            False
        ),
        (
            "pose_motion",
            "pose_motion",
            "behavior_lstm",
            False
        ),
        (
            "shuffled_time",
            "shuffled_time",
            "lstm",
            False
        ),
        (
            "shuffled_labels",
            "combined",
            "lstm",
            True
        )
    ]

    results = []

    diagnostic_epochs = 10

    for name, mode, architecture, shuffled in experiments:

        set_seed(SEED)

        print("\n" + "=" * 60)

        print(
            "DIAGNOSTIC:",
            name.upper()
        )

        print("=" * 60)

        train_data = VideoBagDataset(
            manifest,
            "train",
            mode=mode,
            shuffle_labels=shuffled,
            augment=False
        )

        val_data = VideoBagDataset(
            manifest,
            "val",
            mode=mode,
            augment=False
        )

        model = create_model(
            architecture
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )

        for epoch in range(
            diagnostic_epochs
        ):

            set_seed(SEED + epoch)

            model.train()

            losses = []

            for batch in balanced_batches(
                train_data,
                SEED + epoch
            ):

                optimizer.zero_grad(
                    set_to_none=True
                )

                loss = training_loss(
                    model,
                    batch,
                    device,
                    improved=False
                )

                if not torch.isfinite(loss):

                    raise RuntimeError(
                        "Invalid diagnostic loss."
                    )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                optimizer.step()

                losses.append(
                    float(loss.item())
                )

            print(
                f"Epoch {epoch + 1}/"
                f"{diagnostic_epochs} | "
                f"Loss {np.mean(losses):.4f}"
            )

        metrics = validate_model(
            model,
            val_data
        )

        print_metrics(metrics)

        result = {
            "experiment": name,
            "architecture": architecture,
            "epochs": diagnostic_epochs,
            **metrics
        }

        results.append(result)

        save_json(
            RESULTS / "feature_diagnostics.json",
            {
                "results": results,
                "limitations": [
                    "Fixed existing validation split.",
                    "Not independent final testing.",
                    "Pose-motion uses a different model.",
                    "No pixel-level motion features.",
                    "Single seed per experiment."
                ]
            }
        )

        del model

        if device.type == "cuda":

            torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("FEATURE DIAGNOSTIC SUMMARY")
    print("=" * 60)

    for result in results:

        print(
            f"{result['experiment']:18s} | "
            f"Accuracy "
            f"{result['accuracy'] * 100:.2f}% | "
            f"F1 "
            f"{result['f1'] * 100:.2f}% | "
            f"AUC "
            f"{result['auc'] * 100:.2f}%"
        )

    print(
        "\nExisting ONNX model unchanged."
    )

    return results


# ==================================================
# EXISTING ONNX BASELINE EVALUATION
# ==================================================

def evaluate_existing_model(val_data):

    model_path = (
        MODELS / "action_classifier.onnx"
    )

    if not model_path.exists():

        return None

    session = ort.InferenceSession(
        str(model_path),
        providers=[
            "CPUExecutionProvider"
        ]
    )

    input_info = session.get_inputs()[0]

    input_name = input_info.name

    actual = []

    scores = []

    for windows, label in val_data:

        margins = []

        for window in windows:

            array = (
                window.numpy()
                .astype(np.float32)
                [None, ...]
            )

            logits = session.run(
                None,
                {
                    input_name: array
                }
            )[0][0]

            margins.append(
                float(
                    logits[1] - logits[0]
                )
            )

        margins = np.asarray(
            margins,
            dtype=np.float32
        )

        count = max(
            1,
            int(
                np.ceil(
                    len(margins) * TOP_RATIO
                )
            )
        )

        margin = float(
            np.sort(margins)[-count:].mean()
        )

        score = float(
            1.0 / (
                1.0 + np.exp(
                    -np.clip(
                        margin,
                        -60,
                        60
                    )
                )
            )
        )

        actual.append(
            int(label.item())
        )

        scores.append(score)

    predicted = (
        np.asarray(scores) >= 0.50
    ).astype(int)

    metrics = calculate_metrics(
        actual,
        predicted
    )

    metrics["auc"] = calculate_auc(
        actual,
        scores
    )

    print("\n" + "=" * 60)
    print("EXISTING DEPLOYED MODEL")
    print("=" * 60)

    print_metrics(metrics)

    del session

    return metrics


# ==================================================
# ONNX EXPORT AND VERIFICATION
# ==================================================

def export_model(
    architecture,
    state,
    val_data
):

    model = create_model(
        architecture
    )

    model.load_state_dict(state)

    model.cpu()

    model.eval()

    candidate = (
        MODELS
        / "action_classifier_candidate.onnx"
    )

    dummy = torch.randn(
        1,
        SEQUENCE_LENGTH,
        FEATURE_SIZE,
        dtype=torch.float32
    )

    torch.onnx.export(
        model,
        dummy,
        str(candidate),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False
    )

    session = ort.InferenceSession(
        str(candidate),
        providers=[
            "CPUExecutionProvider"
        ]
    )

    input_name = (
        session.get_inputs()[0].name
    )

    samples = [
        torch.randn(
            1,
            SEQUENCE_LENGTH,
            FEATURE_SIZE
        )
        for _ in range(3)
    ]

    # Verify using real cached windows too.

    for index in range(
        min(5, len(val_data))
    ):

        windows, _ = val_data[index]

        samples.append(
            windows[:1].float()
        )

    for sample in samples:

        with torch.no_grad():

            expected = model(
                sample
            ).numpy()

        actual = session.run(
            None,
            {
                input_name:
                    sample.numpy()
            }
        )[0]

        if actual.shape != (1, 2):

            raise RuntimeError(
                f"Unexpected ONNX output: "
                f"{actual.shape}"
            )

        np.testing.assert_allclose(
            expected,
            actual,
            rtol=1e-3,
            atol=1e-4
        )

    del session

    print(
        "ONNX numerical verification passed."
    )

    return candidate


# ==================================================
# MODEL BACKUP
# ==================================================

def backup_existing_model():

    timestamp = time.strftime(
        "%Y%m%d_%H%M%S"
    )

    backup_dir = (
        MODELS
        / "backups"
        / timestamp
    )

    backup_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for name in [
        "action_classifier.pt",
        "action_classifier.onnx",
        "action_settings.json"
    ]:

        path = MODELS / name

        if path.exists():

            shutil.copy2(
                path,
                backup_dir / name
            )

    if MANIFEST.exists():

        shutil.copy2(
            MANIFEST,
            backup_dir / MANIFEST.name
        )

    report_path = (
        RESULTS / "training_report.json"
    )

    if report_path.exists():

        shutil.copy2(
            report_path,
            backup_dir / report_path.name
        )

    return backup_dir


# ==================================================
# MAIN TRAINING PIPELINE
# ==================================================

def train_classifier(
    overwrite=False,
    architecture="all",
    resume=False
):

    manifest = prepare_dataset()

    device = get_device()

    started = time.perf_counter()

    train_data = VideoBagDataset(
        manifest,
        "train"
    )

    val_data = VideoBagDataset(
        manifest,
        "val",
        augment=False
    )

    existing_metrics = (
        evaluate_existing_model(
            val_data
        )
    )

    if architecture == "all":

        experiments = [
            ("lstm", False),
            ("lstm", True),
            ("behavior_lstm", True)
        ]

    elif architecture == "lstm":

        experiments = [
            ("lstm", True)
        ]

    else:

        experiments = [
            ("behavior_lstm", True)
        ]

    reports = []

    for name, improved in experiments:

        report = train_one_model(
            name,
            train_data,
            val_data,
            device,
            manifest,
            improved=improved,
            resume=resume
        )

        reports.append(report)

        save_json(
            RESULTS / "model_comparison.json",
            reports
        )

        if device.type == "cuda":

            torch.cuda.empty_cache()

    best = max(
        reports,
        key=lambda report: (
            report["selection_score"],
            report["best_validation_metrics"]["f1"],
            report["best_validation_metrics"]["auc"]
        )
    )

    best_metrics = best[
        "best_validation_metrics"
    ]

    best_name = best[
        "architecture"
    ]

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    for report in reports:

        metrics = report[
            "best_validation_metrics"
        ]

        print(
            f"{report['architecture']:16s} | "
            f"{report['objective']:8s} | "
            f"Accuracy "
            f"{metrics['accuracy'] * 100:.2f}% | "
            f"F1 "
            f"{metrics['f1'] * 100:.2f}% | "
            f"Recall "
            f"{metrics['recall'] * 100:.2f}%"
        )

    print("\nBest candidate:")

    print(
        best_name,
        best["objective"]
    )

    print_metrics(best_metrics)

    # Do not automatically replace a stronger
    # existing deployed model.

    better_than_existing = (
        existing_metrics is None
        or best["selection_score"]
        > selection_score(
            existing_metrics
        ) + 0.0001
    )

    state = torch.load(
        best["candidate_path"],
        map_location="cpu",
        weights_only=True
    )

    candidate_onnx = export_model(
        best_name,
        state,
        val_data
    )

    deployed = False

    backup_dir = None

    if not better_than_existing:

        print(
            "\nCandidate did not outperform "
            "the existing model."
        )

        print(
            "Existing deployed model preserved."
        )

    elif overwrite:

        backup_dir = backup_existing_model()

        atomic_torch_save(
            state,
            MODELS / "action_classifier.pt"
        )

        candidate_onnx.replace(
            MODELS / "action_classifier.onnx"
        )

        # Old thresholds are no longer valid.

        (
            MODELS / "action_settings.json"
        ).unlink(
            missing_ok=True
        )

        deployed = True

        print(
            "\nImproved candidate deployed."
        )

        print(
            "Previous model backed up:",
            backup_dir
        )

    else:

        print(
            "\nCandidate saved without replacing "
            "the deployed model."
        )

        print(
            "Use --promote to deploy "
            "a verified stronger candidate."
        )

    report = {
        "selected_architecture": best_name,
        "selected_objective": best["objective"],
        "training_device": str(device),
        "training_videos": len(train_data),
        "validation_videos": len(val_data),
        "reserved_test_videos": sum(
            item["split"] == "test"
            for item in manifest
        ),
        "total_dataset_videos": len(manifest),
        "best_epoch": best["best_epoch"],
        "best_validation_metrics": best_metrics,
        "best_validation_selection_score": (
            best["selection_score"]
        ),
        "previous_model_metrics": existing_metrics,
        "better_than_existing": better_than_existing,
        "model_deployed": deployed,
        "candidate_path": best["candidate_path"],
        "manifest_sha256": hashlib.sha256(
            json.dumps(
                manifest,
                sort_keys=True
            ).encode()
        ).hexdigest(),
        "feature_signature": feature_signature(),
        "training_seconds": (
            time.perf_counter() - started
        ),
        "model_comparisons": reports,
        "limitations": [
            "Cached video-level validation metrics.",
            "Not final independent test accuracy.",
            "Existing 16-frame input retained.",
            "No pixel-level motion energy.",
            "No expanded context crop extraction.",
            "No event-level timestamp supervision.",
            "Filename-based recording groups.",
            "Normal-video labels assumed reliable."
        ]
    }

    if deployed:

        report["classifier_sha256"] = file_hash(
            MODELS / "action_classifier.onnx"
        )

    else:

        report["candidate_onnx_sha256"] = file_hash(
            candidate_onnx
        )

    save_json(
        RESULTS / "training_report.json",
        report
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(
        "Best architecture:",
        best_name
    )

    print(
        "Best epoch:",
        best["best_epoch"]
    )

    print_metrics(best_metrics)

    print(
        "Training time:",
        round(
            report["training_seconds"] / 60,
            2
        ),
        "minutes"
    )

    print(
        "Model deployed:",
        deployed
    )

    print(
        "Training report:",
        RESULTS / "training_report.json"
    )

    if deployed:

        print(
            "Calibration required before "
            "runtime evaluation."
        )


# ==================================================
# PROMOTE SAVED CANDIDATE
# ==================================================

def promote_candidate():

    report = read_json(
        RESULTS / "training_report.json"
    )

    if report.get("model_deployed"):

        print(
            "Candidate already deployed."
        )

        return

    if not report.get(
        "better_than_existing"
    ):

        raise RuntimeError(
            "Candidate did not outperform "
            "the previous model."
        )

    manifest = prepare_dataset()

    manifest_hash = hashlib.sha256(
        json.dumps(
            manifest,
            sort_keys=True
        ).encode()
    ).hexdigest()

    if (
        manifest_hash
        != report["manifest_sha256"]
    ):

        raise RuntimeError(
            "Dataset manifest has changed."
        )

    if (
        feature_signature()
        != report["feature_signature"]
    ):

        raise RuntimeError(
            "Feature configuration has changed."
        )

    candidate = (
        MODELS
        / "action_classifier_candidate.onnx"
    )

    if (
        file_hash(candidate)
        != report["candidate_onnx_sha256"]
    ):

        raise RuntimeError(
            "Candidate ONNX file has changed."
        )

    state = torch.load(
        report["candidate_path"],
        map_location="cpu",
        weights_only=True
    )

    val_data = VideoBagDataset(
        manifest,
        "val",
        augment=False
    )

    current_metrics = evaluate_existing_model(
        val_data
    )

    if (
        current_metrics is not None
        and report["best_validation_selection_score"]
        <= selection_score(current_metrics) + 0.0001
    ):

        raise RuntimeError(
            "Candidate does not outperform "
            "the currently deployed model."
        )

    candidate = export_model(
        report["selected_architecture"],
        state,
        val_data
    )

    backup_dir = backup_existing_model()

    atomic_torch_save(
        state,
        MODELS / "action_classifier.pt"
    )

    candidate.replace(
        MODELS / "action_classifier.onnx"
    )

    (
        MODELS / "action_settings.json"
    ).unlink(
        missing_ok=True
    )

    report["model_deployed"] = True

    report["classifier_sha256"] = file_hash(
        MODELS / "action_classifier.onnx"
    )

    save_json(
        RESULTS / "training_report.json",
        report
    )

    print(
        "Candidate deployed successfully."
    )

    print(
        "Previous model backup:",
        backup_dir
    )

    print(
        "Calibration required."
    )


# ==================================================
# COMMAND LINE
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Behavior-first CCTV classifier"
        )
    )

    parser.add_argument(
        "--audit",
        action="store_true"
    )

    parser.add_argument(
        "--diagnose",
        action="store_true"
    )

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

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--promote",
        action="store_true"
    )

    parser.add_argument(
        "--architecture",
        choices=[
            "all",
            "lstm",
            "behavior_lstm"
        ],
        default="all"
    )

    args = parser.parse_args()

    if (
        FEATURE_SIZE != 627
        or SEQUENCE_LENGTH != 16
    ):

        raise RuntimeError(
            "Unexpected feature dimensions. "
            "Expected 16 x 627."
        )

    for directory in [
        DATA,
        MODELS,
        RESULTS,
        CACHE
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    torch.set_num_threads(4)

    set_seed(SEED)

    if args.audit:

        audit_dataset()

    if args.prepare:

        prepare_dataset()

    if args.diagnose:

        diagnose_features()

    if args.train:

        train_classifier(
            overwrite=args.overwrite,
            architecture=args.architecture,
            resume=args.resume
        )

    if args.promote:

        promote_candidate()

    if not any([
        args.audit,
        args.prepare,
        args.diagnose,
        args.train,
        args.promote
    ]):

        parser.print_help()


if __name__ == "__main__":

    main()
