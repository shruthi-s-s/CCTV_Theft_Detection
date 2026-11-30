
import json
import random
import hashlib
import argparse

from pathlib import Path

import numpy as np

from theft_detection import (
    ObjectDetector,
    FeatureExtractor,
    create_session,
    process_video,
    ACTION_MODEL,
    POSE_MODEL,
    FEATURE_MODEL,
    ALERT_THRESHOLD,
    NORMAL_THRESHOLD,
    CONFIRM_FRAMES,
    CLEAR_FRAMES,
    save_json
)


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset"
TRAINING = ROOT / "training_data"
RESULTS = ROOT / "results"

MANIFEST = RESULTS / "test_manifest.json"
REPORT = RESULTS / "accuracy_report.json"
DETAILS = RESULTS / "evaluation_details.json"

SEED = 42
TEST_PER_CLASS = 50

EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv"
}


# ==================================================
# FILE HASHING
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


# ==================================================
# EXCLUDE TRAINING AND VALIDATION VIDEOS
# ==================================================

def get_excluded_hashes():

    excluded = set()

    for split in ["train", "val"]:

        for label in ["normal", "suspicious"]:

            folder = TRAINING / split / label

            videos = get_videos(folder)

            if not videos:

                raise RuntimeError(
                    f"Cannot verify training exclusion: {folder}"
                )

            for path in videos:

                excluded.add(file_hash(path))

    original = ROOT / "videos" / "input.mp4"

    if original.exists():
        excluded.add(file_hash(original))

    training_manifest = TRAINING / "manifest.json"

    if training_manifest.exists():

        entries = json.loads(
            training_manifest.read_text(
                encoding="utf-8"
            )
        )

        for item in entries:

            if item.get("sha256"):
                excluded.add(item["sha256"])

            source = Path(item.get("source", ""))

            if source.is_file():
                excluded.add(file_hash(source))

    return excluded


# ==================================================
# FIXED TEST DATASET
# ==================================================

def prepare_test_set(per_class):

    RESULTS.mkdir(exist_ok=True)

    excluded = get_excluded_hashes()

    if MANIFEST.exists():

        manifest = json.loads(
            MANIFEST.read_text(
                encoding="utf-8"
            )
        )

        seen = set()

        for item in manifest:

            path = ROOT / item["path"]

            if not path.is_file():
                raise FileNotFoundError(path)

            digest = file_hash(path)

            if digest != item["sha256"]:

                raise RuntimeError(
                    f"Test video changed: {path}"
                )

            if digest in excluded:

                raise RuntimeError(
                    f"Training/test overlap: {path}"
                )

            if digest in seen:

                raise RuntimeError(
                    f"Duplicate test video: {path}"
                )

            if item["label"] not in [0, 1]:
                raise ValueError("Invalid test label.")

            seen.add(digest)

        if not manifest:
            raise RuntimeError("Empty test manifest.")

        if set(item["label"] for item in manifest) != {0, 1}:
            raise RuntimeError("Both test classes are required.")

        print("Using existing fixed test manifest.")

        return manifest

    print("Scanning dataset for exact duplicates...")

    grouped = {}

    sources = {
        0: get_videos(DATASET / "normal"),
        1: get_videos(DATASET / "shoplifting")
    }

    for label, paths in sources.items():

        for path in paths:

            digest = file_hash(path)

            if digest in excluded:
                continue

            grouped.setdefault(
                digest, []
            ).append((label, path))

    candidates = {
        0: [],
        1: []
    }

    for digest, entries in grouped.items():

        labels = {
            label for label, path in entries
        }

        if len(labels) != 1:
            continue

        label, path = entries[0]

        candidates[label].append({
            "path": path.relative_to(ROOT).as_posix(),
            "label": label,
            "sha256": digest
        })

    rng = random.Random(SEED)

    manifest = []

    for label in [0, 1]:

        entries = candidates[label]

        if len(entries) < per_class:

            raise RuntimeError(
                f"Only {len(entries)} eligible "
                f"videos for class {label}"
            )

        rng.shuffle(entries)

        manifest.extend(
            entries[:per_class]
        )

    rng.shuffle(manifest)

    save_json(MANIFEST, manifest)

    print("Test manifest saved:", MANIFEST)
    print("Test videos:", len(manifest))

    return manifest


# ==================================================
# METRICS
# ==================================================

def safe_divide(a, b):

    return a / b if b else None


def percent(value):

    if value is None:
        return None

    return round(value * 100, 2)


def calculate_metrics(records):

    tp = sum(
        r["actual"] == 1
        and r["predicted"] == 1
        for r in records
    )

    tn = sum(
        r["actual"] == 0
        and r["predicted"] == 0
        for r in records
    )

    fp = sum(
        r["actual"] == 0
        and r["predicted"] == 1
        for r in records
    )

    fn = sum(
        r["actual"] == 1
        and r["predicted"] == 0
        for r in records
    )

    accuracy = safe_divide(
        tp + tn,
        tp + tn + fp + fn
    )

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    specificity = safe_divide(tn, tn + fp)

    fpr = safe_divide(fp, fp + tn)

    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy_percent": percent(accuracy),
        "precision_percent": percent(precision),
        "recall_percent": percent(recall),
        "f1_percent": percent(f1),
        "specificity_percent": percent(specificity),
        "false_positive_rate_percent": percent(fpr)
    }


# ==================================================
# MAIN EVALUATION
# ==================================================

def evaluate(per_class):

    manifest = prepare_test_set(per_class)

    detector = ObjectDetector()

    extractor = FeatureExtractor()

    action_session = create_session(
        ACTION_MODEL, 2
    )

    records = []
    failures = []
    all_latencies = []

    total_frames = 0
    total_classified_frames = 0
    total_processing_time = 0.0
    total_video_duration = 0.0

    normal_alerts = 0
    normal_duration = 0.0

    print("=" * 60)
    print("HELD-OUT VIDEO EVALUATION")
    print("=" * 60)

    for index, item in enumerate(
        manifest, start=1
    ):

        path = ROOT / item["path"]

        actual = int(item["label"])

        print(
            f"\n[{index}/{len(manifest)}] "
            f"{path.name}"
        )

        try:

            result = process_video(
                path,
                output_path=None,
                detector=detector,
                extractor=extractor,
                action_session=action_session,
                verbose=False
            )

        except Exception as error:

            failures.append({
                "video": item["path"],
                "actual": actual,
                "error": str(error)
            })

            print("FAILED:", error)

            continue

        alerts = result["alerts"]

        performance = result["performance"]

        # Clip-level prediction:
        # At least one alert means positive.
        predicted = int(len(alerts) > 0)

        record = {
            "video": item["path"],
            "actual": actual,
            "predicted": predicted,
            "correct": actual == predicted,
            "alert_count": len(alerts),
            "classified_frames": performance[
                "classified_frames"
            ],
            "alerts": alerts,
            "performance": performance
        }

        records.append(record)

        all_latencies.extend(
            result["latencies"]
        )

        total_frames += performance[
            "frames_processed"
        ]

        total_classified_frames += performance[
            "classified_frames"
        ]

        total_processing_time += performance[
            "processing_time_seconds"
        ]

        total_video_duration += performance[
            "video_duration_seconds"
        ]

        if actual == 0:

            normal_alerts += len(alerts)

            normal_duration += performance[
                "video_duration_seconds"
            ]

        print(
            "Actual:",
            "Shoplifting" if actual else "Normal"
        )

        print(
            "Predicted:",
            "Suspicious" if predicted else "Normal"
        )

        print("Alerts:", len(alerts))

        print(
            "Latency:",
            performance["average_latency_ms"],
            "ms"
        )

        print(
            "Result:",
            "CORRECT" if actual == predicted
            else "INCORRECT"
        )

        # Save partial progress.
        save_json(
            DETAILS,
            {
                "completed": records,
                "failures": failures
            }
        )

    if not records:
        raise RuntimeError(
            "No test videos were successfully evaluated."
        )

    metrics = calculate_metrics(records)

    values = np.asarray(
        all_latencies,
        dtype=np.float64
    )

    complete = len(records) == len(manifest)

    report = {
        "evaluation_type": "held_out_video_level",
        "evaluation_complete": complete,
        "test_videos_selected": len(manifest),
        "test_videos_processed": len(records),
        "failed_videos": len(failures),
        "normal_videos_processed": sum(
            r["actual"] == 0 for r in records
        ),
        "shoplifting_videos_processed": sum(
            r["actual"] == 1 for r in records
        ),
        "videos_without_classification": sum(
            r["classified_frames"] == 0
            for r in records
        ),
        "exact_duplicate_exclusion": True,
        "source_recording_independence_verified": False,
        "metrics": metrics,
        "performance": {
            "total_frames": total_frames,
            "classified_frames": total_classified_frames,
            "classified_frame_percent": percent(
                safe_divide(
                    total_classified_frames,
                    total_frames
                )
            ),
            "average_latency_ms": round(
                float(values.mean()), 2
            ),
            "p95_latency_ms": round(
                float(np.percentile(values, 95)), 2
            ),
            "p99_latency_ms": round(
                float(np.percentile(values, 99)), 2
            ),
            "maximum_latency_ms": round(
                float(values.max()), 2
            ),
            "sub_second_percent": round(
                float(np.mean(values < 1000)) * 100,
                2
            ),
            "processing_fps": round(
                total_frames
                / max(total_processing_time, 1e-6),
                2
            ),
            "source_video_seconds": round(
                total_video_duration, 2
            ),
            "processing_time_seconds": round(
                total_processing_time, 2
            ),
            "all_videos_real_time_throughput": all(
                r["performance"]["real_time_throughput"]
                for r in records
            ),
            "false_alerts_per_normal_minute": (
                round(
                    normal_alerts / (normal_duration / 60),
                    3
                )
                if normal_duration > 0
                else None
            ),
            "video_rendering_included": False,
            "live_camera_latency_verified": False
        },
        "settings": {
            "alert_threshold": ALERT_THRESHOLD,
            "normal_threshold": NORMAL_THRESHOLD,
            "confirm_frames": CONFIRM_FRAMES,
            "clear_frames": CLEAR_FRAMES,
            "frame_skipping": False,
            "device": "CPU"
        },
        "model_hashes": {
            "pose": file_hash(POSE_MODEL),
            "features": file_hash(FEATURE_MODEL),
            "classifier": file_hash(ACTION_MODEL)
        },
        "limitations": [
            "Metrics use dataset video-level labels.",
            "Any alert in a positive video counts as a positive prediction.",
            "Correct event timing and person identity are not verified.",
            "Exact duplicates are excluded, but related recordings may remain.",
            "Videos with no usable classification are counted as no-alert predictions.",
            "Inference latency excludes visualization and video encoding.",
            "Dataset labels have not been independently audited."
        ]
    }

    report["targets"] = {
        "accuracy_90_percent": (
            complete
            and metrics["accuracy_percent"] is not None
            and metrics["accuracy_percent"] >= 90
        ),
        "precision_90_percent": (
            complete
            and metrics["precision_percent"] is not None
            and metrics["precision_percent"] >= 90
        ),
        "recall_90_percent": (
            complete
            and metrics["recall_percent"] is not None
            and metrics["recall_percent"] >= 90
        ),
        "f1_90_percent": (
            complete
            and metrics["f1_percent"] is not None
            and metrics["f1_percent"] >= 90
        ),
        "all_processed_frames_sub_second": bool(
            complete and values.max() < 1000
        )
    }

    save_json(REPORT, report)

    save_json(
        DETAILS,
        {
            "completed": records,
            "failures": failures
        }
    )

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=4
        )
    )

    print("\nReport:", REPORT)
    print("Details:", DETAILS)

    if not complete:

        print(
            "WARNING: Some test videos failed. "
            "Metrics are incomplete."
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--per-class",
        type=int,
        default=TEST_PER_CLASS
    )

    parser.add_argument(
        "--prepare-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.per_class <= 0:
        raise ValueError(
            "Test count must be positive."
        )

    if args.prepare_only:

        manifest = prepare_test_set(
            args.per_class
        )

        print(
            "Test manifest ready:",
            len(manifest),
            "videos"
        )

    else:

        evaluate(args.per_class)


if __name__ == "__main__":
    main()
