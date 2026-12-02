
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np

import theft_detection as td

from train_classifier import (
    file_hash,
    calculate_metrics,
    validate_manifest
)

ROOT = Path(__file__).resolve().parent

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
DATA = ROOT / "training_data"

MANIFEST = DATA / "compact_manifest.json"

SETTINGS = MODELS / "action_settings.json"

REPORT = RESULTS / "accuracy_report.json"
DETAILS = RESULTS / "evaluation_details.json"

CALIBRATION_REPORT = RESULTS / "calibration_report.json"

THRESHOLDS = [
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.95
]

CONFIRMATIONS = [2, 3, 4, 5, 6]

TARGET_ACCURACY = 90.0
TARGET_PRECISION = 90.0
TARGET_RECALL = 90.0
TARGET_F1 = 90.0
TARGET_LATENCY = 1000.0


def save_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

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


def load_manifest():

    if not MANIFEST.exists():

        raise FileNotFoundError(
            "Run train_classifier.py --prepare first."
        )

    manifest = read_json(MANIFEST)

    validate_manifest(manifest)

    return manifest


def model_hashes():

    return {
        "pose": file_hash(td.POSE_MODEL),
        "features": file_hash(td.FEATURE_MODEL),
        "classifier": file_hash(td.ACTION_MODEL)
    }


def manifest_hash(manifest):

    return hashlib.sha256(
        json.dumps(
            manifest,
            sort_keys=True
        ).encode()
    ).hexdigest()


def collect_scores(
    path, detector, extractor, action_session
):

    tracker = td.Tracker()

    candidates = [
        (threshold, confirmation)
        for threshold in THRESHOLDS
        for confirmation in CONFIRMATIONS
    ]

    triggered = {
        candidate: False
        for candidate in candidates
    }

    streaks = {}

    previous_frames = {}

    peak_score = None
    classified_frames = 0

    with av.open(str(path)) as source:

        stream = source.streams.video[0]

        fps = float(
            stream.average_rate or 25
        )

        analyzer = td.TheftAnalyzer(
            fps,
            session=action_session,
            extractor=extractor,
            verbose=False
        )

        for frame_id, frame in enumerate(
            source.decode(stream)
        ):

            rgb = frame.to_ndarray(
                format="rgb24"
            )

            detections = detector.detect(rgb)

            tracks = tracker.update(
                detections, frame_id
            )

            analyzer.update(
                tracks, frame_id, rgb
            )

            if analyzer.scores:
                classified_frames += 1

            for pid, score in analyzer.scores.items():

                score = float(score)

                if peak_score is None:
                    peak_score = score
                else:
                    peak_score = max(peak_score, score)

                consecutive = (
                    previous_frames.get(pid, -2)
                    == frame_id - 1
                )

                for threshold in THRESHOLDS:

                    key = (pid, threshold)

                    if score >= threshold:

                        previous = (
                            streaks.get(key, 0)
                            if consecutive else 0
                        )

                        streaks[key] = previous + 1

                    else:

                        streaks[key] = 0

                    for confirmation in CONFIRMATIONS:

                        if streaks[key] >= confirmation:

                            triggered[
                                (threshold, confirmation)
                            ] = True

                previous_frames[pid] = frame_id

            for pid in list(previous_frames):

                if frame_id - previous_frames[pid] > 150:

                    previous_frames.pop(pid, None)

                    for threshold in THRESHOLDS:
                        streaks.pop(
                            (pid, threshold), None
                        )

    return {
        "peak_score": peak_score,
        "classified_frames": classified_frames,
        "predictions": {
            f"{threshold:.2f}_{confirmation}": int(value)
            for (threshold, confirmation), value
            in triggered.items()
        }
    }


def calibrate():

    manifest = load_manifest()

    validation = [
        item for item in manifest
        if item["split"] == "val"
    ]

    hashes = model_hashes()

    detector = td.ObjectDetector()
    extractor = td.FeatureExtractor()

    action_session = td.create_session(
        td.ACTION_MODEL, 2
    )

    records = []
    failures = []

    print("=" * 60)
    print("VALIDATION THRESHOLD CALIBRATION")
    print("=" * 60)

    for index, item in enumerate(validation, 1):

        path = ROOT / item["path"]

        print(
            f"[{index}/{len(validation)}] "
            f"{path.name}"
        )

        try:

            result = collect_scores(
                path,
                detector,
                extractor,
                action_session
            )

            if not result["classified_frames"]:
                print("WARNING: no usable person sequences; counted as no alert")
            records.append({
                "video": item["path"],
                "actual": item["label"],
                **result
            })

            print(
                "Peak score:",
                result["peak_score"]
            )

        except Exception as error:

            failures.append({
                "video": item["path"],
                "error": str(error)
            })

            print("FAILED:", error)

    if not records:
        raise RuntimeError(
            "No validation videos processed."
        )

    if failures:

        save_json(
            CALIBRATION_REPORT,
            {
                "complete": False,
                "failures": failures,
                "records": records
            }
        )

        raise RuntimeError(
            "Calibration incomplete. Resolve failed videos."
        )

    actual = [
        record["actual"]
        for record in records
    ]

    if set(actual) != {0, 1}:
        raise RuntimeError(
            "Both validation classes are required."
        )

    comparisons = []

    for threshold in THRESHOLDS:

        for confirmation in CONFIRMATIONS:

            key = f"{threshold:.2f}_{confirmation}"

            predicted = [
                record["predictions"][key]
                for record in records
            ]

            metrics = calculate_metrics(
                actual, predicted
            )

            selection_score = (
                0.70 * metrics["f2"]
                + 0.30 * metrics["specificity"]
            )

            comparisons.append({
                "alert_threshold": threshold,
                "confirm_frames": confirmation,
                "selection_score": selection_score,
                **metrics
            })

    # Prefer high recall without accepting unlimited false alarms.
    eligible = [
        row for row in comparisons
        if row["specificity"] >= 0.70
    ]

    best = max(
        eligible or comparisons,
        key=lambda row: (
            row["selection_score"],
            row["recall"],
            row["precision"]
        )
    )

    settings = {
        "alert_threshold": best["alert_threshold"],
        "normal_threshold": round(
            min(
                0.40,
                best["alert_threshold"] - 0.10
            ), 2
        ),
        "confirm_frames": best["confirm_frames"],
        "clear_frames": 5,
        "model_hashes": hashes,
        "manifest_hash": manifest_hash(manifest),
        "calibrated_on": "validation",
        "specificity_floor_met": bool(eligible)
    }

    save_json(SETTINGS, settings)

    save_json(
        CALIBRATION_REPORT,
        {
            "complete": True,
            "validation_videos": len(records),
            "selected": best,
            "settings": settings,
            "comparisons": comparisons,
            "records": records
        }
    )

    print("\nSELECTED SETTINGS")

    print(json.dumps(
        settings, indent=4
    ))

    print("\nVALIDATION METRICS")

    print(json.dumps(
        best, indent=4
    ))

    if not eligible:

        print(
            "WARNING: No candidate achieved "
            "70% validation specificity."
        )


def apply_settings(manifest):

    if not SETTINGS.exists():

        raise FileNotFoundError(
            "Run evaluate.py --calibrate first."
        )

    settings = read_json(SETTINGS)

    if settings["model_hashes"] != model_hashes():

        raise RuntimeError(
            "Models changed. Recalibrate before testing."
        )

    if settings["manifest_hash"] != manifest_hash(manifest):

        raise RuntimeError(
            "Dataset split changed. Recalibration required."
        )

    td.ALERT_THRESHOLD = float(
        settings["alert_threshold"]
    )

    td.NORMAL_THRESHOLD = float(
        settings["normal_threshold"]
    )

    td.CONFIRM_FRAMES = int(
        settings["confirm_frames"]
    )

    td.CLEAR_FRAMES = int(
        settings["clear_frames"]
    )

    return settings


def percent(value):

    return round(float(value) * 100, 2)


def evaluate():

    manifest = load_manifest()

    settings = apply_settings(manifest)

    test = [
        item for item in manifest
        if item["split"] == "test"
    ]

    detector = td.ObjectDetector()
    extractor = td.FeatureExtractor()

    action_session = td.create_session(
        td.ACTION_MODEL, 2
    )

    records = []
    failures = []
    all_latencies = []

    total_frames = 0
    total_classified = 0
    total_processing_time = 0.0
    total_duration = 0.0

    normal_alerts = 0
    normal_duration = 0.0

    print("=" * 60)
    print("HELD-OUT VIDEO EVALUATION")
    print("=" * 60)

    print("Test videos:", len(test))
    print("Alert threshold:", td.ALERT_THRESHOLD)
    print("Confirmation frames:", td.CONFIRM_FRAMES)

    for index, item in enumerate(test, 1):

        path = ROOT / item["path"]
        actual = int(item["label"])

        print(
            f"\n[{index}/{len(test)}] "
            f"{path.name}"
        )

        try:

            result = td.process_video(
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

        predicted = int(len(alerts) > 0)

        if actual == 1 and predicted == 1:
            category = "TP"

        elif actual == 0 and predicted == 0:
            category = "TN"

        elif actual == 0 and predicted == 1:
            category = "FP"

        else:
            category = "FN"

        record = {
            "video": item["path"],
            "sha256": item["sha256"],
            "actual": actual,
            "predicted": predicted,
            "category": category,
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

        total_classified += performance[
            "classified_frames"
        ]

        total_processing_time += performance[
            "processing_time_seconds"
        ]

        total_duration += performance[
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

        print("Result:", category)
        print("Alerts:", len(alerts))

        print(
            "Average latency:",
            performance["average_latency_ms"],
            "ms"
        )

        if performance["classified_frames"] == 0:

            print(
                "WARNING: No usable classifications."
            )

        save_json(
            DETAILS,
            {
                "completed": records,
                "failures": failures
            }
        )

    if not records or not all_latencies:

        raise RuntimeError(
            "No successful test results."
        )

    actual = [
        record["actual"]
        for record in records
    ]

    predicted = [
        record["predicted"]
        for record in records
    ]

    metrics = calculate_metrics(
        actual, predicted
    )

    values = np.asarray(
        all_latencies,
        dtype=np.float64
    )

    complete = (
        len(records) == len(test)
        and not failures
    )

    false_negatives = [
        record for record in records
        if record["category"] == "FN"
    ]

    false_positives = [
        record for record in records
        if record["category"] == "FP"
    ]

    no_classification = [
        record["video"]
        for record in records
        if record["classified_frames"] == 0
    ]

    accuracy = percent(metrics["accuracy"])
    precision = percent(metrics["precision"])
    recall = percent(metrics["recall"])
    f1 = percent(metrics["f1"])

    report = {
        "evaluation_type": "held_out_video_level",
        "evaluation_complete": complete,

        "dataset": {
            "total_eligible_videos": len(manifest),
            "training_videos": sum(
                item["split"] == "train"
                for item in manifest
            ),
            "validation_videos": sum(
                item["split"] == "val"
                for item in manifest
            ),
            "test_videos": len(test),
            "processed_test_videos": len(records),
            "failed_test_videos": len(failures),
            "normal_test_videos": sum(
                item["label"] == 0
                for item in test
            ),
            "shoplifting_test_videos": sum(
                item["label"] == 1
                for item in test
            )
        },

        "metrics": {
            "accuracy_percent": accuracy,
            "precision_percent": precision,
            "recall_percent": recall,
            "f1_percent": f1,
            "f2_percent": percent(metrics["f2"]),
            "specificity_percent": percent(
                metrics["specificity"]
            ),
            "false_positive_rate_percent": percent(
                1 - metrics["specificity"]
            ),
            "false_negative_rate_percent": percent(
                1 - metrics["recall"]
            )
        },

        "confusion_matrix": {
            "true_positive": metrics["tp"],
            "true_negative": metrics["tn"],
            "false_positive": metrics["fp"],
            "false_negative": metrics["fn"]
        },

        "performance": {
            "total_frames": total_frames,
            "classified_frames": total_classified,
            "classified_frame_percent": round(
                total_classified
                / max(total_frames, 1) * 100,
                2
            ),
            "average_latency_ms": round(
                float(values.mean()), 2
            ),
            "median_latency_ms": round(
                float(np.median(values)), 2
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
                float(np.mean(values < TARGET_LATENCY))
                * 100,
                2
            ),
            "processing_fps": round(
                total_frames
                / max(total_processing_time, 1e-6),
                2
            ),
            "processing_time_seconds": round(
                total_processing_time, 2
            ),
            "source_video_seconds": round(
                total_duration, 2
            ),
            "false_alerts_per_normal_minute": (
                round(
                    normal_alerts / (normal_duration / 60),
                    3
                )
                if normal_duration > 0 else None
            ),
            "all_videos_real_time_throughput": all(
                record["performance"][
                    "real_time_throughput"
                ]
                for record in records
            ),
            "frame_skipping": False,
            "providers": records[0]["performance"]["providers"],
            "video_rendering_included": False,
            "live_camera_latency_verified": False
        },

        "targets": {
            "accuracy_target_met": (
                complete
                and metrics["accuracy"] >= 0.90
            ),
            "precision_target_met": (
                complete
                and metrics["precision"] >= 0.90
            ),
            "recall_target_met": (
                complete
                and metrics["recall"] >= 0.90
            ),
            "f1_target_met": (
                complete
                and metrics["f1"] >= 0.90
            ),
            "all_processed_frames_sub_second": bool(
                complete
                and values.max() < TARGET_LATENCY
            )
        },

        "false_negative_videos": [
            record["video"]
            for record in false_negatives
        ],

        "false_positive_videos": [
            record["video"]
            for record in false_positives
        ],

        "videos_without_classification": no_classification,

        "settings": settings,

        "model_hashes": model_hashes(),

        "limitations": [
            "Metrics are video-level, not event-level.",
            "Any alert in a positive video counts as positive.",
            "Correct event timing and person identity are not verified.",
            "Exact duplicates are excluded.",
            "Related recordings and near duplicates may remain.",
            "Dataset labels are not independently audited.",
            "Previously evaluated test videos remain reserved.",
            "No-classification videos count as no-alert predictions.",
            "Latency excludes rendering and video encoding.",
            "Live CCTV latency is not verified."
        ]
    }

    save_json(REPORT, report)

    save_json(
        DETAILS,
        {
            "completed": records,
            "failures": failures,
            "false_negatives": false_negatives,
            "false_positives": false_positives
        }
    )

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(f"Accuracy  : {accuracy:.2f}%")
    print(f"Precision : {precision:.2f}%")
    print(f"Recall    : {recall:.2f}%")
    print(f"F1 Score  : {f1:.2f}%")

    print("\nCONFUSION MATRIX")

    print("TP:", metrics["tp"])
    print("TN:", metrics["tn"])
    print("FP:", metrics["fp"])
    print("FN:", metrics["fn"])

    print("\nPERFORMANCE")

    print(
        "Average latency:",
        report["performance"]["average_latency_ms"],
        "ms"
    )

    print(
        "Maximum latency:",
        report["performance"]["maximum_latency_ms"],
        "ms"
    )

    print(
        "Processing FPS:",
        report["performance"]["processing_fps"]
    )

    print(
        "Sub-second frames:",
        report["performance"]["sub_second_percent"],
        "%"
    )

    print("\nMISSED SUSPICIOUS VIDEOS")

    for record in false_negatives:
        print(record["video"])

    print("\nFALSE ALARM VIDEOS")

    for record in false_positives:
        print(record["video"])

    print("\nReport:", REPORT)
    print("Details:", DETAILS)

    if not complete:

        print(
            "WARNING: Evaluation incomplete."
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--calibrate",
        action="store_true"
    )

    parser.add_argument(
        "--prepare-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.prepare_only:

        manifest = load_manifest()

        for split in ["train", "val", "test"]:

            for label in [0, 1]:

                count = sum(
                    item["split"] == split
                    and item["label"] == label
                    for item in manifest
                )

                name = (
                    "normal" if label == 0
                    else "shoplifting"
                )

                print(f"{split}/{name}: {count}")

    elif args.calibrate:

        calibrate()

    else:

        evaluate()


if __name__ == "__main__":
    main()
