
import os
import json
import time
import hashlib

from pathlib import Path
from fractions import Fraction
from collections import deque

import av
import numpy as np
import onnxruntime as ort

from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

MODELS = ROOT / "models"
RESULTS = ROOT / "results"

INPUT = ROOT / "videos" / "input.mp4"
OUTPUT = RESULTS / "theft_output.mp4"

POSE_MODEL = MODELS / "yolo11n-pose.onnx"
FEATURE_MODEL = MODELS / "mobilenet_features.onnx"
ACTION_MODEL = MODELS / "action_classifier.onnx"

SETTINGS = MODELS / "action_settings.json"

FEATURE_SIZE = 627
SEQUENCE_LENGTH = 16

ALERT_THRESHOLD = 0.80
NORMAL_THRESHOLD = 0.40

CONFIRM_FRAMES = 3
CLEAR_FRAMES = 5

KEYPOINT_CONFIDENCE = 0.35

SHOW_SKELETON = True
SHOW_KEYPOINTS = True
SHOW_PERSON_ID = True
SHOW_CONFIDENCE = True
SHOW_INFO_PANEL = True

VIDEO_CRF = 18
VIDEO_PRESET = "veryfast"

NORMAL_COLOR = "#00FF00"
SUSPICIOUS_COLOR = "#FF0000"
ANALYZING_COLOR = "#FFFF00"
LABEL_BACKGROUND = "#FF00FF"

FACE_COLOR = "#00FF00"
ARM_COLOR = "#009DFF"
TORSO_COLOR = "#FF00FF"
LEG_COLOR = "#FF9C32"

SKELETON_GROUPS = [
    (
        [
            (0, 1), (0, 2), (1, 3),
            (2, 4), (3, 5), (4, 6)
        ],
        FACE_COLOR
    ),
    (
        [
            (5, 6), (5, 7), (7, 9),
            (6, 8), (8, 10)
        ],
        ARM_COLOR
    ),
    (
        [
            (5, 11), (6, 12), (11, 12)
        ],
        TORSO_COLOR
    ),
    (
        [
            (11, 13), (13, 15),
            (12, 14), (14, 16)
        ],
        LEG_COLOR
    )
]


# ==================================================
# CALIBRATED SETTINGS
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


def load_calibrated_settings():

    global ALERT_THRESHOLD
    global NORMAL_THRESHOLD
    global CONFIRM_FRAMES
    global CLEAR_FRAMES

    if not SETTINGS.exists():

        print(
            "Calibration settings not found. "
            "Using default thresholds."
        )

        return False

    try:

        settings = json.loads(
            SETTINGS.read_text(encoding="utf-8")
        )

        paths = {
            "pose": POSE_MODEL,
            "features": FEATURE_MODEL,
            "classifier": ACTION_MODEL
        }

        expected_hashes = settings.get(
            "model_hashes", {}
        )

        for name, path in paths.items():

            if not path.exists():
                return False

            if file_hash(path) != expected_hashes.get(name):

                print(
                    "Calibration outdated. "
                    "Using default thresholds."
                )

                return False

        alert = float(
            settings["alert_threshold"]
        )

        normal = float(
            settings["normal_threshold"]
        )

        confirm = int(
            settings["confirm_frames"]
        )

        clear = int(
            settings["clear_frames"]
        )

        if not 0 <= normal < alert <= 1:

            raise ValueError(
                "Invalid calibrated thresholds."
            )

        if confirm < 1 or clear < 1:

            raise ValueError(
                "Invalid confirmation settings."
            )

        ALERT_THRESHOLD = alert
        NORMAL_THRESHOLD = normal
        CONFIRM_FRAMES = confirm
        CLEAR_FRAMES = clear

        print("Calibrated settings loaded.")
        print("Alert threshold:", ALERT_THRESHOLD)
        print("Normal threshold:", NORMAL_THRESHOLD)
        print("Confirmation frames:", CONFIRM_FRAMES)
        print("Clear frames:", CLEAR_FRAMES)

        return True

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError
    ) as error:

        print("Calibration error:", error)
        print("Using default thresholds.")

        return False


# ==================================================
# ONNX SESSION
# ==================================================

def create_session(path, threads=2):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(path)

    options = ort.SessionOptions()

    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    return ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )


# ==================================================
# IOU AND CENTER
# ==================================================

def iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0])
        * max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0])
        * max(0, b[3] - b[1])
    )

    return intersection / max(
        area_a + area_b - intersection,
        1e-6
    )


def center(box):

    return np.array([
        (box[0] + box[2]) / 2,
        (box[1] + box[3]) / 2
    ])


# ==================================================
# YOLO11 POSE DETECTOR
# ==================================================

class ObjectDetector:

    def __init__(
        self,
        model_path=POSE_MODEL,
        confidence=0.35
    ):

        self.session = create_session(
            model_path,
            min(4, os.cpu_count() or 2)
        )

        self.input = (
            self.session.get_inputs()[0]
        )

        self.height = int(
            self.input.shape[2]
        )

        self.width = int(
            self.input.shape[3]
        )

        self.confidence = confidence

        print("YOLO11n Pose CPU initialized")

    def detect(self, rgb):

        h, w = rgb.shape[:2]

        scale = min(
            self.width / w,
            self.height / h
        )

        nw = max(1, round(w * scale))
        nh = max(1, round(h * scale))

        px = (self.width - nw) // 2
        py = (self.height - nh) // 2

        sx = nw / w
        sy = nh / h

        image = Image.fromarray(rgb).resize(
            (nw, nh),
            Image.Resampling.BILINEAR
        )

        canvas = Image.new(
            "RGB",
            (self.width, self.height),
            (114, 114, 114)
        )

        canvas.paste(image, (px, py))

        tensor = np.asarray(
            canvas,
            dtype=np.float32
        ) / 255.0

        tensor = np.ascontiguousarray(
            tensor.transpose(2, 0, 1)[None]
        )

        output = self.session.run(
            None,
            {self.input.name: tensor}
        )[0]

        output = np.squeeze(output)

        if output.ndim != 2:

            raise ValueError(
                f"Unexpected pose output: {output.shape}"
            )

        if output.shape[0] == 56:

            output = output.T

        if output.shape[1] != 56:

            raise ValueError(
                f"Expected 56 pose features: {output.shape}"
            )

        output = output[
            output[:, 4] >= self.confidence
        ]

        detections = []

        for row in output:

            if not np.isfinite(row[:5]).all():
                continue

            cx, cy, bw, bh = row[:4]

            box = np.array([
                (cx - bw / 2 - px) / sx,
                (cy - bh / 2 - py) / sy,
                (cx + bw / 2 - px) / sx,
                (cy + bh / 2 - py) / sy
            ], dtype=float)

            box[[0, 2]] = np.clip(
                box[[0, 2]], 0, w - 1
            )

            box[[1, 3]] = np.clip(
                box[[1, 3]], 0, h - 1
            )

            if box[2] <= box[0]:
                continue

            if box[3] <= box[1]:
                continue

            kp = row[5:].reshape(
                17, 3
            ).copy()

            kp[:, 0] = (
                kp[:, 0] - px
            ) / sx

            kp[:, 1] = (
                kp[:, 1] - py
            ) / sy

            detections.append({
                "class": "person",
                "box": box,
                "score": float(row[4]),
                "keypoints": kp
            })

        detections.sort(
            key=lambda d: d["score"],
            reverse=True
        )

        kept = []

        for det in detections:

            duplicate = any(
                iou(det["box"], k["box"]) > 0.45
                for k in kept
            )

            if not duplicate:

                kept.append(det)

        return kept


# ==================================================
# MOBILENET FEATURE EXTRACTION
# ==================================================

class FeatureExtractor:

    def __init__(self):

        self.session = create_session(
            FEATURE_MODEL, 2
        )

        self.input_name = (
            self.session.get_inputs()[0].name
        )

        self.mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )

        self.std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )

        print("MobileNetV3 feature extractor initialized")

    def extract(self, rgb, track):

        h, w = rgb.shape[:2]

        box = np.asarray(
            track["box"],
            dtype=np.float32
        )

        if not np.isfinite(box).all():
            return None

        x1, y1, x2, y2 = box

        x1 = max(0, int(x1))
        y1 = max(0, int(y1))

        x2 = min(w, int(np.ceil(x2)))
        y2 = min(h, int(np.ceil(y2)))

        if x2 <= x1 or y2 <= y1:

            return None

        crop = rgb[y1:y2, x1:x2]

        if crop.size == 0:

            return None

        image = Image.fromarray(crop).resize(
            (160, 160),
            Image.Resampling.BILINEAR
        )

        tensor = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        tensor = (
            tensor - self.mean
        ) / self.std

        tensor = np.ascontiguousarray(
            tensor.transpose(2, 0, 1)[None]
        )

        visual = self.session.run(
            None,
            {self.input_name: tensor}
        )[0].reshape(-1)

        kp = np.asarray(
            track["keypoints"],
            dtype=np.float32
        ).copy()

        bw = max(
            box[2] - box[0], 1.0
        )

        bh = max(
            box[3] - box[1], 1.0
        )

        kp[:, 0] = (
            kp[:, 0] - box[0]
        ) / bw

        kp[:, 1] = (
            kp[:, 1] - box[1]
        ) / bh

        invalid = (
            (kp[:, 2] < 0.30)
            | (~np.isfinite(kp).all(axis=1))
        )

        kp[invalid] = 0

        features = np.concatenate([
            visual,
            kp.reshape(-1)
        ]).astype(np.float32)

        if features.size != FEATURE_SIZE:

            raise ValueError(
                f"Unexpected feature size: {features.size}"
            )

        if not np.isfinite(features).all():

            return None

        return features


# ==================================================
# MULTI-PERSON TRACKER
# ==================================================

class Tracker:

    def __init__(self, max_age=25):

        self.tracks = {}
        self.next_id = 1
        self.max_age = max_age

    def update(self, detections, frame_id):

        for tid in list(self.tracks):

            if (
                frame_id
                - self.tracks[tid]["last_seen"]
                > self.max_age
            ):

                del self.tracks[tid]

        ids = list(self.tracks)

        matched = set()

        if ids and detections:

            cost = np.full(
                (len(ids), len(detections)),
                100000.0
            )

            for i, tid in enumerate(ids):

                track = self.tracks[tid]

                dt = max(
                    1,
                    frame_id - track["last_seen"]
                )

                predicted = track["box"].copy()

                displacement = (
                    track["velocity"] * min(dt, 5)
                )

                predicted[[0, 2]] += displacement[0]
                predicted[[1, 3]] += displacement[1]

                for j, det in enumerate(detections):

                    overlap = iou(
                        predicted,
                        det["box"]
                    )

                    distance = np.linalg.norm(
                        center(predicted)
                        - center(det["box"])
                    )

                    scale = max(
                        predicted[3] - predicted[1],
                        1
                    )

                    distance /= scale

                    if (
                        overlap < 0.10
                        and distance > 0.30
                    ):
                        continue

                    cost[i, j] = (
                        0.75 * (1 - overlap)
                        + 0.25 * distance
                    )

            rows, cols = linear_sum_assignment(
                cost
            )

            for i, j in zip(rows, cols):

                if cost[i, j] >= 100000:
                    continue

                track = self.tracks[ids[i]]

                det = detections[j]

                dt = max(
                    1,
                    frame_id - track["last_seen"]
                )

                velocity = (
                    center(det["box"])
                    - center(track["raw_box"])
                ) / dt

                track["velocity"] = (
                    0.60 * track["velocity"]
                    + 0.40 * velocity
                )

                track["box"] = (
                    0.20 * track["box"]
                    + 0.80 * det["box"]
                )

                track["raw_box"] = (
                    det["box"].copy()
                )

                track["keypoints"] = (
                    det["keypoints"].copy()
                )

                track["score"] = det["score"]
                track["last_seen"] = frame_id
                track["hits"] += 1

                matched.add(j)

        for j, det in enumerate(detections):

            if j in matched:

                continue

            tid = self.next_id

            self.next_id += 1

            self.tracks[tid] = {
                "id": tid,
                "class": "person",
                "box": det["box"].copy(),
                "raw_box": det["box"].copy(),
                "keypoints": det["keypoints"].copy(),
                "score": det["score"],
                "velocity": np.zeros(2),
                "first_seen": frame_id,
                "last_seen": frame_id,
                "hits": 1
            }

        return list(self.tracks.values())


# ==================================================
# LSTM ACTION CLASSIFIER
# ==================================================

class TheftAnalyzer:

    def __init__(
        self,
        fps,
        session=None,
        extractor=None,
        verbose=True
    ):

        self.fps = float(fps)

        self.session = (
            session
            if session is not None
            else create_session(ACTION_MODEL, 2)
        )

        self.input_name = (
            self.session.get_inputs()[0].name
        )

        self.extractor = (
            extractor
            if extractor is not None
            else FeatureExtractor()
        )

        self.verbose = verbose

        self.states = {}
        self.alerts = []
        self.labels = {}
        self.scores = {}

        self.peak_score = None
        self.total_classifications = 0

    def reset_state(self, state):

        state["history"].clear()
        state["positive"] = 0
        state["negative"] = 0
        state["active"] = False

    def update(self, tracks, frame_id, rgb):

        self.labels = {}
        self.scores = {}

        active = set()

        for track in tracks:

            if track["last_seen"] != frame_id:
                continue

            if track["hits"] < 2:
                continue

            pid = track["id"]

            state = self.states.setdefault(
                pid,
                {
                    "history": deque(
                        maxlen=SEQUENCE_LENGTH
                    ),
                    "last": -1,
                    "positive": 0,
                    "negative": 0,
                    "active": False
                }
            )

            if frame_id - state["last"] > 1:

                self.reset_state(state)

            state["last"] = frame_id

            features = self.extractor.extract(
                rgb, track
            )

            if features is None:

                self.labels[pid] = "Analyzing"

                self.reset_state(state)

                continue

            state["history"].append(features)

            if len(state["history"]) < SEQUENCE_LENGTH:

                self.labels[pid] = "Analyzing"

                continue

            sequence = np.stack(
                state["history"]
            )[None].astype(np.float32)

            logits = self.session.run(
                None,
                {self.input_name: sequence}
            )[0][0]

            if not np.isfinite(logits).all():

                self.labels[pid] = "Analyzing"

                self.reset_state(state)

                continue

            exp = np.exp(
                logits - np.max(logits)
            )

            probabilities = exp / exp.sum()

            score = float(probabilities[1])

            self.scores[pid] = score

            self.total_classifications += 1

            if self.peak_score is None:

                self.peak_score = score

            else:

                self.peak_score = max(
                    self.peak_score,
                    score
                )

            # Consecutive positive frames required.
            if score >= ALERT_THRESHOLD:

                state["positive"] += 1
                state["negative"] = 0

            elif score <= NORMAL_THRESHOLD:

                state["negative"] += 1
                state["positive"] = 0

            else:

                state["positive"] = 0
                state["negative"] = 0

            # Activate suspicious activity alert.
            if (
                state["positive"] >= CONFIRM_FRAMES
                and not state["active"]
            ):

                state["active"] = True

                alert = {
                    "frame": int(frame_id),
                    "time_seconds": round(
                        frame_id / self.fps, 3
                    ),
                    "person_id": int(pid),
                    "object": None,
                    "event_type": "possible_concealment",
                    "confidence": round(score, 4),
                    "label": (
                        "Possible concealment - "
                        "review required"
                    )
                }

                self.alerts.append(alert)

                if self.verbose:

                    print("ALERT:", alert)

            # Clear active alert after sustained normal scores.
            if state["negative"] >= CLEAR_FRAMES:

                state["active"] = False

            if state["active"]:

                self.labels[pid] = "Suspicious"

                active.add(pid)

            elif score <= NORMAL_THRESHOLD:

                self.labels[pid] = "Normal"

            else:

                self.labels[pid] = "Analyzing"

        # Remove stale track states.
        for pid in list(self.states):

            if (
                frame_id
                - self.states[pid]["last"]
                > self.fps * 5
            ):

                del self.states[pid]

        return active


# ==================================================
# FONT CONFIGURATION
# ==================================================

def load_font(size):

    for path in [
        "arial.ttf",
        "arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf"
    ]:

        try:

            return ImageFont.truetype(
                path, size
            )

        except OSError:

            continue

    return ImageFont.load_default()


# ==================================================
# SKELETON VISUALIZATION
# ==================================================

def valid_keypoint(kp, index):

    return (
        np.isfinite(kp[index]).all()
        and kp[index, 2] >= KEYPOINT_CONFIDENCE
    )


def draw_skeleton(draw, kp, scale):

    if kp.shape != (17, 3):

        return

    line_width = max(
        2, round(2 * scale)
    )

    radius = max(
        3, round(4 * scale)
    )

    if SHOW_SKELETON:

        for connections, color in SKELETON_GROUPS:

            for a, b in connections:

                if not valid_keypoint(kp, a):
                    continue

                if not valid_keypoint(kp, b):
                    continue

                draw.line(
                    [
                        tuple(map(float, kp[a, :2])),
                        tuple(map(float, kp[b, :2]))
                    ],
                    fill=color,
                    width=line_width
                )

    if SHOW_KEYPOINTS:

        for index in range(17):

            if not valid_keypoint(kp, index):

                continue

            x, y = map(
                float, kp[index, :2]
            )

            if index <= 4:

                color = FACE_COLOR

            elif index <= 10:

                color = ARM_COLOR

            else:

                color = LEG_COLOR

            draw.ellipse(
                (
                    x - radius,
                    y - radius,
                    x + radius,
                    y + radius
                ),
                fill=color
            )


# ==================================================
# LABEL VISUALIZATION
# ==================================================

def draw_label(
    draw,
    box,
    label,
    font,
    width,
    height
):

    padding = 5

    bounds = draw.textbbox(
        (0, 0),
        label,
        font=font
    )

    tw = (
        bounds[2]
        - bounds[0]
        + padding * 2
    )

    th = (
        bounds[3]
        - bounds[1]
        + padding * 2
    )

    x = max(
        0,
        min(box[0], width - tw)
    )

    y = box[1] - th

    if y < 0:

        y = box[1]

    y = max(
        0,
        min(y, height - th)
    )

    draw.rectangle(
        (x, y, x + tw, y + th),
        fill=LABEL_BACKGROUND
    )

    draw.text(
        (
            x + padding - bounds[0],
            y + padding - bounds[1]
        ),
        label,
        fill="white",
        font=font
    )


# ==================================================
# FRAME VISUALIZATION
# ==================================================

def visualize(
    rgb,
    tracks,
    analyzer,
    frame_id,
    active,
    font,
    panel_font,
    latency,
    processing_fps
):

    image = Image.fromarray(rgb)

    draw = ImageDraw.Draw(image)

    width, height = image.size

    scale = max(
        0.75,
        height / 720.0
    )

    predictions = []

    for track in tracks:

        if track["hits"] < 2:
            continue

        if track["last_seen"] != frame_id:
            continue

        pid = int(track["id"])

        x1, y1, x2, y2 = map(
            int, track["box"]
        )

        box = [
            max(0, min(x1, width - 1)),
            max(0, min(y1, height - 1)),
            max(0, min(x2, width - 1)),
            max(0, min(y2, height - 1))
        ]

        if box[2] <= box[0]:
            continue

        if box[3] <= box[1]:
            continue

        kp = np.asarray(
            track["keypoints"],
            dtype=np.float32
        )

        status = analyzer.labels.get(
            pid,
            "Analyzing"
        )

        score = analyzer.scores.get(pid)

        color = {
            "Normal": NORMAL_COLOR,
            "Suspicious": SUSPICIOUS_COLOR,
            "Analyzing": ANALYZING_COLOR
        }[status]

        draw.rectangle(
            box,
            outline=color,
            width=max(
                2,
                round(3 * scale)
            )
        )

        draw_skeleton(
            draw,
            kp,
            scale
        )

        label = status

        if SHOW_PERSON_ID:

            label += f" | ID:{pid}"

        if SHOW_CONFIDENCE and score is not None:

            if status == "Suspicious":

                label += f" {score * 100:.0f}%"

            elif status == "Normal":

                label += f" {(1 - score) * 100:.0f}%"

            else:

                label += f" S:{score * 100:.0f}%"

        draw_label(
            draw,
            box,
            label,
            font,
            width,
            height
        )

        predictions.append({
            "id": pid,
            "class": "person",
            "box": box,
            "score": float(track["score"]),
            "keypoints": np.nan_to_num(
                kp,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            ).tolist(),
            "activity": status,
            "suspicious_score": (
                round(score, 4)
                if score is not None
                else None
            ),
            "review_alert": pid in active
        })

    if SHOW_INFO_PANEL:

        lines = [
            "CCTV CONCEALMENT DETECTION",
            "YOLO11 Pose + MobileNetV3 + LSTM",
            f"Frame: {frame_id}",
            f"Total alerts: {len(analyzer.alerts)}",
            f"Active review alerts: {len(active)}",
            f"Latency: {latency:.1f} ms",
            f"Processing FPS: {processing_fps:.1f}",
            f"Alert threshold: {ALERT_THRESHOLD:.2f}",
            f"Confirmation frames: {CONFIRM_FRAMES}",
            "CPU | Human review required"
        ]

        line_height = max(
            18,
            getattr(panel_font, "size", 12) + 5
        )

        panel_width = min(
            width,
            max(
                draw.textbbox(
                    (0, 0),
                    line,
                    font=panel_font
                )[2]
                for line in lines
            ) + 20
        )

        panel_height = min(
            height,
            len(lines) * line_height + 10
        )

        draw.rectangle(
            (
                0,
                0,
                panel_width,
                panel_height
            ),
            fill="black"
        )

        for index, line in enumerate(lines):

            draw.text(
                (
                    8,
                    5 + index * line_height
                ),
                line,
                fill=(
                    NORMAL_COLOR
                    if index == 0
                    else "white"
                ),
                font=panel_font
            )

    return image, predictions


# ==================================================
# PERFORMANCE UTILITIES
# ==================================================

def average(values):

    if not len(values):

        return 0.0

    return round(
        float(np.mean(values)),
        2
    )


def save_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temp.replace(path)


# ==================================================
# SHARED VIDEO INFERENCE PIPELINE
# ==================================================

def process_video(
    input_path,
    output_path=None,
    detector=None,
    extractor=None,
    action_session=None,
    verbose=True
):

    input_path = Path(input_path)

    if not input_path.exists():

        raise FileNotFoundError(
            input_path
        )

    if detector is None:

        detector = ObjectDetector()

    if extractor is None:

        extractor = FeatureExtractor()

    if action_session is None:

        action_session = create_session(
            ACTION_MODEL,
            2
        )

    tracker = Tracker()

    latencies = []
    predictions = []

    stages = {
        "decoding": [],
        "detection": [],
        "tracking": [],
        "analysis": [],
        "drawing": [],
        "encoding": []
    }

    frame_count = 0
    classified_frames = 0
    previous_latency = 0.0

    output = None
    out_stream = None

    with av.open(str(input_path)) as source:

        if not source.streams.video:

            raise RuntimeError(
                "No video stream found."
            )

        stream = source.streams.video[0]

        rate = (
            stream.average_rate
            or Fraction(25, 1)
        )

        fps = float(rate)

        if not np.isfinite(fps) or fps <= 0:

            rate = Fraction(25, 1)
            fps = 25.0

        width = stream.width
        height = stream.height

        analyzer = TheftAnalyzer(
            fps,
            session=action_session,
            extractor=extractor,
            verbose=verbose
        )

        scale = max(
            0.75,
            height / 720.0
        )

        font = load_font(
            max(
                15,
                round(19 * scale)
            )
        )

        panel_font = load_font(
            max(
                12,
                round(15 * scale)
            )
        )

        if output_path is not None:

            if width % 2 or height % 2:

                raise ValueError(
                    "Output requires even video dimensions."
                )

            output_path = Path(output_path)

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            output = av.open(
                str(output_path),
                mode="w"
            )

            out_stream = output.add_stream(
                "libx264",
                rate=rate
            )

            out_stream.width = width
            out_stream.height = height
            out_stream.pix_fmt = "yuv420p"

            out_stream.options = {
                "crf": str(VIDEO_CRF),
                "preset": VIDEO_PRESET,
                "tune": "zerolatency"
            }

        decoder = iter(
            source.decode(stream)
        )

        start_time = time.perf_counter()

        try:

            while True:

                frame_start = time.perf_counter()

                # ------------------------------------------
                # Decode every frame without skipping.
                # ------------------------------------------

                try:

                    frame = next(decoder)

                except StopIteration:

                    break

                rgb = frame.to_ndarray(
                    format="rgb24"
                )

                stages["decoding"].append(
                    (
                        time.perf_counter()
                        - frame_start
                    ) * 1000
                )

                # ------------------------------------------
                # Person detection and pose estimation.
                # ------------------------------------------

                t = time.perf_counter()

                detections = detector.detect(rgb)

                stages["detection"].append(
                    (
                        time.perf_counter() - t
                    ) * 1000
                )

                # ------------------------------------------
                # Multi-person tracking.
                # ------------------------------------------

                t = time.perf_counter()

                tracks = tracker.update(
                    detections,
                    frame_count
                )

                stages["tracking"].append(
                    (
                        time.perf_counter() - t
                    ) * 1000
                )

                # ------------------------------------------
                # MobileNet features and LSTM inference.
                # ------------------------------------------

                t = time.perf_counter()

                active = analyzer.update(
                    tracks,
                    frame_count,
                    rgb
                )

                stages["analysis"].append(
                    (
                        time.perf_counter() - t
                    ) * 1000
                )

                if analyzer.scores:

                    classified_frames += 1

                # ------------------------------------------
                # Visualization and output video.
                # Disabled during dataset evaluation.
                # ------------------------------------------

                if output is not None:

                    t = time.perf_counter()

                    running_fps = (
                        (frame_count + 1)
                        / max(
                            time.perf_counter()
                            - start_time,
                            1e-6
                        )
                    )

                    image, frame_predictions = visualize(
                        rgb,
                        tracks,
                        analyzer,
                        frame_count,
                        active,
                        font,
                        panel_font,
                        previous_latency,
                        running_fps
                    )

                    predictions.append({
                        "frame": frame_count,
                        "time_seconds": round(
                            frame_count / fps,
                            3
                        ),
                        "detections": frame_predictions
                    })

                    stages["drawing"].append(
                        (
                            time.perf_counter() - t
                        ) * 1000
                    )

                    t = time.perf_counter()

                    out_frame = av.VideoFrame.from_ndarray(
                        np.asarray(
                            image,
                            dtype=np.uint8
                        ),
                        format="rgb24"
                    )

                    out_frame.pts = frame_count

                    out_frame.time_base = 1 / rate

                    for packet in out_stream.encode(
                        out_frame
                    ):

                        output.mux(packet)

                    stages["encoding"].append(
                        (
                            time.perf_counter() - t
                        ) * 1000
                    )

                # ------------------------------------------
                # Frame processing latency.
                # ------------------------------------------

                latency = (
                    time.perf_counter()
                    - frame_start
                ) * 1000

                latencies.append(latency)

                previous_latency = latency

                frame_count += 1

                if verbose and frame_count % 25 == 0:

                    elapsed = max(
                        time.perf_counter()
                        - start_time,
                        1e-6
                    )

                    print(
                        f"Frames: {frame_count} | "
                        f"Latency: {latency:.2f} ms | "
                        f"FPS: {frame_count / elapsed:.2f} | "
                        f"Alerts: {len(analyzer.alerts)}"
                    )

            if output is not None:

                for packet in out_stream.encode():

                    output.mux(packet)

        finally:

            if output is not None:

                output.close()

        elapsed = (
            time.perf_counter()
            - start_time
        )

    if not latencies:

        raise RuntimeError(
            "No frames processed."
        )

    values = np.asarray(
        latencies,
        dtype=np.float64
    )

    processing_fps = (
        frame_count
        / max(elapsed, 1e-6)
    )

    report = {
        "model": (
            "YOLO11n Pose + MobileNetV3-Small + LSTM"
        ),

        "device": "CPU",
        "runtime": "ONNX Runtime",

        "opencv_runtime": False,
        "frame_skipping": False,

        "video_output_enabled": (
            output_path is not None
        ),

        "resolution": [
            width,
            height
        ],

        "frames_processed": frame_count,

        "classified_frames": classified_frames,

        "classified_frame_percent": round(
            classified_frames
            / max(frame_count, 1)
            * 100,
            2
        ),

        "total_person_classifications": (
            analyzer.total_classifications
        ),

        "source_fps": round(
            fps,
            3
        ),

        "video_duration_seconds": round(
            frame_count / fps,
            3
        ),

        "processing_fps": round(
            processing_fps,
            2
        ),

        "average_latency_ms": average(values),

        "median_latency_ms": round(
            float(np.median(values)),
            2
        ),

        "p95_latency_ms": round(
            float(
                np.percentile(values, 95)
            ),
            2
        ),

        "p99_latency_ms": round(
            float(
                np.percentile(values, 99)
            ),
            2
        ),

        "maximum_latency_ms": round(
            float(values.max()),
            2
        ),

        "minimum_latency_ms": round(
            float(values.min()),
            2
        ),

        "sub_second_percent": round(
            float(
                np.mean(values < 1000)
            ) * 100,
            2
        ),

        "all_frames_sub_second": bool(
            values.max() < 1000
        ),

        "processing_time_seconds": round(
            elapsed,
            3
        ),

        "real_time_throughput": bool(
            processing_fps >= fps
        ),

        "possible_concealment_alerts": len(
            analyzer.alerts
        ),

        "peak_suspicious_score": (
            round(analyzer.peak_score, 4)
            if analyzer.peak_score is not None
            else None
        ),

        "settings": {
            "alert_threshold": ALERT_THRESHOLD,
            "normal_threshold": NORMAL_THRESHOLD,
            "confirm_frames": CONFIRM_FRAMES,
            "clear_frames": CLEAR_FRAMES,
            "sequence_length": SEQUENCE_LENGTH,
            "feature_size": FEATURE_SIZE
        },

        "live_camera_latency_verified": False,

        "latency_scope": (
            "Decoding, detection, tracking, "
            "classification, and optional rendering "
            "and encoding. Excludes model loading "
            "and final encoder flush."
        ),

        "timestamp_method": (
            "Frame index divided by average source FPS"
        )
    }

    for name, times in stages.items():

        report[
            f"average_{name}_ms"
        ] = average(times)

    return {
        "alerts": analyzer.alerts,
        "predictions": predictions,
        "performance": report,
        "latencies": latencies
    }


# ==================================================
# MAIN
# ==================================================

def main():

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("CCTV CONCEALMENT DETECTION")
    print("YOLO11n Pose + MobileNetV3 + LSTM")
    print("CPU | No OpenCV runtime | No frame skipping")
    print("=" * 65)

    # Automatically load validation-selected settings.
    calibrated = load_calibrated_settings()

    if not calibrated:

        print(
            "For calibrated inference, run:"
        )

        print(
            "python evaluate.py --calibrate"
        )

    for path in [
        POSE_MODEL,
        FEATURE_MODEL,
        ACTION_MODEL
    ]:

        if not path.exists():

            raise FileNotFoundError(
                f"Required model missing: {path}"
            )

    if not INPUT.exists():

        raise FileNotFoundError(
            f"Input video missing: {INPUT}"
        )

    print("\nInput video:", INPUT)
    print("Alert threshold:", ALERT_THRESHOLD)
    print("Normal threshold:", NORMAL_THRESHOLD)
    print("Confirmation frames:", CONFIRM_FRAMES)
    print("Sequence length:", SEQUENCE_LENGTH)

    result = process_video(
        INPUT,
        output_path=OUTPUT,
        verbose=True
    )

    save_json(
        RESULTS / "alerts.json",
        result["alerts"]
    )

    save_json(
        RESULTS / "predictions.json",
        result["predictions"]
    )

    save_json(
        RESULTS / "performance_report.json",
        result["performance"]
    )

    performance = result["performance"]

    print("\n" + "=" * 65)
    print("DETECTION COMPLETED")
    print("=" * 65)

    print(
        "Frames processed:",
        performance["frames_processed"]
    )

    print(
        "Classified frames:",
        performance["classified_frames"]
    )

    print(
        "Possible concealment alerts:",
        performance["possible_concealment_alerts"]
    )

    print(
        "Average latency:",
        performance["average_latency_ms"],
        "ms"
    )

    print(
        "P95 latency:",
        performance["p95_latency_ms"],
        "ms"
    )

    print(
        "Maximum latency:",
        performance["maximum_latency_ms"],
        "ms"
    )

    print(
        "Processing FPS:",
        performance["processing_fps"]
    )

    print(
        "Source FPS:",
        performance["source_fps"]
    )

    print(
        "Sub-second frames:",
        performance["sub_second_percent"],
        "%"
    )

    print(
        "Real-time throughput:",
        performance["real_time_throughput"]
    )

    print(
        "Peak suspicious score:",
        performance["peak_suspicious_score"]
    )

    print("\nOutput video:", OUTPUT)

    print(
        "Alerts:",
        RESULTS / "alerts.json"
    )

    print(
        "Predictions:",
        RESULTS / "predictions.json"
    )

    print(
        "Performance report:",
        RESULTS / "performance_report.json"
    )

    print(
        "\nAlerts indicate possible suspicious activity "
        "and require human review."
    )


if __name__ == "__main__":

    main()
