
from pathlib import Path
import shutil

import torch
import torch.nn as nn
import onnxruntime as ort

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

MODELS.mkdir(exist_ok=True)

POSE_PATH = MODELS / "yolo11n-pose.onnx"
FEATURE_PATH = MODELS / "mobilenet_features.onnx"


class VisualFeatures(nn.Module):

    def __init__(self):
        super().__init__()

        model = mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.DEFAULT
        )

        self.features = model.features
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)

        return torch.flatten(x, 1)


def main():

    if not POSE_PATH.exists():

        from ultralytics import YOLO

        model = YOLO("yolo11n-pose.pt")

        exported = model.export(
            format="onnx",
            imgsz=640,
            opset=12,
            simplify=False,
            dynamic=False,
            device="cpu",
            nms=False
        )

        if Path(exported).resolve() != POSE_PATH.resolve():

            shutil.move(
                str(exported),
                str(POSE_PATH)
            )

    if not FEATURE_PATH.exists():

        model = VisualFeatures().eval()

        dummy = torch.randn(1, 3, 160, 160)

        torch.onnx.export(
            model,
            dummy,
            str(FEATURE_PATH),
            input_names=["image"],
            output_names=["features"],
            opset_version=17,
            dynamo=False
        )

    for path in [POSE_PATH, FEATURE_PATH]:

        session = ort.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"]
        )

        print("Model:", path.name)
        print("Input:", session.get_inputs()[0].shape)
        print("Output:", session.get_outputs()[0].shape)
        print("Provider:", session.get_providers())
        print()

    print("Both feature models are ready.")


if __name__ == "__main__":
    main()
