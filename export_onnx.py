"""Export the trained checkpoints for CPU inference on the web server."""
import json
from pathlib import Path

import torch

from evaluate import load_model

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
OUTPUT = ROOT / "onnx_models"
MODEL_KEYS = ("cnn_no_aug", "cnn_aug", "resnet_no_aug", "resnet_aug")


def main():
    OUTPUT.mkdir(exist_ok=True)
    metadata = {}
    example = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    for key in MODEL_KEYS:
        model, classes = load_model(key, torch.device("cpu"), MODELS)
        torch.onnx.export(
            model,
            example,
            OUTPUT / f"{key}.onnx",
            input_names=["image"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
        metadata[key] = classes
        print(f"Exported {key}", flush=True)
    (OUTPUT / "classes.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
