"""Lightweight inference for the web app, using the original trained weights."""

import json
import os
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
ONNX_DIR = ROOT / "onnx_models"
CLASS_NAMES = {
    "cardboard": "Картон",
    "glass": "Стекло",
    "metal": "Металл",
    "paper": "Бумага",
    "plastic": "Пластик",
    "trash": "Прочие отходы",
}
backend = os.environ.get("WASTE_INFERENCE", "auto")
USE_ONNX = backend == "onnx" or (
    backend == "auto" and find_spec("onnxruntime") is not None
    and (ONNX_DIR / "classes.json").is_file()
)


def _preprocess(image):
    import numpy as np

    resized = image.resize((224, 224), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.ascontiguousarray(((pixels - mean) / std).transpose(2, 0, 1)[None])


@lru_cache(maxsize=1)
def _onnx_model(key):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    session = ort.InferenceSession(
        str(ONNX_DIR / f"{key}.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    classes = json.loads((ONNX_DIR / "classes.json").read_text(encoding="utf-8"))[key]
    return session, classes


@lru_cache(maxsize=4)
def _torch_model(key):
    import torch

    from evaluate import load_model

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = torch.device("cpu")
    model, classes = load_model(key, device, models_dir=ROOT / "models")
    return model, device, classes


def predict(key, image):
    """Return the same class name, confidence and probability mapping in both modes."""
    if USE_ONNX:
        import numpy as np

        session, classes = _onnx_model(key)
        logits = session.run(["logits"], {"image": _preprocess(image)})[0][0]
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        index = int(probabilities.argmax())
        return classes[index], float(probabilities[index]), dict(zip(classes, probabilities.tolist()))

    from predict import predict_image

    model, device, classes = _torch_model(key)
    predicted, confidence, probabilities = predict_image(model, image, device, classes)
    return predicted, confidence, dict(zip(classes, probabilities.tolist()))
