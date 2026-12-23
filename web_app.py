"""Local web interface and WSGI entry point for waste classification."""

import argparse
import io
import json
import logging
import os
from pathlib import Path
from threading import RLock
from wsgiref.simple_server import make_server

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "output" / ".mpl-cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
except ImportError:
    register_heif_opener = None
else:
    register_heif_opener()

from web_inference import CLASS_NAMES, predict

ROOT = Path(__file__).resolve().parent
LIMIT = 10 * 1024 * 1024
PIXEL_LIMIT = 25_000_000
IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "HEIF"} if register_heif_opener else {"JPEG", "PNG", "WEBP"})
MODELS = {
    "cnn_no_aug": ("CNN", False),
    "resnet_no_aug": ("ResNet-18", False),
    "cnn_aug": ("CNN", True),
    "resnet_aug": ("ResNet-18", True),
}
SAMPLES = {
    "bottle": "Пластиковая бутылка",
    "cardboard": "Картонная коробка",
    "glass": "Стеклянная бутылка",
    "metal": "Металлическая банка",
    "paper": "Скомканная бумага",
}
STATIC = {
    "/": (ROOT / "web/index.html", "text/html; charset=utf-8"),
    "/app.css": (ROOT / "web/app.css", "text/css; charset=utf-8"),
    "/app.js": (ROOT / "web/app.js", "text/javascript; charset=utf-8"),
    **{f"/samples/{key}.jpg": (ROOT / f"test_images/{key}.jpg", "image/jpeg") for key in SAMPLES},
    **{
        f"/plots/{key}_learning.png": (ROOT / f"output/{key}_learning.png", "image/png")
        for key in MODELS
    },
}
PREDICTION_LOCK = RLock()


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def read_image(data):
    try:
        with Image.open(io.BytesIO(data), formats=list(IMAGE_FORMATS)) as source:
            if source.width * source.height > PIXEL_LIMIT:
                raise RequestError("413 Payload Too Large", "Размер изображения превышает 25 Мп.")
            ImageOps.exif_transpose(source, in_place=True)
            rgb = source if source.mode == "RGB" else source.convert("RGB")
            try:
                return rgb.resize((224, 224), Image.Resampling.BILINEAR)
            finally:
                if rgb is not source:
                    rgb.close()
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise RequestError("400 Bad Request", "Не удалось открыть фото. Поддерживаются JPEG, PNG, WebP и HEIC/HEIF.") from error


def compare(image, mode):
    predictions = []
    with PREDICTION_LOCK:
        for key, (name, augmented) in MODELS.items():
            if mode != "all" and mode != ("aug" if augmented else "no_aug"):
                continue

            predicted, confidence, probabilities = predict(key, image)
            predictions.append({
                "key": key,
                "name": name,
                "augmented": augmented,
                "prediction": predicted,
                "confidence": confidence,
                "probabilities": probabilities,
            })
    return predictions


def get_metadata():
    results_path = ROOT / "output/results.json"
    metrics = json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else {}
    return {
        "classes": CLASS_NAMES,
        "samples": [
            {"name": name, "url": f"/samples/{key}.jpg"}
            for key, name in SAMPLES.items() if (ROOT / f"test_images/{key}.jpg").is_file()
        ],
        "models": [
            {
                "key": key,
                "name": name,
                "augmented": augmented,
                "metrics": metrics.get(key),
                "learning": f"/plots/{key}_learning.png" if (ROOT / f"output/{key}_learning.png").is_file() else None,
            }
            for key, (name, augmented) in MODELS.items()
        ],
    }


def respond(start_response, status, body, content_type, head=False, extra_headers=()):
    start_response(status, [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
        ("X-Content-Type-Options", "nosniff"),
        *extra_headers,
    ])
    return [b"" if head else body]


def json_response(start_response, status, payload, head=False, extra_headers=()):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return respond(start_response, status, body, "application/json; charset=utf-8", head, extra_headers)


def application(environ, start_response):
    path = environ["PATH_INFO"]
    method = environ["REQUEST_METHOD"]
    head = method == "HEAD"
    try:
        if path == "/api/predict":
            if method != "POST":
                return json_response(start_response, "405 Method Not Allowed",
                                     {"error": "Для анализа нужен запрос POST."}, head, [("Allow", "POST")])
            mode = environ.get("HTTP_X_MODEL_MODE", "no_aug")
            if mode not in {"all", "aug", "no_aug"}:
                raise RequestError("400 Bad Request", "Неизвестный режим сравнения.")

            try:
                length = int(environ.get("CONTENT_LENGTH") or "0")
            except ValueError:
                length = 0
            if length <= 0:
                raise RequestError("400 Bad Request", "Добавьте фотографию.")
            if length > LIMIT:
                raise RequestError("413 Payload Too Large", "Файл превышает 10 МБ.")
            data = environ["wsgi.input"].read(length)
            if len(data) != length:
                raise RequestError("400 Bad Request", "Не удалось получить фотографию целиком.")
            with PREDICTION_LOCK:
                image = read_image(data)
                predictions = compare(image, mode)
            return json_response(start_response, "200 OK", {"predictions": predictions})

        if path != "/api/meta" and (path not in STATIC or not STATIC[path][0].is_file()):
            raise RequestError("404 Not Found", "Страница не найдена.")
        if method not in {"GET", "HEAD"}:
            return json_response(start_response, "405 Method Not Allowed",
                                 {"error": "Допустимы запросы GET и HEAD."}, extra_headers=[("Allow", "GET, HEAD")])
        if path == "/api/meta":
            return json_response(start_response, "200 OK", get_metadata(), head)

        file, content_type = STATIC[path]
        return respond(start_response, "200 OK", file.read_bytes(), content_type, head)
    except RequestError as error:
        return json_response(start_response, error.status, {"error": str(error)}, head)
    except Exception:
        logging.exception("Request failed")
        return json_response(start_response, "500 Internal Server Error", {
            "error": "Сервер не смог обработать запрос. Проверьте файлы проекта и журнал сервера.",
        }, head)


def main():
    parser = argparse.ArgumentParser(description="Сравнение моделей классификации отходов")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with make_server(args.host, args.port, application) as server:
        print(f"Сайт запущен: http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
