from functools import cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename


BACKEND_DIR = Path(__file__).resolve().parent / "backend"
DIST_DIR = BACKEND_DIR.parent / "dist"
MODEL_FILES = {
    "Custom CNN": "custom_cnn.keras",
    "MobileNetV2": "mobilenetv2.keras",
    "EfficientNetB0": "efficientnetb0.keras",
}
CLASS_NAMES = [
    "Non-Demented",
    "Very Mild Demented",
    "Mild Demented",
    "Moderate Demented",
]
ALLOWED_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MODEL_LOAD_LOCK = Lock()

app = Flask(__name__, static_folder=DIST_DIR / "assets", static_url_path="/assets")
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES + 64 * 1024
app.json.sort_keys = False


class TensorFlowUnavailable(RuntimeError):
    """The Python environment cannot load TensorFlow."""


@cache
def load_models():
    try:
        import tensorflow as tf
    except (ImportError, OSError) as error:
        raise TensorFlowUnavailable from error

    return {
        name: tf.keras.models.load_model(BACKEND_DIR / "models" / filename, compile=False)
        for name, filename in MODEL_FILES.items()
    }


def prepare_mri(upload, expected_format):
    image_bytes = upload.stream.read(MAX_IMAGE_BYTES + 1)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise RequestEntityTooLarge()

    with Image.open(BytesIO(image_bytes), formats=[expected_format]) as image:
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image dimensions exceed the pixel limit")
        image.verify()

    with Image.open(BytesIO(image_bytes), formats=[expected_format]) as image:
        with image.convert("RGB") as rgb_image, rgb_image.resize((224, 224)) as resized:
            return np.asarray(resized, dtype=np.float32)[np.newaxis, ...]


def predict_mri(image_array):
    with MODEL_LOAD_LOCK:
        models = load_models()

    results = {}
    for name, model in models.items():
        scores = np.asarray(model(image_array, training=False))[0]
        if scores.shape != (len(CLASS_NAMES),) or not np.isfinite(scores).all():
            raise ValueError(f"Unexpected model output from {name}")

        results[name] = {
            "prediction": CLASS_NAMES[int(np.argmax(scores))],
            "scores": [round(float(score) * 100, 2) for score in scores],
        }
    return results


@app.get("/")
def home():
    if (DIST_DIR / "index.html").is_file():
        return send_from_directory(DIST_DIR, "index.html")
    return health()


@app.get("/api/health")
def health():
    return jsonify(message="MindCare AI MRI Backend is running!")


@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(_error):
    return jsonify(error="Image must be no larger than 10 MB."), 413


@app.post("/api/upload-mri")
@app.post("/upload-mri")
def upload_mri():
    upload = request.files.get("mri")
    if not upload or not upload.filename:
        return jsonify(error="Please select an MRI image."), 400

    expected_format = ALLOWED_FORMATS.get(Path(upload.filename).suffix.lower())
    if expected_format is None:
        return jsonify(error="Only JPG and PNG images are accepted."), 400

    try:
        image_array = prepare_mri(upload, expected_format)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return jsonify(error="Choose a readable JPG or PNG image under 25 megapixels."), 400

    try:
        predictions = predict_mri(image_array)
    except TensorFlowUnavailable:
        app.logger.exception("TensorFlow runtime unavailable")
        return jsonify(error="TensorFlow could not load. Set up the Python environment in README.md and restart the server."), 503
    except Exception:
        app.logger.exception("MRI analysis failed")
        return jsonify(error="MRI analysis failed on the server. Try again later."), 500

    return jsonify(
        status="success",
        message="MRI analysis complete.",
        filename=secure_filename(upload.filename),
        classes=CLASS_NAMES,
        predictions=predictions,
        disclaimer="Research prototype only. This is not a medical diagnosis.",
    )


if __name__ == "__main__":
    app.run(port=5000)
