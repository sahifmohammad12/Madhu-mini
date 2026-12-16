import base64
import logging
import os
import re
from datetime import datetime, timezone
from functools import cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import numpy as np
from flask import Flask, Request, jsonify, request, send_file, send_from_directory
from PIL import Image
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge
from werkzeug.utils import secure_filename

from backend.gradcam import GradCAM
from backend.imaging import FORMATS, MAX_IMAGE_BYTES, OVERLAY_OPACITY, heatmap_images, image_bytes, prepare_scan
from backend.model_artifacts import ARCHIVE_MEMBERS, verified_paths
from backend.reports import DISCLAIMER, LIMITATION, ReportCache, build_report

DIST_DIR = Path(__file__).resolve().parent / "dist"
CLASS_NAMES = ["Non-Demented", "Very Mild Demented", "Mild Demented", "Moderate Demented"]
ANALYSIS_SLOT = BoundedSemaphore(1)
REPORTS = ReportCache()
TOKEN_FORMAT = re.compile(r"[A-Za-z0-9_-]{43}")


class InMemoryRequest(Request):
    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return BytesIO()


app = Flask(__name__, static_folder=DIST_DIR / "assets", static_url_path="/assets")
app.request_class = InMemoryRequest
app.config.update(MAX_CONTENT_LENGTH=MAX_IMAGE_BYTES + 64 * 1024, MAX_FORM_PARTS=8)
app.json.sort_keys = False


class ModelsUnavailable(RuntimeError):
    """The runtime or one of the trained weights is unavailable."""


def load_keras_model(path, keras):
    # Keras may buffer an entire HDF5 weight file when reading from ZIP,
    # based on host RAM rather than the container memory limit.
    with TemporaryDirectory(prefix="mindcare-weights-") as directory:
        with ZipFile(path) as archive:
            for member in ARCHIVE_MEMBERS:
                archive.extract(member, directory)
        return keras.models.load_model(directory, compile=False)


@cache
def load_models():
    try:
        paths = verified_paths()
        import tensorflow as tf

        # A deterministic, non-uniform probe exercises the actual saved input scale.
        ramp = np.linspace(0, 255, 224 * 224 * 3, dtype=np.float32).reshape(1, 224, 224, 3)
        return {
            name: GradCAM(load_keras_model(path, tf.keras), tf, ramp)
            for name, path in paths.items()
        }
    except (OSError, ImportError, BadZipFile, ValueError, RuntimeError) as error:
        raise ModelsUnavailable from error


def release_cached_models():
    # Keep full-resolution decoding and model memory from overlapping on
    # the free tier. The analysis slot protects this cache and Keras state.
    if load_models.cache_info().currsize:
        import tensorflow as tf

        load_models.cache_clear()
        tf.keras.backend.clear_session()


def data_url(data, mime):
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def predict_mri(scan, target, enabled):
    results = {}
    overlays = {}
    for name, model in load_models().items():
        try:
            explanation = model.explain(scan.model_input, target, enabled)
        except (ValueError, TypeError, RuntimeError, model.tf.errors.OpError):
            if not enabled:
                raise
            app.logger.warning("Grad-CAM failed for %s", name, exc_info=True)
            explanation = model.explain(scan.model_input, target, enabled=False)
            unavailable_reason = "A Grad-CAM visualization could not be generated."
        else:
            unavailable_reason = explanation.reason

        scores = explanation.scores
        if scores.shape != (len(CLASS_NAMES),) or not np.isfinite(scores).all():
            raise ValueError(f"Unexpected model output from {name}")
        kind = model.kind
        if np.any(scores < 0) or np.any(scores > 1) or (kind == "softmax" and not np.isclose(scores.sum(), 1)):
            kind = "raw"
        gradcam = {
            "available": explanation.heatmap is not None,
            "method": "Grad-CAM",
            "target_class": CLASS_NAMES[explanation.target],
        }
        if explanation.heatmap is None:
            gradcam["reason"] = unavailable_reason
        else:
            heatmap, overlay = heatmap_images(explanation.heatmap, scan.display)
            overlays[name] = overlay
            gradcam.update(
                layer=model.layer_name,
                heatmap=data_url(heatmap, "image/png"),
                overlay=data_url(overlay, "image/jpeg"),
                opacity=OVERLAY_OPACITY,
            )
        results[name] = {
            "prediction": CLASS_NAMES[int(np.argmax(scores))],
            "scores": [round(float(score) * 100, 2) for score in scores],
            "raw_scores": [float(score) for score in scores],
            "score_type": kind,
            "gradcam": gradcam,
        }
    return results, overlays


@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' blob: data:; "
        "style-src 'self'; style-src-attr 'unsafe-inline'; "
        "object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
    )
    if request.path.startswith("/api/") or request.path == "/upload-mri":
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def home():
    if (DIST_DIR / "index.html").is_file():
        return send_from_directory(DIST_DIR, "index.html")
    return health()


@app.get("/api/health")
def health():
    REPORTS.purge()
    try:
        verified_paths()
    except (OSError, ValueError, BadZipFile):
        return jsonify(message="Trained model artifacts are unavailable.", status="unavailable"), 503
    return jsonify(
        message="MindCare AI MRI Backend is running!",
        status="ok",
        models="loaded" if load_models.cache_info().currsize else "available",
    )


@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(_error):
    return jsonify(error="Image must be no larger than 10 MB."), 413


@app.errorhandler(BadRequest)
def bad_request(_error):
    return jsonify(error="The request could not be read."), 400


@app.post("/api/upload-mri")
@app.post("/upload-mri")
def upload_mri():
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        return jsonify(error="Submit the image from MindCare AI."), 403
    if not ANALYSIS_SLOT.acquire(blocking=False):
        return jsonify(error="The analysis service is busy. Try again shortly."), 429, {"Retry-After": "5"}
    try:
        return analyze_upload()
    finally:
        ANALYSIS_SLOT.release()


def analyze_upload():
    upload = request.files.get("mri")
    if not upload or not upload.filename:
        return jsonify(error="Please select an MRI image."), 400
    expected_format = FORMATS.get(Path(upload.filename).suffix.lower())
    if expected_format is None:
        return jsonify(error="Only JPG and PNG images are accepted."), 400
    target_value = request.form.get("target_class", "")
    if target_value and target_value not in {"0", "1", "2", "3"}:
        return jsonify(error="Select a valid Grad-CAM target class."), 400
    target = int(target_value) if target_value else None

    try:
        scan = prepare_scan(upload, expected_format, before_large_decode=release_cached_models)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return jsonify(error="Choose a readable, single-frame JPG or PNG image under 25 megapixels."), 400

    try:
        predictions, overlays = predict_mri(scan, target, request.form.get("explain") != "false")
        original = image_bytes(scan.display, "JPEG")
    except ModelsUnavailable:
        app.logger.exception("Trained model runtime unavailable")
        return jsonify(error="The trained models are temporarily unavailable."), 503
    except Exception:
        app.logger.exception("MRI analysis failed")
        return jsonify(error="MRI analysis failed on the server. Try again later."), 500
    finally:
        scan.display.close()

    report_id = uuid4().hex
    report = None
    try:
        pdf = build_report(report_id, datetime.now(timezone.utc), scan, original, CLASS_NAMES, predictions, overlays)
        token = REPORTS.put(report_id, pdf)
        if token is not None:
            report = {"id": report_id, "url": f"/api/report/{token}", "expires_in": REPORTS.ttl}
    except Exception:
        app.logger.exception("MRI report generation failed")

    return jsonify(
        status="success",
        message="MRI analysis complete.",
        filename=secure_filename(upload.filename),
        classes=CLASS_NAMES,
        predictions=predictions,
        image={"src": data_url(original, "image/jpeg"), "width": scan.dimensions[0], "height": scan.dimensions[1]},
        report=report,
        disclaimer=DISCLAIMER,
        explainability_disclaimer=LIMITATION,
    )


@app.get("/api/report/<token>")
def download_report(token):
    report = REPORTS.get(token) if TOKEN_FORMAT.fullmatch(token) else None
    if report is None:
        return jsonify(error="This report is unavailable or has expired. Analyze the image again."), 404
    report_id, pdf = report
    return send_file(
        BytesIO(pdf), mimetype="application/pdf", as_attachment=True,
        download_name=f"mindcare-ai-{report_id}.pdf", conditional=False,
    )


if __name__ == "__main__":
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app.run(host="0.0.0.0" if "PORT" in os.environ else "127.0.0.1", port=int(os.getenv("PORT", "5000")))
