from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image, ImageOps
from pypdf import PdfReader
from werkzeug.datastructures import FileStorage

import server
from backend.gradcam import Explanation
from backend.imaging import MAX_IMAGE_BYTES, heatmap_images, prepare_scan
from backend.model_artifacts import verify_model
from backend.reports import DISCLAIMER, ReportCache


def scan_bytes(format="PNG", size=(40, 24), orientation=None):
    with Image.new("RGB", size, (40, 60, 70)) as image, BytesIO() as stream:
        if orientation:
            image.getexif()[274] = orientation
        image.save(stream, format, exif=image.getexif())
        return stream.getvalue()


def post(client, data=None, filename="scan.png", mime="image/png", route="/api/upload-mri", **options):
    if data is None:
        data = scan_bytes()
    return client.post(route, data={"mri": (BytesIO(data), filename, mime), **options},
                       content_type="multipart/form-data")


@pytest.fixture
def models(monkeypatch):
    class FakeModel:
        kind = "softmax"
        layer_name = "fixture_conv"

        def explain(self, image, target, enabled):
            assert image.shape == (1, 224, 224, 3) and image.dtype == np.float32
            selected = 1 if target is None else target
            field = np.array([[0.0, 0.5], [0.25, 1.0]], dtype=np.float32) if enabled else None
            return Explanation(np.array([0.1, 0.6, 0.2, 0.1]), selected, field, "Grad-CAM was disabled.")

    monkeypatch.setattr(server, "load_models", lambda: {
        name: FakeModel() for name in ("Custom CNN", "MobileNetV2", "EfficientNetB0")
    })
    monkeypatch.setattr(server, "REPORTS", ReportCache())
    return server.app.test_client()


def test_jpeg_orientation_png_mime_and_backwards_compatibility(models):
    response = post(models, scan_bytes("JPEG", (40, 24), 6), "../patient image.jpg", "image/jpeg",
                    route="/upload-mri", target_class="2")
    assert response.status_code == 200
    data = response.get_json()
    assert data["filename"] == "patient_image.jpg"
    assert data["classes"] == server.CLASS_NAMES
    assert data["disclaimer"] == DISCLAIMER
    assert (data["image"]["width"], data["image"]["height"]) == (24, 40)
    for model in data["predictions"].values():
        assert model["prediction"] == "Very Mild Demented"
        assert model["scores"] == [10, 60, 20, 10]
        assert model["score_type"] == "softmax"
        assert model["gradcam"]["target_class"] == "Mild Demented"
        for key in ("heatmap", "overlay"):
            with Image.open(BytesIO(b64decode(model["gradcam"][key].split(",", 1)[1]))) as view:
                assert view.size == (24, 40)
                assert not view.getexif()
    assert response.headers["Cache-Control"] == "no-store"
    assert post(models, mime="application/octet-stream", explain="false").get_json()["predictions"]["Custom CNN"][
        "gradcam"
    ]["available"] is False


@pytest.mark.parametrize("case", ["missing", "extension", "mime", "decoded_format", "corrupt", "target", "pixels",
                                 "animation", "payload_limit", "file_limit", "cross_site"])
def test_invalid_uploads(models, monkeypatch, case):
    if case == "missing":
        response = models.post("/api/upload-mri")
    elif case == "extension":
        response = post(models, filename="bad.gif")
    elif case == "mime":
        response = post(models, mime="image/jpeg")
    elif case == "decoded_format":
        response = post(models, data=scan_bytes("JPEG"))
    elif case == "corrupt":
        response = post(models, data=b"\x89PNG\r\n\x1a\n" + b"bad")
    elif case == "target":
        response = post(models, target_class="4")
    elif case == "pixels":
        monkeypatch.setattr("backend.imaging.MAX_IMAGE_PIXELS", 20)
        response = post(models)
    elif case == "animation":
        with Image.new("RGB", (10, 10)) as first, Image.new("RGB", (10, 10), "white") as second, BytesIO() as output:
            first.save(output, "PNG", save_all=True, append_images=[second])
            response = post(models, output.getvalue())
    elif case == "payload_limit":
        response = post(models, data=scan_bytes() + bytes(MAX_IMAGE_BYTES + 65536))
    elif case == "file_limit":
        response = post(models, data=scan_bytes() + bytes(MAX_IMAGE_BYTES))
    else:
        response = models.post("/api/upload-mri", headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == {"payload_limit": 413, "file_limit": 413, "cross_site": 403}.get(case, 400)
    assert "error" in response.get_json()


def test_same_analysis_pdf_has_all_scores_images_and_disclaimer(models):
    analysis = post(models).get_json()
    report = models.get(analysis["report"]["url"])
    assert report.status_code == 200
    assert report.mimetype == "application/pdf"
    assert report.headers["Cache-Control"] == "no-store"
    assert "attachment" in report.headers["Content-Disposition"]
    assert analysis["report"]["id"] in report.headers["Content-Disposition"]
    reader = PdfReader(BytesIO(report.data))
    assert len(reader.pages) == 4
    text = " ".join(page.extract_text() for page in reader.pages)
    for expected in (*analysis["predictions"], DISCLAIMER, "60.00%", "Grad-CAM", "Page 4",
                     analysis["report"]["id"], "Very Mild Demented"):
        assert expected in text
    assert analysis["filename"] not in text
    assert all(len(page.images) == 1 for page in reader.pages)
    with Image.open(BytesIO(b64decode(analysis["image"]["src"].split(",", 1)[1]))) as image:
        assert reader.pages[0].images[0].image.size == image.size
    assert models.get("/api/report/unknown").status_code == 404


def test_pdf_with_missing_heatmaps_contains_only_original(models):
    analysis = post(models, explain="false").get_json()
    pdf = PdfReader(BytesIO(models.get(analysis["report"]["url"]).data))
    assert sum(len(page.images) for page in pdf.pages) == 1
    assert "Visualization unavailable" in pdf.pages[1].extract_text()


def test_expiring_report_and_bounded_store():
    now = [0]
    cache = ReportCache(ttl=5, capacity=2, byte_limit=10, clock=lambda: now[0])
    first = cache.put("one", b"aaaaaa")
    second = cache.put("two", b"bbbbbb")
    assert cache.get(first) is None
    assert cache.get(second) == ("two", b"bbbbbb")
    assert cache.put("large", b"x" * 11) is None
    now[0] = 5
    assert cache.get(second) is None
    assert cache.bytes == 0


def test_concurrent_request_is_rejected_without_losing_analysis_slot(models, monkeypatch):
    simulate = server.predict_mri
    entered, release = Event(), Event()

    def blocked(*args):
        entered.set()
        assert release.wait(10)
        return simulate(*args)

    monkeypatch.setattr(server, "predict_mri", blocked)
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(post, server.app.test_client())
        assert entered.wait(5)
        try:
            busy = post(models)
            assert busy.status_code == 429
            assert busy.headers["Retry-After"] == "5"
        finally:
            release.set()
        assert first.result(timeout=10).status_code == 200
    assert post(models).status_code == 200


def test_error_missing_weights_health_and_recovery(models, monkeypatch):
    client = models
    with monkeypatch.context() as mocked:
        def fail():
            raise OSError("internal/private/path")
        mocked.setattr(server, "verified_paths", fail)
        mocked.setattr(server, "load_models", lambda: (_ for _ in ()).throw(server.ModelsUnavailable()))
        assert client.get("/api/health").status_code == 503
        response = post(client)
        assert response.status_code == 503 and "private/path" not in response.get_data(as_text=True)
    with monkeypatch.context() as mocked:
        mocked.setattr(server, "load_models", lambda: {"name": SimpleNamespace(explain=lambda *_: None)})
        failed = post(client)
        assert failed.status_code == 500 and "Traceback" not in failed.get_data(as_text=True)
    assert post(client).status_code == 200


def test_health_headers_and_lfs_pointer_detection(tmp_path):
    response = server.app.test_client().get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["message"] == "MindCare AI MRI Backend is running!"
    assert response.headers["X-Frame-Options"] == "DENY"
    pointer = tmp_path / "model.keras"
    pointer.write_text("version https://git-lfs.github.com/spec/v1")
    with pytest.raises(ValueError):
        verify_model(pointer, 12345, "")
    pointer.unlink()
    with pytest.raises(FileNotFoundError):
        verify_model(pointer, 12345, "")
    with ZipFile(pointer, "w") as archive:
        archive.writestr("config.json", "{}")
    with pytest.raises(ValueError):
        verify_model(pointer, pointer.stat().st_size, "")


def test_heatmap_transport_dimensions_and_opacity():
    with Image.new("RGB", (8, 12), "white") as original:
        heatmap, overlay = heatmap_images(np.ones((2, 3), dtype=np.float32), original)
    with Image.open(BytesIO(heatmap)) as field, Image.open(BytesIO(overlay)) as composite:
        assert field.size == composite.size == (8, 12)
        assert field.getpixel((0, 0)) == (255, 236, 140, 255)
        np.testing.assert_allclose(composite.getpixel((0, 0)), [255, 245, 192], atol=3)

@pytest.mark.parametrize("format,mode,orientation", [("PNG", "RGB", 1), ("PNG", "RGBA", 1), ("JPEG", "RGB", 6)])
def test_memory_efficient_decode_preserves_input_pixels(format, mode, orientation):
    y, x = np.indices((20, 40))
    channels = (x * 5, y * 9, (x + y) * 4)
    if mode == "RGBA":
        channels = (*channels, x * 3)
    with Image.fromarray(np.stack(channels, axis=-1).astype(np.uint8)) as image, BytesIO() as output:
        image.getexif()[274] = orientation
        image.save(output, format, exif=image.getexif())
        data = output.getvalue()
    with Image.open(BytesIO(data)) as image:
        expected = np.asarray(ImageOps.exif_transpose(image).convert("RGB").resize((224, 224)), dtype=np.float32)
    upload = FileStorage(BytesIO(data), filename="scan.jpg" if format == "JPEG" else "scan.png",
                         content_type="image/jpeg" if format == "JPEG" else "image/png")
    scan = prepare_scan(upload, format)
    try:
        np.testing.assert_array_equal(scan.model_input[0], expected)
    finally:
        scan.display.close()

def test_large_scan_releases_model_memory_only_after_content_validation(models, monkeypatch):
    monkeypatch.setattr("backend.imaging.LARGE_IMAGE_PIXELS", 1000)
    released = []
    monkeypatch.setattr(server, "release_cached_models", lambda: released.append(True))
    assert post(models, scan_bytes(size=(40, 24))).status_code == 200
    assert not released
    assert post(models, scan_bytes(size=(50, 30))[:40]).status_code == 400
    assert not released
    assert post(models, scan_bytes(size=(50, 30))).status_code == 200
    assert released == [True]
