"""Verify the trained model archives before use or deployment."""

from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_FILES = {
    "Custom CNN": ("custom_cnn.keras", 134083695, "981c2cdfd4afc4ec7d58f0908edec54088d07fdce114911dd3e22362be6c6eaa"),
    "MobileNetV2": ("mobilenetv2.keras", 11604753, "0a78bf73b08fa9c0c11b9f44768916de0906261178ec69d8bfe4cf83fe7530f0"),
    "EfficientNetB0": ("efficientnetb0.keras", 19027414, "5075250a4cb074adf482d91ca0cb8fa0c558d4b25f7efb6a662d7e84437ee70b"),
}
ARCHIVE_MEMBERS = {"config.json", "metadata.json", "model.weights.h5"}


def verify_model(path, size, digest, *, full=False):
    if path.stat().st_size != size:
        raise ValueError("Unexpected model archive size")
    with ZipFile(path) as archive:
        if not ARCHIVE_MEMBERS.issubset(archive.namelist()):
            raise ValueError("Incomplete Keras model archive")
    if full:
        with path.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError("Model checksum mismatch")


def verified_paths(directory=MODEL_DIR, *, full=False):
    paths = {}
    for name, (filename, size, digest) in MODEL_FILES.items():
        path = directory / filename
        verify_model(path, size, digest, full=full)
        paths[name] = path
    return paths


if __name__ == "__main__":
    for model in verified_paths(full=True):
        print(f"Verified {model}")
