"""Fetch missing Git LFS objects from the public, pinned model release."""

import os
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import BadZipFile

from backend.model_artifacts import MODEL_DIR, MODEL_FILES, verify_model

RELEASE_URL = (
    "https://media.githubusercontent.com/media/sahifmohammad12/Madhu-mini/"
    "69ffe749c363f55318f716df569627826937a1ac/backend/models/"
)


def fetch_model(destination, size, digest):
    try:
        verify_model(destination, size, digest, full=True)
        return
    except (OSError, ValueError, BadZipFile):
        pass

    temporary = None
    try:
        with urlopen(RELEASE_URL + destination.name, timeout=60) as response:
            with NamedTemporaryFile(dir=destination.parent, delete=False) as download:
                temporary = destination.parent / download.name
                remaining = size
                while chunk := response.read(min(1024 * 1024, remaining + 1)):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("Model download exceeded its expected size")
                    download.write(chunk)
        verify_model(temporary, size, digest, full=True)
        temporary.chmod(0o644)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    for name, (filename, size, digest) in MODEL_FILES.items():
        fetch_model(MODEL_DIR / filename, size, digest)
        print(f"Verified {name}", flush=True)
