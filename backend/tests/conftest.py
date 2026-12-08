
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest


_TEST_ROOT = Path(tempfile.gettempdir()) / f"deepguard-pytest-{uuid.uuid4().hex}"
_TEST_ROOT.mkdir(parents=True, exist_ok=False)

_PROJECT_ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
_TEST_ARTIFACT_DIR = _TEST_ROOT / "artifacts"
_TEST_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

_YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
_YUNET_SOURCE = _PROJECT_ARTIFACT_DIR / _YUNET_FILENAME
_YUNET_TEST_COPY = _TEST_ARTIFACT_DIR / _YUNET_FILENAME

if not _YUNET_SOURCE.is_file():
    raise RuntimeError(f"Required YuNet test artifact is missing: {_YUNET_SOURCE}")

shutil.copy2(_YUNET_SOURCE, _YUNET_TEST_COPY)

@pytest.fixture(scope="session")
def yunet_model_path() -> Path:
    """Return the isolated YuNet test artifact."""
    return _YUNET_TEST_COPY

os.environ["DEEPGUARD_DATABASE_URL"] = (
    f"sqlite:///{(_TEST_ROOT / 'deepguard-test.db').as_posix()}"
)
os.environ["DEEPGUARD_STORAGE_DIR"] = str(_TEST_ROOT / "storage")
os.environ["DEEPGUARD_ARTIFACT_DIR"] = str(_TEST_ARTIFACT_DIR)
os.environ["DEEPGUARD_MODEL_PATH"] = str(
    _TEST_ARTIFACT_DIR / "deepguard-missing-test-model.pt"
)
os.environ["DEEPGUARD_YUNET_MODEL_PATH"] = str(_YUNET_TEST_COPY)
os.environ["DEEPGUARD_SECRET_KEY"] = (
    "deepguard-isolated-test-secret-at-least-32-characters"
)
