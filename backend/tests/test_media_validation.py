import io
import os
import stat

import cv2
import numpy as np
import pytest
from starlette.datastructures import UploadFile

from app.config import settings
from app.services.analysis_service import _save_upload
from app.services.media_validation import MediaValidationError, validate_video


def create_video(path, frame_count=12, fps=6):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (48, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 encoder is unavailable")
    for frame_index in range(frame_count):
        frame = np.full((48, 48, 3), frame_index * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_validate_video_checks_signature_decode_hash_and_metadata(tmp_path):
    video_path = create_video(tmp_path / "fixture.mp4")

    metadata = validate_video(video_path)

    assert metadata.container == "mp4"
    assert metadata.width == 48
    assert metadata.height == 48
    assert metadata.frame_count == 12
    assert metadata.duration_seconds == pytest.approx(2.0)
    assert len(metadata.sha256) == 64


@pytest.mark.parametrize(
    ("name", "contents", "code"),
    [
        ("empty.mp4", b"", "empty_file"),
        ("renamed.avi", b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isom", "extension_signature_mismatch"),
        ("corrupt.mp4", b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isom", "decode_failed"),
        ("unknown.mp4", b"not a video", "unsupported_signature"),
    ],
)
def test_invalid_videos_fail_validation(tmp_path, name, contents, code):
    path = tmp_path / name
    path.write_bytes(contents)

    with pytest.raises(MediaValidationError) as error:
        validate_video(path)

    assert error.value.code == code


def test_validate_video_enforces_file_size_limit(tmp_path):
    video_path = create_video(tmp_path / "fixture.mp4")

    with pytest.raises(MediaValidationError, match="size limit") as error:
        validate_video(video_path, max_size_bytes=1)

    assert error.value.code == "file_too_large"


def test_validate_video_enforces_processing_time_limit(tmp_path, monkeypatch):
    from app.services import media_validation

    video_path = create_video(tmp_path / "fixture.mp4")
    ticks = iter([10.0, 12.0])
    monkeypatch.setattr(media_validation.time, "monotonic", lambda: next(ticks))

    with pytest.raises(MediaValidationError) as error:
        validate_video(video_path, max_processing_seconds=1)

    assert error.value.code == "processing_time_limit"


def test_validate_video_enforces_duration_and_frame_limits(tmp_path):
    video_path = create_video(tmp_path / "fixture.mp4")

    with pytest.raises(MediaValidationError) as duration_error:
        validate_video(video_path, max_duration_seconds=1)
    assert duration_error.value.code == "duration_limit"

    with pytest.raises(MediaValidationError) as frame_error:
        validate_video(video_path, max_frame_count=10)
    assert frame_error.value.code == "frame_count_limit"


def test_validate_video_enforces_pixel_limit(tmp_path, monkeypatch):
    video_path = create_video(tmp_path / "fixture.mp4")
    monkeypatch.setattr(settings, "max_video_pixels", 100)

    with pytest.raises(MediaValidationError) as error:
        validate_video(video_path)

    assert error.value.code == "resolution_limit"


@pytest.mark.asyncio
async def test_upload_saves_with_safe_name_and_rejects_bad_signature(tmp_path, monkeypatch):
    storage_dir = tmp_path / "private"
    monkeypatch.setattr(settings, "storage_dir", storage_dir)
    video_path = create_video(tmp_path / "fixture.mp4")

    saved_path, file_hash, display_name = await _save_upload(
        UploadFile(filename=r"..\outside\fixture.mp4", file=video_path.open("rb"))
    )

    assert saved_path.parent == storage_dir.resolve()
    assert saved_path.name != "fixture.mp4"
    assert display_name == "fixture.mp4"
    assert len(file_hash) == 64
    if os.name != "nt":
        assert stat.S_IMODE(saved_path.stat().st_mode) & 0o077 == 0
        assert stat.S_IMODE(storage_dir.stat().st_mode) & 0o077 == 0

    with pytest.raises(MediaValidationError) as error:
        await _save_upload(UploadFile(filename="bad.mp4", file=io.BytesIO(b"not media")))
    assert error.value.code == "unsupported_signature"
    assert len(list(storage_dir.iterdir())) == 1


@pytest.mark.asyncio
async def test_upload_enforces_configured_size_limit_and_cleans_partial_file(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "private")
    monkeypatch.setattr(settings, "max_upload_mb", 0)

    with pytest.raises(MediaValidationError) as error:
        await _save_upload(UploadFile(filename="large.mp4", file=io.BytesIO(b"too large")))

    assert error.value.code == "file_too_large"
    assert list((tmp_path / "private").iterdir()) == []
