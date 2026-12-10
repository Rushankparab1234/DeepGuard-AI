from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2

from app.config import settings


class MediaValidationError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ValidatedVideo:
    file_name: str
    file_size_bytes: int
    sha256: str
    container: str
    duration_seconds: float
    frame_rate: float
    width: int
    height: int
    frame_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def detect_container(path: Path) -> str:
    try:
        with path.open("rb") as media_file:
            header = media_file.read(256)
    except OSError as exc:
        raise MediaValidationError("file_unreadable", "The uploaded file cannot be read.") from exc

    extension = path.suffix.lower()
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        container = "avi"
    elif len(header) >= 4 and header[:4] == b"\x1a\x45\xdf\xa3":
        container = "matroska"
    else:
        ftyp_index = header.find(b"ftyp", 0, 248)
        if ftyp_index >= 4 and len(header) >= ftyp_index + 8:
            brand = header[ftyp_index + 4 : ftyp_index + 8]
            container = "mov" if brand == b"qt  " else "mp4"
        else:
            raise MediaValidationError("unsupported_signature", "File signature is not a supported video container.")

    compatible_extensions = {
        "avi": {".avi"},
        "matroska": {".mkv", ".webm"},
        "mov": {".mov", ".mp4"},
        "mp4": {".mp4", ".mov"},
    }
    if extension not in compatible_extensions[container]:
        raise MediaValidationError(
            "extension_signature_mismatch",
            "The file extension does not match the detected video container.",
        )
    return container


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as media_file:
        for chunk in iter(lambda: media_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_video(
    path: Path,
    *,
    max_size_bytes: Optional[int] = None,
    max_duration_seconds: Optional[float] = None,
    max_frame_count: Optional[int] = None,
    max_processing_seconds: Optional[float] = None,
) -> ValidatedVideo:
    max_size_bytes = max_size_bytes or settings.max_upload_mb * 1024 * 1024
    max_duration_seconds = max_duration_seconds or settings.max_video_duration_seconds
    max_frame_count = max_frame_count or settings.max_video_frames
    max_processing_seconds = max_processing_seconds or settings.max_processing_seconds

    if not path.is_file():
        raise MediaValidationError("file_missing", "The uploaded media file is missing.")
    file_size = path.stat().st_size
    if file_size == 0:
        raise MediaValidationError("empty_file", "The uploaded media file is empty.")
    if file_size > max_size_bytes:
        raise MediaValidationError("file_too_large", "The uploaded media exceeds the configured size limit.")

    container = detect_container(path)
    started_at = time.monotonic()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise MediaValidationError("decode_failed", "The video could not be opened by the installed decoder.")

    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_rate = float(capture.get(cv2.CAP_PROP_FPS))
        reported_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if width <= 0 or height <= 0 or not math.isfinite(frame_rate) or frame_rate <= 0:
            raise MediaValidationError("invalid_metadata", "The video has invalid dimensions or frame-rate metadata.")
        if width * height > settings.max_video_pixels:
            raise MediaValidationError(
                "resolution_limit",
                "The video exceeds the configured resolution limit.",
            )
        if reported_frame_count > 0:
            duration_seconds = reported_frame_count / frame_rate
            if duration_seconds > max_duration_seconds:
                raise MediaValidationError("duration_limit", "The video exceeds the configured duration limit.")
            if reported_frame_count > max_frame_count:
                raise MediaValidationError("frame_count_limit", "The video exceeds the configured frame-count limit.")
            frame_count = reported_frame_count
        else:
            frame_count = 0
            duration_seconds = 0.0
            while True:
                if time.monotonic() - started_at > max_processing_seconds:
                    raise MediaValidationError("processing_time_limit", "Video validation exceeded its time limit.")
                if frame_count >= max_frame_count:
                    decoded, _ = capture.read()
                    if decoded:
                        raise MediaValidationError("frame_count_limit", "The video exceeds the configured frame-count limit.")
                    break
                decoded, _ = capture.read()
                if not decoded:
                    break
                frame_count += 1
                duration_seconds = frame_count / frame_rate
                if duration_seconds > max_duration_seconds:
                    raise MediaValidationError("duration_limit", "The video exceeds the configured duration limit.")

        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        decoded, first_frame = capture.read()
        if not decoded or first_frame is None or first_frame.size == 0:
            raise MediaValidationError("decode_failed", "The video contains no decodable frames.")
        if time.monotonic() - started_at > max_processing_seconds:
            raise MediaValidationError("processing_time_limit", "Video validation exceeded its time limit.")
    finally:
        capture.release()

    return ValidatedVideo(
        file_name=path.name,
        file_size_bytes=file_size,
        sha256=sha256_file(path),
        container=container,
        duration_seconds=round(duration_seconds, 6),
        frame_rate=round(frame_rate, 6),
        width=width,
        height=height,
        frame_count=frame_count,
    )
