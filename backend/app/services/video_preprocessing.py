from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from app.config import settings
from app.services.media_validation import MediaValidationError, ValidatedVideo, validate_video
from app.services.face_detection import (
    FaceDetectorUnavailableError,
    load_yunet,
    detect_faces,
    crop_face,
)


@dataclass(frozen=True)
class SampledFrame:
    frame_index: int
    timestamp_seconds: float
    file_name: str
    faces: List[dict] = None


@dataclass(frozen=True)
class PreprocessingResult:
    status: str
    video: dict
    frames: List[SampledFrame]
    errors: List[str]
    face_detection: str = "not_configured"
    face_count: int = 0
    no_face_frames: int = 0
    crop_count: int = 0

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "video": self.video,
            "frames": [asdict(frame) for frame in self.frames],
            "frame_count": len(self.frames),
            "errors": self.errors,
            "face_detection": self.face_detection,
            "face_count": self.face_count,
            "no_face_frames": self.no_face_frames,
            "crop_count": self.crop_count,
        }


def preprocess_video(
    video_path: Path,
    output_dir: Path,
    *,
    validated_video: Optional[ValidatedVideo] = None,
    interval_seconds: Optional[float] = None,
    max_frames: Optional[int] = None,
    max_processing_seconds: Optional[float] = None,
    face_detector=None,
) -> PreprocessingResult:
    interval_seconds = interval_seconds or settings.frame_sampling_interval_seconds
    max_frames = max_frames or settings.max_sampled_frames
    max_processing_seconds = max_processing_seconds or settings.max_processing_seconds
    if interval_seconds <= 0 or max_frames <= 0 or max_processing_seconds <= 0:
        raise ValueError("Sampling interval, frame count, and processing limit must be positive.")

    metadata = validated_video or validate_video(video_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise MediaValidationError("decode_failed", "The video could not be opened for frame extraction.")

    errors: List[str] = []
    face_detection_status = "not_configured"
    detector = face_detector
    try:
        if detector is None:
            detector = load_yunet()
        face_detection_status = "configured"
    except FaceDetectorUnavailableError:
        detector = None
        face_detection_status = "unavailable"
        errors.append("YuNet face detector is unavailable.")

    started_at = time.monotonic()
    frames: List[SampledFrame] = []
    timed_out = False
    detected_face_count = 0
    no_face_frame_count = 0
    crop_count = 0
    fps = metadata.frame_rate
    next_sample_at = 0.0
    frame_index = 0

    try:
        while len(frames) < max_frames:
            if time.monotonic() - started_at > max_processing_seconds:
                errors.append("Frame extraction reached the configured processing-time limit.")
                timed_out = True
                break
            if frame_index >= metadata.frame_count:
                break
            decoded, frame = capture.read()
            if not decoded or frame is None:
                if frame_index == 0:
                    errors.append("No video frames could be decoded.")
                elif metadata.frame_count and frame_index < metadata.frame_count:
                    errors.append(f"Decoding stopped at frame {frame_index} of {metadata.frame_count}.")
                break

            timestamp = frame_index / fps
            if timestamp > settings.max_video_duration_seconds:
                errors.append("Frame extraction reached the configured video-duration limit.")
                break
            if timestamp + 1e-9 >= next_sample_at:
                file_name = f"frame_{len(frames):04d}_{frame_index:09d}.jpg"
                frame_path = output_dir / file_name
                if not cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    errors.append(f"Failed to write sampled frame {frame_index}.")
                else:
                    frame_faces: List[dict] = []
                    if detector is not None:
                        detections = detect_faces(detector, frame)
                        if detections:
                            faces_root = output_dir / "faces"
                            faces_root.mkdir(parents=True, exist_ok=True)
                            for detection in detections:
                                crop = crop_face(frame, detection)
                                if crop is None:
                                    continue
                                crop_name = (
                                    f"frame_{len(frames):04d}_{frame_index:09d}"
                                    f"_face_{detection.face_index:02d}.jpg"
                                )
                                crop_path = faces_root / crop_name
                                if cv2.imwrite(str(crop_path), crop):
                                    crop_count += 1
                                    face_record = detection.to_dict()
                                    face_record["crop_file"] = str(
                                        (Path("faces") / crop_name).as_posix()
                                    )
                                    frame_faces.append(face_record)
                                else:
                                    errors.append(
                                        f"Failed to write face crop for frame {frame_index}, "
                                        f"face {detection.face_index}."
                                    )
                        else:
                            no_face_frame_count += 1
                        detected_face_count += len(frame_faces)
                    frames.append(
                        SampledFrame(
                            frame_index=frame_index,
                            timestamp_seconds=round(timestamp, 6),
                            file_name=file_name,
                            faces=frame_faces,
                        )
                    )
                next_sample_at += interval_seconds
            frame_index += 1
    finally:
        capture.release()

    if not frames:
        if timed_out:
            raise MediaValidationError("processing_time_limit", "Frame extraction exceeded its configured time limit.")
        raise MediaValidationError("no_usable_frames", "No usable frames were extracted from the video.")

    return PreprocessingResult(
        status="completed",
        video=metadata.to_dict(),
        frames=frames,
        errors=errors,
        face_detection=face_detection_status,
        face_count=detected_face_count,
        no_face_frames=no_face_frame_count,
        crop_count=crop_count,
    )
