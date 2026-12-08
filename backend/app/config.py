import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_YUNET_MODEL_PATH = BASE_DIR / "artifacts" / "face_detection_yunet_2023mar.onnx"


class Settings:
    app_name = "DeepGuard AI"
    app_version = "0.1.0"
    database_url = os.getenv("DEEPGUARD_DATABASE_URL", f"sqlite:///{BASE_DIR / 'deepguard.db'}")
    secret_key = os.getenv("DEEPGUARD_SECRET_KEY", "")
    algorithm = os.getenv("DEEPGUARD_ALGORITHM", "HS256")
    access_token_ttl_minutes = int(os.getenv("DEEPGUARD_TOKEN_TTL_MINUTES", "120"))
    storage_dir = Path(os.getenv("DEEPGUARD_STORAGE_DIR", BASE_DIR / "storage"))
    artifact_dir = Path(os.getenv("DEEPGUARD_ARTIFACT_DIR", BASE_DIR / "artifacts"))
    model_path = Path(os.getenv("DEEPGUARD_MODEL_PATH", artifact_dir / "deepguard_mobilenet_v3_small.pt"))
    yunet_model_path = Path(
        os.getenv(
            "DEEPGUARD_YUNET_MODEL_PATH",
            artifact_dir / DEFAULT_YUNET_MODEL_PATH.name,
        )
    )
    yunet_model_sha256 = os.getenv(
        "DEEPGUARD_YUNET_MODEL_SHA256",
        "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4",
    ).upper()
    yunet_confidence_threshold = float(
        os.getenv("DEEPGUARD_YUNET_CONFIDENCE_THRESHOLD", "0.8")
    )
    yunet_nms_threshold = float(
        os.getenv("DEEPGUARD_YUNET_NMS_THRESHOLD", "0.3")
    )
    yunet_top_k = int(os.getenv("DEEPGUARD_YUNET_TOP_K", "5000"))
    face_crop_size = int(os.getenv("DEEPGUARD_FACE_CROP_SIZE", "224"))
    cors_origins = tuple(
        origin.strip()
        for origin in os.getenv(
            "DEEPGUARD_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    )
    allowed_extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    max_upload_mb = int(os.getenv("DEEPGUARD_MAX_UPLOAD_MB", "250"))
    max_video_duration_seconds = int(os.getenv("DEEPGUARD_MAX_VIDEO_DURATION_SECONDS", "300"))
    max_video_frames = int(os.getenv("DEEPGUARD_MAX_VIDEO_FRAMES", "18000"))
    max_sampled_frames = int(os.getenv("DEEPGUARD_MAX_SAMPLED_FRAMES", "120"))
    frame_sampling_interval_seconds = float(os.getenv("DEEPGUARD_FRAME_INTERVAL_SECONDS", "1.0"))
    max_processing_seconds = int(os.getenv("DEEPGUARD_MAX_PROCESSING_SECONDS", "120"))
    max_job_attempts = int(os.getenv("DEEPGUARD_MAX_JOB_ATTEMPTS", "2"))
    job_lease_seconds = int(os.getenv("DEEPGUARD_JOB_LEASE_SECONDS", "300"))

    def validate(self) -> None:
        if len(self.secret_key.strip()) < 32:
            raise RuntimeError(
                "DEEPGUARD_SECRET_KEY must be set to a persistent secret of at least 32 characters."
            )
        if self.algorithm not in {"HS256", "HS384", "HS512"}:
            raise RuntimeError("DEEPGUARD_ALGORITHM must be one of HS256, HS384, or HS512.")
        if self.access_token_ttl_minutes <= 0:
            raise RuntimeError("DEEPGUARD_TOKEN_TTL_MINUTES must be greater than zero.")


settings = Settings()
