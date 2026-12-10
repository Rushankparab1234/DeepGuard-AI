import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_YUNET_MODEL_PATH = BASE_DIR / "artifacts" / "face_detection_yunet_2023mar.onnx"


class Settings:
    app_name = "DeepGuard AI"
    app_version = "0.1.0"
    environment = os.getenv("DEEPGUARD_ENVIRONMENT", "development").strip().lower()
    database_url = os.getenv("DEEPGUARD_DATABASE_URL", f"sqlite:///{BASE_DIR / 'deepguard.db'}")
    secret_key = os.getenv("DEEPGUARD_SECRET_KEY", "")
    algorithm = os.getenv("DEEPGUARD_ALGORITHM", "HS256")
    access_token_ttl_minutes = int(os.getenv("DEEPGUARD_TOKEN_TTL_MINUTES", "120"))
    pbkdf2_sha256_rounds = int(os.getenv("DEEPGUARD_PBKDF2_SHA256_ROUNDS", "600000"))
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
    enable_api_docs = os.getenv("DEEPGUARD_ENABLE_API_DOCS", "auto").strip().lower()
    auth_rate_limit_per_minute = int(os.getenv("DEEPGUARD_AUTH_RATE_LIMIT_PER_MINUTE", "10"))
    upload_rate_limit_per_hour = int(os.getenv("DEEPGUARD_UPLOAD_RATE_LIMIT_PER_HOUR", "10"))
    allowed_extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    max_upload_mb = int(os.getenv("DEEPGUARD_MAX_UPLOAD_MB", "250"))
    max_video_pixels = int(os.getenv("DEEPGUARD_MAX_VIDEO_PIXELS", "16777216"))
    upload_retention_days = int(os.getenv("DEEPGUARD_UPLOAD_RETENTION_DAYS", "0"))
    max_video_duration_seconds = int(os.getenv("DEEPGUARD_MAX_VIDEO_DURATION_SECONDS", "300"))
    max_video_frames = int(os.getenv("DEEPGUARD_MAX_VIDEO_FRAMES", "18000"))
    max_sampled_frames = int(os.getenv("DEEPGUARD_MAX_SAMPLED_FRAMES", "120"))
    frame_sampling_interval_seconds = float(os.getenv("DEEPGUARD_FRAME_INTERVAL_SECONDS", "1.0"))
    max_processing_seconds = int(os.getenv("DEEPGUARD_MAX_PROCESSING_SECONDS", "120"))
    max_job_attempts = int(os.getenv("DEEPGUARD_MAX_JOB_ATTEMPTS", "2"))
    job_lease_seconds = int(os.getenv("DEEPGUARD_JOB_LEASE_SECONDS", "300"))

    @property
    def api_docs_enabled(self) -> bool:
        if self.enable_api_docs == "auto":
            return self.environment != "production"
        return self.enable_api_docs in {"1", "true", "yes", "on"}

    def validate(self) -> None:
        if self.environment not in {"development", "test", "production"}:
            raise RuntimeError(
                "DEEPGUARD_ENVIRONMENT must be development, test, or production."
            )
        if len(self.secret_key.strip()) < 32:
            raise RuntimeError(
                "DEEPGUARD_SECRET_KEY must be set to a persistent secret of at least 32 characters."
            )
        if self.environment == "production":
            normalized_secret = self.secret_key.strip().lower()
            placeholders = ("replace-with", "change-me", "your-secret", "example", "sample")
            if (
                any(placeholder in normalized_secret for placeholder in placeholders)
                or len(set(normalized_secret)) < 16
                or any(
                    normalized_secret
                    == normalized_secret[:period]
                    * (len(normalized_secret) // period)
                    for period in range(1, len(normalized_secret) // 2 + 1)
                    if len(normalized_secret) % period == 0
                )
            ):
                raise RuntimeError(
                    "DEEPGUARD_SECRET_KEY must be a non-placeholder, high-entropy secret in production."
                )
            raw_origins = os.getenv("DEEPGUARD_CORS_ORIGINS")
            if raw_origins is None:
                raise RuntimeError(
                    "DEEPGUARD_CORS_ORIGINS must be explicitly configured in production."
                )
            if any("*" in origin for origin in self.cors_origins):
                raise RuntimeError("Wildcard CORS origins are not allowed in production.")
            if any(not origin.startswith("https://") for origin in self.cors_origins):
                raise RuntimeError(
                    "Production CORS origins must use HTTPS. Use an empty list for same-origin deployments."
                )
        if self.algorithm not in {"HS256", "HS384", "HS512"}:
            raise RuntimeError("DEEPGUARD_ALGORITHM must be one of HS256, HS384, or HS512.")
        if self.access_token_ttl_minutes <= 0:
            raise RuntimeError("DEEPGUARD_TOKEN_TTL_MINUTES must be greater than zero.")
        if self.pbkdf2_sha256_rounds < 600000:
            raise RuntimeError("DEEPGUARD_PBKDF2_SHA256_ROUNDS must be at least 600000.")
        if self.enable_api_docs not in {
            "auto",
            "1",
            "true",
            "yes",
            "on",
            "0",
            "false",
            "no",
            "off",
        }:
            raise RuntimeError("DEEPGUARD_ENABLE_API_DOCS must be auto or a boolean value.")
        if self.auth_rate_limit_per_minute <= 0:
            raise RuntimeError("DEEPGUARD_AUTH_RATE_LIMIT_PER_MINUTE must be greater than zero.")
        if self.upload_rate_limit_per_hour <= 0:
            raise RuntimeError("DEEPGUARD_UPLOAD_RATE_LIMIT_PER_HOUR must be greater than zero.")
        if self.max_upload_mb <= 0:
            raise RuntimeError("DEEPGUARD_MAX_UPLOAD_MB must be greater than zero.")
        if self.max_video_pixels <= 0:
            raise RuntimeError("DEEPGUARD_MAX_VIDEO_PIXELS must be greater than zero.")
        if self.upload_retention_days < 0:
            raise RuntimeError("DEEPGUARD_UPLOAD_RETENTION_DAYS cannot be negative.")


settings = Settings()
