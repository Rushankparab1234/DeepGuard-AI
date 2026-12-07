import pytest

from app.config import Settings


def test_runtime_config_requires_persistent_jwt_secret(monkeypatch):
    monkeypatch.setattr(Settings, "secret_key", "")
    settings = Settings()

    with pytest.raises(RuntimeError, match="DEEPGUARD_SECRET_KEY"):
        settings.validate()


def test_runtime_config_rejects_unsupported_jwt_algorithm(monkeypatch):
    monkeypatch.setattr(
        Settings,
        "secret_key",
        "0123456789abcdef0123456789abcdef",
    )
    monkeypatch.setattr(Settings, "algorithm", "none")
    settings = Settings()

    with pytest.raises(RuntimeError, match="DEEPGUARD_ALGORITHM"):
        settings.validate()


def test_runtime_config_accepts_supported_secret_and_algorithm(monkeypatch):
    monkeypatch.setattr(
        Settings,
        "secret_key",
        "0123456789abcdef0123456789abcdef",
    )
    monkeypatch.setattr(Settings, "algorithm", "HS256")
    monkeypatch.setattr(Settings, "access_token_ttl_minutes", 120)
    settings = Settings()

    settings.validate()
