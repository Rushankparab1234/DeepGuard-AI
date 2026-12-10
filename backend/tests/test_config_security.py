import secrets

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


def test_production_config_rejects_placeholder_secret(monkeypatch):
    monkeypatch.setattr(Settings, "environment", "production")
    monkeypatch.setattr(
        Settings,
        "secret_key",
        "replace-with-at-least-32-random-characters",
    )
    monkeypatch.setattr(Settings, "cors_origins", ("https://app.example",))
    monkeypatch.setenv("DEEPGUARD_CORS_ORIGINS", "https://app.example")

    with pytest.raises(RuntimeError, match="non-placeholder"):
        Settings().validate()


def test_production_config_rejects_repeated_secret(monkeypatch):
    monkeypatch.setattr(Settings, "environment", "production")
    monkeypatch.setattr(Settings, "secret_key", "0123456789abcdef" * 2)
    monkeypatch.setattr(Settings, "cors_origins", ("https://app.example",))
    monkeypatch.setenv("DEEPGUARD_CORS_ORIGINS", "https://app.example")

    with pytest.raises(RuntimeError, match="high-entropy"):
        Settings().validate()


def test_production_config_rejects_wildcard_cors(monkeypatch):
    monkeypatch.setattr(Settings, "environment", "production")
    monkeypatch.setattr(Settings, "secret_key", secrets.token_urlsafe(48))
    monkeypatch.setattr(Settings, "cors_origins", ("*",))
    monkeypatch.setenv("DEEPGUARD_CORS_ORIGINS", "*")

    with pytest.raises(RuntimeError, match="Wildcard CORS"):
        Settings().validate()


def test_production_config_rejects_subdomain_wildcard_cors(monkeypatch):
    monkeypatch.setattr(Settings, "environment", "production")
    monkeypatch.setattr(Settings, "secret_key", secrets.token_urlsafe(48))
    monkeypatch.setattr(Settings, "cors_origins", ("https://*.example",))
    monkeypatch.setenv("DEEPGUARD_CORS_ORIGINS", "https://*.example")

    with pytest.raises(RuntimeError, match="Wildcard CORS"):
        Settings().validate()


def test_production_config_requires_explicit_cors_origins(monkeypatch):
    monkeypatch.setattr(Settings, "environment", "production")
    monkeypatch.setattr(Settings, "secret_key", secrets.token_urlsafe(48))
    monkeypatch.setattr(Settings, "cors_origins", ())
    monkeypatch.delenv("DEEPGUARD_CORS_ORIGINS", raising=False)

    with pytest.raises(RuntimeError, match="explicitly configured"):
        Settings().validate()


def test_production_config_accepts_strong_key_and_https_origins(monkeypatch):
    monkeypatch.setattr(Settings, "environment", "production")
    monkeypatch.setattr(Settings, "secret_key", secrets.token_urlsafe(48))
    monkeypatch.setattr(Settings, "cors_origins", ("https://app.example",))
    monkeypatch.setenv("DEEPGUARD_CORS_ORIGINS", "https://app.example")

    production_settings = Settings()
    production_settings.validate()

    assert production_settings.api_docs_enabled is False


@pytest.mark.parametrize("environment", ["development", "test"])
def test_api_docs_auto_setting_is_enabled_outside_production(monkeypatch, environment):
    monkeypatch.setattr(Settings, "environment", environment)
    monkeypatch.setattr(Settings, "enable_api_docs", "auto")

    assert Settings().api_docs_enabled is True
