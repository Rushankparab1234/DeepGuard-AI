import secrets
from datetime import datetime, timedelta
from typing import Optional

from jose import jwt
from passlib.context import CryptContext
from passlib.exc import UnknownHashError

from app.config import settings

pwd_context = CryptContext(
    schemes=["pbkdf2_sha256"],
    pbkdf2_sha256__rounds=settings.pbkdf2_sha256_rounds,
    deprecated="auto",
)
DUMMY_PASSWORD_HASH = pwd_context.hash(secrets.token_urlsafe(32))


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    return pwd_context.verify(password, hashed_password)


def verify_password_and_update(password: str, hashed_password: str) -> tuple[bool, str | None]:
    try:
        verified = pwd_context.verify(password, hashed_password)
    except (ValueError, TypeError, UnknownHashError):
        try:
            pwd_context.verify(password, DUMMY_PASSWORD_HASH)
        except (ValueError, TypeError, UnknownHashError):
            pass
        return False, None
    if not verified:
        try:
            if pwd_context.needs_update(hashed_password):
                pwd_context.verify(password, DUMMY_PASSWORD_HASH)
        except (ValueError, TypeError, UnknownHashError):
            pass
        return False, None
    try:
        updated_hash = (
            pwd_context.hash(password)
            if pwd_context.needs_update(hashed_password)
            else None
        )
    except (ValueError, TypeError, UnknownHashError):
        updated_hash = None
    return True, updated_hash


def create_access_token(subject: str) -> str:
    expires_delta = timedelta(minutes=settings.access_token_ttl_minutes)
    to_encode = {"sub": subject, "exp": datetime.utcnow() + expires_delta}
    return jwt.encode(to_encode, settings.secret_key, algorithm=settings.algorithm)


def decode_access_token(token: str) -> Optional[str]:
    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[settings.algorithm],
            options={"require_exp": True, "require_sub": True},
        )
        subject = payload.get("sub")
        return subject if isinstance(subject, str) else None
    except Exception:
        return None
