from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User
from app.schemas import Token, UserCreate, UserRead
from app.security import (
    create_access_token,
    decode_access_token,
    DUMMY_PASSWORD_HASH,
    hash_password,
    verify_password_and_update,
)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
security = HTTPBearer(auto_error=False)
INVALID_CREDENTIALS = "Invalid authentication credentials."
REGISTRATION_ACKNOWLEDGEMENT = (
    "If registration can be completed, sign in with your credentials."
)


@router.post("/register", status_code=status.HTTP_200_OK)
def register_user(payload: UserCreate, db: Session = Depends(get_db)):
    email = payload.email.lower()
    password_hash = hash_password(payload.password)
    existing = db.query(User).filter(User.email == email).one_or_none()
    if existing is None:
        db.add(User(email=email, password_hash=password_hash))
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            if db.query(User).filter(User.email == email).one_or_none() is None:
                raise
    return {"message": REGISTRATION_ACKNOWLEDGEMENT}


@router.post("/login", response_model=Token)
def login_user(payload: UserCreate, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower()).one_or_none()
    if user is None:
        verify_password_and_update(payload.password, DUMMY_PASSWORD_HASH)
        raise HTTPException(
            status_code=401,
            detail=INVALID_CREDENTIALS,
            headers={"WWW-Authenticate": "Bearer"},
        )
    verified, updated_hash = verify_password_and_update(
        payload.password,
        user.password_hash,
    )
    if not verified:
        raise HTTPException(
            status_code=401,
            detail=INVALID_CREDENTIALS,
            headers={"WWW-Authenticate": "Bearer"},
        )
    if updated_hash is not None:
        user.password_hash = updated_hash
        db.commit()
    token = create_access_token(str(user.id))
    return {"access_token": token, "token_type": "bearer"}


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail=INVALID_CREDENTIALS,
            headers={"WWW-Authenticate": "Bearer"},
        )
    user_id = decode_access_token(credentials.credentials)
    if user_id is None:
        raise HTTPException(
            status_code=401,
            detail=INVALID_CREDENTIALS,
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        numeric_user_id = int(user_id)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=401,
            detail=INVALID_CREDENTIALS,
            headers={"WWW-Authenticate": "Bearer"},
        ) from None
    user = db.query(User).filter(User.id == numeric_user_id).one_or_none()
    if user is None:
        raise HTTPException(
            status_code=401,
            detail=INVALID_CREDENTIALS,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


@router.get("/users/me", response_model=UserRead)
def get_my_profile(current_user: User = Depends(get_current_user)):
    return current_user
