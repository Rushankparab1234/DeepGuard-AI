from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=1024)


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: EmailStr
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class AnalysisCreate(BaseModel):
    title: str = Field(default="New analysis")


class AnalysisRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    title: str
    file_name: str
    file_hash: str
    status: str
    result_json: Optional[Dict[str, Any]] = None
    created_at: datetime
    updated_at: datetime

class JobStatus(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    analysis_id: int
    status: str
    message: Optional[str] = None
    attempts: int
    created_at: datetime
    updated_at: datetime



class AnalysisList(BaseModel):
    items: List[AnalysisRead]
    total: int
    page: int
    page_size: int
