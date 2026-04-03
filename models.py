"""
Pydantic models for the HTTP API contract (what the browser sends and receives).
"""

from pydantic import BaseModel, Field, field_validator


class ReactRequest(BaseModel):
    """Browser sends the user's natural-language task or question."""

    message: str = Field(min_length=1, max_length=8000)

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message cannot be empty or whitespace only")
        return stripped


class ReactResponse(BaseModel):
    """Final model answer plus a chronological trace for debugging."""

    answer: str
    trace: list[dict]
