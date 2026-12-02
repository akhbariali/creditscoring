"""Canonical data record shared by dataset adapters and analytics storage."""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, FiniteFloat


class ApplicationRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')

    source_record_id: str | None = None
    borrower_id: str | None = None
    application_timestamp: datetime | None = None
    origination_month: date | None = None
    features: dict[str, FiniteFloat | int | str | None]
    target: Literal[0, 1] | None = None
    outcome_status: str | None = None
