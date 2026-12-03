"""Canonical data record shared by dataset adapters and analytics storage."""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, AwareDatetime, model_validator


class FeatureProvenance(BaseModel):
    """Evidence for a specific feature; unknown source facts stay null."""
    model_config = ConfigDict(strict=True, extra='forbid')

    feature_source: str = Field(min_length=1)
    feature_observed_at: AwareDatetime | None = None
    feature_available_at: AwareDatetime | None = None
    source_record_version: str | None = None
    transformation_metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def timestamps(self):
        observed, available = self.feature_observed_at, self.feature_available_at
        if (observed is None) != (available is None):
            raise ValueError('Feature timestamps must be both null or both present')
        if observed is not None and observed > available:
            raise ValueError('Feature observation must not follow availability')
        if not self.feature_source.strip():
            raise ValueError('Feature source must be nonempty')
        return self


class ApplicationRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')

    source_record_id: str | None = None
    borrower_id: str | None = None
    application_timestamp: datetime | None = None
    origination_month: date | None = None
    features: dict[str, FiniteFloat | int | str | None]
    target: Literal[0, 1] | None = None
    outcome_status: str | None = None

    feature_provenance: dict[str, FeatureProvenance] = Field(default_factory=dict)

    @model_validator(mode='after')
    def provenance_features(self):
        if self.feature_provenance.keys() - self.features.keys():
            raise ValueError('Provenance must refer to an existing feature')
        return self
