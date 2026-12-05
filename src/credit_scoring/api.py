"""FastAPI inference from a trusted, trained local model; no placeholder outputs."""
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .modeling.training import load_model
from .scorecard import load_policy, predict_records

logger = logging.getLogger(__name__)
Nonnegative = Annotated[float, Field(ge=0, strict=True)]
Count = Annotated[int, Field(ge=0, strict=True)]


class Applicant(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    RevolvingUtilizationOfUnsecuredLines: Nonnegative | None
    age: Annotated[int, Field(ge=1, le=120, strict=True)] | None
    NumberOfTime30_59DaysPastDueNotWorse: Count | None = Field(alias='NumberOfTime30-59DaysPastDueNotWorse')
    DebtRatio: Nonnegative | None
    MonthlyIncome: Nonnegative | None
    NumberOfOpenCreditLinesAndLoans: Count | None
    NumberOfTimes90DaysLate: Count | None
    NumberRealEstateLoansOrLines: Count | None
    NumberOfTime60_89DaysPastDueNotWorse: Count | None = Field(alias='NumberOfTime60-89DaysPastDueNotWorse')
    NumberOfDependents: Count | None


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    applicants: list[Applicant] = Field(min_length=1, max_length=1000)


class Explanation(BaseModel):
    intercept: float
    contributions: dict[str, float]
    underlying_log_odds: float
    scale: str


class Prediction(BaseModel):
    pd: float = Field(ge=0, le=1)
    score: float
    risk_band: Literal['LOW', 'MEDIUM', 'HIGH']
    model_version: str
    recommendation: Literal['APPROVE', 'REJECT', 'MANUAL_REVIEW']
    policy: dict[str, float]
    score_scale: dict[str, float]
    explanation: Explanation | None


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


def create_app(model_path: str | Path | None = None, policy_path: str | Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.model, app.state.error = None, None
        try:
            app.state.policy, app.state.scale = load_policy(policy_path or os.getenv('CREDIT_SCORING_POLICY'))
            app.state.model = load_model(model_path or os.getenv('CREDIT_SCORING_MODEL', 'models/current/model.joblib'))
        except (OSError, ValueError, TypeError, ImportError, AttributeError, EOFError) as exc:
            app.state.error = f'Model unavailable: {exc}'
            logger.error('%s', app.state.error)
        yield

    app = FastAPI(title='Educational Credit Scoring', version=__version__, lifespan=lifespan)

    @app.get('/health')
    def health(request: Request):
        if request.app.state.model is None:
            return JSONResponse(status_code=503, content={'status': 'unavailable', 'detail': request.app.state.error})
        return {'status': 'ready', 'model_version': request.app.state.model.metadata['model_version']}

    def run(applicants, request):
        if request.app.state.model is None:
            raise HTTPException(status_code=503, detail=request.app.state.error)
        frame = pd.DataFrame([applicant.model_dump(by_alias=True) for applicant in applicants])
        try:
            return predict_records(request.app.state.model, frame,
                                   policy=request.app.state.policy, scale=request.app.state.scale)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post('/predict', response_model=Prediction)
    def predict(applicant: Applicant, request: Request):
        return run([applicant], request)[0]

    @app.post('/predict/batch', response_model=BatchPrediction)
    def predict_batch(batch: BatchRequest, request: Request):
        return {'predictions': run(batch.applicants, request)}

    return app


app = create_app()
