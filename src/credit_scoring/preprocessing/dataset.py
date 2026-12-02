"""Give Me Some Credit schema and deterministic, leakage-safe splits."""
from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

TARGET = "SeriousDlqin2yrs"
FEATURES = (
    "RevolvingUtilizationOfUnsecuredLines", "age",
    "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
)
COUNTS = FEATURES[2:3] + FEATURES[5:]
DELINQUENCIES = (FEATURES[2], FEATURES[6], FEATURES[8])
PREPROCESSING_VERSION = "1"


def validate_frame(frame: pd.DataFrame, *, labeled: bool = True) -> pd.DataFrame:
    """Normalize numeric values; reject schema drift, infinities and invalid ranges."""
    required = list(FEATURES) + ([TARGET] if labeled else [])
    if frame.empty or not frame.columns.is_unique or not frame.index.is_unique:
        raise ValueError("Data must contain rows, unique columns and a unique row index.")
    missing = set(required) - set(frame.columns)
    extra = set(frame.columns) - set(required) - {"", "Unnamed: 0", "id", "Id"}
    if missing or extra:
        raise ValueError(f"Schema mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}")
    clean = frame[required].copy()
    for name in required:
        clean[name] = pd.to_numeric(clean[name].replace(r"^\s*$", np.nan, regex=True), errors="raise").astype(float)
        values = clean[name]
        if np.isinf(values).any() or (values.dropna() < 0).any():
            raise ValueError(f"{name} must be finite and nonnegative (or missing).")
        if name in COUNTS or name == "age":
            if (values.dropna() % 1 != 0).any():
                raise ValueError(f"{name} must contain whole numbers.")
    # Zero is a known implausible age in the public dataset, treated as missing.
    clean.loc[clean["age"] == 0, "age"] = np.nan
    if (clean["age"].dropna() <= 0).any() or (clean["age"].dropna() > 120).any():
        raise ValueError("age must be in [1, 120].")
    if labeled and (clean[TARGET].isna().any() or not clean[TARGET].isin([0, 1]).all()):
        raise ValueError(f"{TARGET} must be a nonmissing binary target.")
    for name in DELINQUENCIES:
        clean.loc[clean[name].isin([96, 98]), name] = np.nan
    return clean


def quality_report(frame: pd.DataFrame) -> dict:
    """Describe normalized data without fitting any transformations."""
    features = frame[list(FEATURES)]
    return {
        "rows": len(frame),
        "missing_fraction": features.isna().mean().to_dict(),
        "quantiles": json.loads(features.quantile([0, .5, .99, 1]).to_json()),
        "default_rate": float(frame[TARGET].mean()) if TARGET in frame else None,
    }


class DatasetPreprocessor(TransformerMixin, BaseEstimator):
    """Train-fitted upper winsorization and median imputation; no target access."""

    def __init__(self, upper_quantile: float = .99):
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        if not 0 < self.upper_quantile <= 1:
            raise ValueError("upper_quantile must be in (0, 1].")
        clean = validate_frame(X, labeled=False)
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        self.caps_ = clean.quantile(self.upper_quantile).fillna(0)
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.imputer_.fit(clean.clip(upper=self.caps_, axis=1))
        return self

    def transform(self, X):
        clean = validate_frame(X, labeled=False)
        values = self.imputer_.transform(clean.clip(upper=self.caps_, axis=1))
        return pd.DataFrame(values, columns=FEATURES, index=clean.index)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        path.with_suffix(".json").write_text(json.dumps({
            "preprocessing_version": PREPROCESSING_VERSION,
            "features": list(FEATURES), "upper_quantile": self.upper_quantile,
            "caps": self.caps_.to_dict(),
            "imputation_medians": self.imputer_.statistics_.tolist(),
        }, indent=2), encoding="utf-8")


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    preprocessor: DatasetPreprocessor
    report: dict


def prepare_data(frame: pd.DataFrame, *, seed: int = 42,
                 test_size: float = .2, validation_size: float = .2) -> PreparedData:
    """Split 60/20/20 by default; only training rows fit preprocessing."""
    if not 0 < test_size < 1 or not 0 < validation_size < 1 - test_size:
        raise ValueError("Split fractions must be positive and sum to less than one.")
    clean = validate_frame(frame)
    X, y = clean[list(FEATURES)], clean[TARGET].astype(int)
    if y.nunique() != 2:
        raise ValueError("Training data must include both target classes.")
    train, test, yt, ytest = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    train, val, yt, yv = train_test_split(
        train, yt, test_size=validation_size / (1 - test_size), stratify=yt, random_state=seed)
    preprocessor = DatasetPreprocessor().fit(train)
    return PreparedData(preprocessor.transform(train), preprocessor.transform(val),
                        preprocessor.transform(test), yt, yv, ytest, preprocessor,
                        {"all": quality_report(clean), "seed": seed,
                         "splits": {"train": len(train), "validation": len(val), "test": len(test)},
                         "split_default_rates": {"train": float(yt.mean()),
                                                 "validation": float(yv.mean()), "test": float(ytest.mean())}})
