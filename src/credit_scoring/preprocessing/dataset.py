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

from ..schemas import COUNTS, DELINQUENCIES, FEATURES, TARGET

PREPROCESSING_VERSION = "1"
TREE_FEATURES = ("total_late", "max_late", "estimated_monthly_debt",
                 "income_per_household_member", "nonmortgage_lines")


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
    """Prepare numeric inputs for either median-imputed models or boosted trees."""

    tree_features = False  # Fallback for artifacts written before this option.

    def __init__(self, upper_quantile: float = .99, *, tree_features: bool = False):
        self.upper_quantile = upper_quantile
        self.tree_features = tree_features

    def fit(self, X, y=None):
        if not 0 < self.upper_quantile <= 1:
            raise ValueError("upper_quantile must be in (0, 1].")
        clean = validate_frame(X, labeled=False)
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        if self.tree_features:
            values = self._tree_values(clean)
            self.empty_tree_features_ = values.columns[values.isna().all()].tolist()
            return self
        self.caps_ = clean.quantile(self.upper_quantile).fillna(0)
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.imputer_.fit(clean.clip(upper=self.caps_, axis=1))
        return self

    @staticmethod
    def _tree_values(clean):
        late = clean[list(DELINQUENCIES)]
        income = clean["MonthlyIncome"]
        return clean.assign(
            total_late=late.sum(axis=1, min_count=len(DELINQUENCIES)),
            max_late=late.max(axis=1),
            estimated_monthly_debt=clean["DebtRatio"] * income.where(income > 0),
            income_per_household_member=income / (1 + clean["NumberOfDependents"]),
            nonmortgage_lines=clean["NumberOfOpenCreditLinesAndLoans"] - clean["NumberRealEstateLoansOrLines"],
        ).replace([np.inf, -np.inf], np.nan)

    def transform(self, X):
        clean = validate_frame(X, labeled=False)
        if self.tree_features:
            values = self._tree_values(clean)
            # HistGradientBoosting needs an observed value when learning bin edges.
            values[self.empty_tree_features_] = 0.
            return values
        values = self.imputer_.transform(clean.clip(upper=self.caps_, axis=1))
        return pd.DataFrame(values, columns=FEATURES, index=clean.index)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        details = ({"derived_features": list(TREE_FEATURES), "missing_values": "native",
                    "empty_features_filled_with_zero": self.empty_tree_features_}
                   if self.tree_features else {"upper_quantile": self.upper_quantile,
                                               "caps": self.caps_.to_dict(),
                                               "imputation_medians": self.imputer_.statistics_.tolist()})
        path.with_suffix(".json").write_text(json.dumps({
            "preprocessing_version": PREPROCESSING_VERSION,
            "features": list(FEATURES), **details,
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
    """Split profile groups approximately 60/20/20; fit on training rows only."""
    if not 0 < test_size < 1 or not 0 < validation_size < 1 - test_size:
        raise ValueError("Split fractions must be positive and sum to less than one.")
    clean = validate_frame(frame)
    X, y = clean[list(FEATURES)], clean[TARGET].astype(int)
    if y.nunique() != 2:
        raise ValueError("Training data must include both target classes.")
    # Split identical normalized profiles together, including conflicting labels.
    # Group-level any-event stratification makes row proportions approximate.
    groups = pd.util.hash_pandas_object(X, index=False)
    group_labels = y.groupby(groups).max()
    train_groups, test_groups = train_test_split(
        group_labels.index.to_numpy(), test_size=test_size,
        stratify=group_labels.to_numpy(), random_state=seed)
    train_groups, val_groups = train_test_split(
        train_groups, test_size=validation_size / (1 - test_size),
        stratify=group_labels.loc[train_groups].to_numpy(), random_state=seed)
    train, val, test = [X.loc[groups.isin(ids)] for ids in (train_groups, val_groups, test_groups)]
    yt, yv, ytest = [y.loc[part.index] for part in (train, val, test)]
    preprocessor = DatasetPreprocessor().fit(train)
    return PreparedData(preprocessor.transform(train), preprocessor.transform(val),
                        preprocessor.transform(test), yt, yv, ytest, preprocessor,
                        {"all": quality_report(clean), "seed": seed, "split_strategy": "stratified_feature_profile_groups",
                         "splits": {"train": len(train), "validation": len(val), "test": len(test)},
                         "split_default_rates": {"train": float(yt.mean()),
                                                 "validation": float(yv.mean()), "test": float(ytest.mean())}})
