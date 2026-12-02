import json
import joblib
import numpy as np
import pytest
from credit_scoring.preprocessing import FEATURES, TARGET, DatasetPreprocessor, prepare_data, validate_frame


def test_split_reproducibility_and_train_only_fit(applicants, tmp_path):
    first = prepare_data(applicants)
    again = prepare_data(applicants)
    assert first.X_train.equals(again.X_train)
    assert set(first.X_train.index).isdisjoint(first.X_test.index)
    assert set(first.X_validation.index).isdisjoint(first.X_test.index)
    expected = validate_frame(applicants).loc[first.X_train.index, list(FEATURES)].quantile(.99)
    assert np.allclose(first.preprocessor.caps_, expected)
    assert np.isfinite(first.X_train.to_numpy()).all()
    path = tmp_path / "preprocessing.joblib"
    first.preprocessor.save(path)
    assert json.loads(path.with_suffix('.json').read_text())["features"] == list(FEATURES)
    assert joblib.load(path).transform(applicants[list(FEATURES)]).equals(
        first.preprocessor.transform(applicants[list(FEATURES)]))


def test_missing_sentinel_and_heldout_values(applicants):
    X = applicants[list(FEATURES)].copy()
    X['MonthlyIncome'] = np.nan
    X.loc[0, FEATURES[2]] = 96
    assert np.isnan(validate_frame(X, labeled=False).loc[0, FEATURES[2]])
    transformer = DatasetPreprocessor().fit(X)
    before = transformer.caps_.copy()
    heldout = X.iloc[:2].copy()
    heldout['DebtRatio'] = 1e15
    assert np.isfinite(transformer.transform(heldout).to_numpy()).all()
    assert transformer.caps_.equals(before)
    assert transformer.transform(heldout)['DebtRatio'].max() == before['DebtRatio']


def test_tree_features_preserve_missing_values(applicants, tmp_path):
    X = applicants[list(FEATURES)].iloc[:2].copy()
    X.loc[:, list((FEATURES[2], FEATURES[6], FEATURES[8]))] = [1, 2, 3]
    X.loc[X.index[1], FEATURES[2]] = 96
    transformer = DatasetPreprocessor(tree_features=True).fit(X)
    path = tmp_path / 'tree-preprocessing.joblib'
    transformer.save(path)
    result = joblib.load(path).transform(X)
    assert result.iloc[0]['total_late'] == 6
    assert np.isnan(result.iloc[1]['total_late'])
    assert result.iloc[1]['max_late'] == 3
    assert np.isnan(result.iloc[1][FEATURES[2]])


@pytest.mark.parametrize('column,value', [('age', -1), ('MonthlyIncome', -1),
    ('DebtRatio', float('inf')), (FEATURES[2], 1.5), (TARGET, 2), (TARGET, None)])
def test_invalid_values(applicants, column, value):
    applicants.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_frame(applicants)


def test_schema_and_target_leakage_rejected(applicants):
    with pytest.raises(ValueError):
        DatasetPreprocessor().fit(applicants)
    with pytest.raises(ValueError):
        validate_frame(applicants.drop(columns=['age']))


def test_zero_age_and_duplicate_row_index(applicants):
    applicants.loc[0, 'age'] = 0
    assert np.isnan(validate_frame(applicants).loc[0, 'age'])
    applicants.index = [0] * len(applicants)
    with pytest.raises(ValueError, match='unique row index'):
        prepare_data(applicants)


def test_duplicate_profiles_stay_in_one_split(applicants):
    import pandas as pd
    repeated = pd.concat([applicants, applicants.iloc[:10]], ignore_index=True)
    # Identical feature profiles with conflicting outcomes must also stay together.
    repeated.loc[len(applicants), TARGET] = 1 - repeated.loc[0, TARGET]
    data = prepare_data(repeated)
    hashes = pd.util.hash_pandas_object(validate_frame(repeated)[list(FEATURES)], index=False)
    groups = [set(hashes.loc[X.index]) for X in [data.X_train, data.X_validation, data.X_test]]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])
    assert sum(map(len, [data.X_train, data.X_validation, data.X_test])) == len(repeated)
