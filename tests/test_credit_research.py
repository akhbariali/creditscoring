"""Synthetic checks for research leakage boundaries, decisions and artifacts."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_scoring.modeling.research import MonotonicWOE, ResearchGBDT
from credit_scoring.preprocessing import FEATURES
from credit_scoring.scorecard import ScoreScale


@pytest.fixture
def research(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import search_credit_gbdt
    import evaluate_credit_decisions
    import finalize_credit_research
    return search_credit_gbdt, evaluate_credit_decisions, finalize_credit_research


def test_acceptance_is_paired_and_does_not_round_up(research):
    search, _, _ = research
    baseline = [dict(auc=.85,ks=.58,recall95=.48,precision95=.41) for _ in range(5)]
    candidate=[dict(auc=.8521,ks=.581,recall95=.481,precision95=.411) for _ in range(5)]
    assert search.acceptance(baseline,candidate)['accepted']
    assert not search.acceptance(baseline,[dict(r,auc=.8519999) for r in candidate])['accepted']
    for key in ('ks','recall95','precision95'):
        worse=[dict(r,**{key:baseline[0][key]-.001}) for r in candidate]
        assert not search.acceptance(baseline,worse)['accepted']
    three_wins=[dict(r,auc=.86 if i<3 else .849) for i,r in enumerate(candidate)]
    assert not search.acceptance(baseline,three_wins)['accepted']
    with pytest.raises(ValueError):
        search.acceptance(baseline,candidate[:4])


def test_profile_groups_are_isolated_and_folds_repeat(research):
    search, _, _ = research
    X = pd.DataFrame({'a':np.repeat(np.arange(100),2)})
    y = pd.Series(np.repeat(np.arange(100)%3==0,2).astype(int))
    first, second = search.grouped_folds(X,y), search.grouped_folds(X,y)
    checked=[]
    for (fit,check),(fit2,check2) in zip(first,second):
        assert set(X.iloc[fit].a).isdisjoint(X.iloc[check].a)
        np.testing.assert_array_equal(fit,fit2)
        np.testing.assert_array_equal(check,check2)
        checked.extend(check)
    assert sorted(checked)==list(range(len(X)))


def test_economics_specificity_and_cluster_bootstrap(research):
    _, decision, _ = research
    y=np.array([0,0,1,1]);p=np.array([.1,.2,.3,.9])
    result=decision.metrics(y,p,.25)
    assert result['specificity']==1 and result['precision']==1 and result['recall']==1
    policy=decision.profit_policy()
    assert policy['expected_profit_threshold']==pytest.approx(.037/(.037+.75))
    assert policy['approve_max_pd'] < policy['expected_profit_threshold'] < policy['reject_min_pd']
    assert policy['exposure']==10000
    # Two pure duplicate clusters: valid resamples are the same perfect ranking.
    a=decision.grouped_bootstrap(y,p,[0,0,1,1],.25,resamples=20)
    b=decision.grouped_bootstrap(y,p,[0,0,1,1],.25,resamples=20)
    assert a==b
    assert a['intervals']['auc']==[1.,1.]
    assert a['attempts']>20
    points=decision.operating_points(y,p)
    assert all(r['recall']>=r['target_recall'] for r in points)
    table=decision.deciles(np.tile(y,10),np.tile(p,10))
    assert sum(r['rows'] for r in table)==40
    assert table[-1]['cumulative_gain']==1


def test_monotonic_merges_missing_and_points_are_consistent():
    X=pd.DataFrame({'RevolvingUtilizationOfUnsecuredLines':np.repeat(np.arange(10),10).astype(float),
                    'age':np.repeat(np.arange(20,30),10).astype(float)})
    rng=np.random.default_rng(42)
    y=pd.Series(rng.binomial(1,np.tile([.1,.8,.2,.7,.3,.9,.4,.6,.5,.9],10)))
    X.loc[0,:]=np.nan
    woe=MonotonicWOE(bins=10).fit(X,y)
    for name,direction in [('RevolvingUtilizationOfUnsecuredLines',1),('age',-1)]:
        rows=[r for r in woe.report_ if r['feature']==name and not r['missing'] and r['good']+r['bad']]
        rates=np.array([r['bad']/(r['bad']+r['good']) for r in rows])
        assert (direction*np.diff(rates)>=-1e-12).all()
        assert any(r['feature']==name and r['missing'] for r in woe.report_)
    from sklearn.linear_model import LogisticRegression
    clf=LogisticRegression().fit(woe.transform(X),y)
    before=[v.copy() for v in woe.edges_.values()]
    held=X.copy();held.iloc[0]=[1000000,120]
    transformed=woe.transform(held)
    for old,current in zip(before,woe.edges_.values()):
        np.testing.assert_array_equal(old,current)
    factor=20/np.log(2)
    intercept=600-factor*np.log(50)-factor*clf.intercept_[0]
    points=intercept-(transformed.to_numpy()*clf.coef_[0]*factor).sum(axis=1)
    np.testing.assert_allclose(points,ScoreScale().score(clf.predict_proba(transformed)[:,1]))


def test_final_test_guard_precedes_data_access(research,tmp_path):
    _,_,final=research
    private=tmp_path/'private';private.mkdir()
    (private/'test-access-started.json').write_text('{}')
    with pytest.raises(ValueError,match='repeat test access'):
        final.final_test(private,tmp_path/'reports',tmp_path/'model')
    (private/'test-access-started.json').unlink()
    with pytest.raises(ValueError,match='models/current'):
        final.final_test(private,tmp_path/'reports',tmp_path/'models'/'current')


def test_research_wrapper_preserves_probability_contract_and_checks_dependencies():
    class Estimator:
        def predict_proba(self,X):
            assert np.isfinite(X).all().all()
            return np.tile([.8,.2],(len(X),1))
    x=pd.DataFrame({'value':[np.nan,1.]})
    classifier=ResearchGBDT([('catboost',Estimator())],[1.])
    np.testing.assert_allclose(classifier.predict_proba(x),[[.8,.2],[.8,.2]])
    classifier.dependencies={'numpy':'not-the-installed-version'}
    with pytest.raises(ValueError,match='dependency mismatch'):
        classifier.predict_proba(x)


def test_early_stopping_uses_only_inner_training_rows(research,monkeypatch):
    search,_,_=research
    fits=[];evaluations=[];preprocessing_fits=[]
    from credit_scoring.preprocessing import DatasetPreprocessor
    class Preprocessor(DatasetPreprocessor):
        def fit(self,X,y=None):
            preprocessing_fits.append(set(X.index))
            return super().fit(X,y)
    class Estimator:
        best_iteration_=17
        def fit(self,X,y,**kwargs):
            fits.append(set(X.index))
            if 'eval_set' in kwargs:
                evaluations.append(set(kwargs['eval_set'][0][0].index))
            return self
    monkeypatch.setattr(search,'DatasetPreprocessor',Preprocessor)
    monkeypatch.setattr(search,'make_model',lambda *a,**k:Estimator())
    # Fit-fold receives only outer-training rows; evaluation rows are absent.
    X=pd.DataFrame({name:np.arange(100,dtype=float)%5+1 for name in FEATURES},index=np.arange(100)+500)
    X['age']=np.arange(100)%60+20
    y=pd.Series(np.arange(100)%3==0,index=X.index).astype(int)
    _,_,iterations=search.fit_fold('lightgbm',{},X,y)
    assert iterations==17
    assert fits[0].isdisjoint(evaluations[0])
    assert fits[0]|evaluations[0]==set(X.index)
    assert preprocessing_fits==fits
    assert fits[1]==set(X.index)


def test_frozen_final_artifact_roundtrip_and_single_prediction(research,tmp_path,monkeypatch):
    import hashlib
    import joblib
    _,_,final=research
    private=tmp_path/'private';output=tmp_path/'report';artifact=tmp_path/'artifact'
    private.mkdir();output.mkdir()
    rng=np.random.default_rng(42)
    X=pd.DataFrame({name:rng.integers(1,10,160).astype(float) for name in FEATURES})
    X['age']+=30
    y=pd.Series(np.arange(160)%4==0).astype(int)
    joblib.dump(dict(X=X,y=y),private/'development.joblib')
    test=X.iloc[:40].copy();test.index+=1000
    test['SeriousDlqin2yrs']=y.iloc[:40].to_numpy()
    joblib.dump(test,private/'sealed-test.joblib')
    selection=dict(choice=dict(weights=[1.]),models=[dict(family='baseline',parameters={},
                   folds=[dict(iterations=120) for _ in range(5)])])
    final.write_json(output/'selection-auc-20261203.json',selection)
    final.write_json(output/'protocol-auc-20261203.json',dict(dataset_sha256='synthetic'))
    frozen=dict(selection_sha256=hashlib.sha256((output/'selection-auc-20261203.json').read_bytes()).hexdigest(),
                protocol_sha256=hashlib.sha256((output/'protocol-auc-20261203.json').read_bytes()).hexdigest(),
                calibration='none',economic_threshold=.05,legacy_cost_threshold=.24,
                precision70_threshold=None,recall_thresholds=[],cv_at_economic_threshold={},
                cv_at_legacy_cost_threshold={},test_caveat='synthetic test')
    final.write_json(output/'frozen-final-auc-20261203.json',frozen)
    monkeypatch.setattr(final,'grouped_bootstrap',lambda *a,**k:dict(synthetic=True))
    monkeypatch.setattr(final,'save_evaluation_plot',lambda *a,**k:None)
    calls=[]
    original=final.TrainedModel.predict_pd
    def recorded(model,frame):
        calls.append(frame.index.tolist())
        return original(model,frame)
    monkeypatch.setattr(final.TrainedModel,'predict_pd',recorded)
    final.final_test(private,output,artifact)
    assert sum(indices==test.index.tolist() for indices in calls)==1
    assert (artifact/'model.joblib').exists()
    assert (output/'final-test-auc-20261203.json').exists()
    with pytest.raises(ValueError,match='repeat test access'):
        final.final_test(private,output,tmp_path/'other-artifact')
    # Changes after freeze cannot silently alter a future final fit.
    (private/'test-access-started.json').unlink()
    (output/'final-test-auc-20261203.json').unlink()
    final.write_json(output/'protocol-auc-20261203.json',dict(dataset_sha256='changed'))
    with pytest.raises(ValueError,match='Protocol changed'):
        final.final_test(private,output,tmp_path/'other-artifact')


def test_fixed_specificity_respects_ties_and_reject_none(research):
    _,decision,_=research
    labels=np.r_[np.zeros(100),np.ones(100)]
    probabilities=np.r_[np.full(90,.1),np.full(10,.8),np.full(100,.9)]
    result=decision.at_specificity(labels,probabilities,.90)
    assert result['specificity']==.90
    assert result['recall']==1
    assert result['precision']==pytest.approx(100/110)
    tied=decision.at_specificity([0,1],[1.,1.],.95)
    assert tied['threshold'] is None
    assert tied['specificity']==1 and tied['recall']==0
    assert tied['confusion_matrix']==[[1,0],[1,0]]
