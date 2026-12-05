"""Development-only monotonic WOE scorecard and independent optbinning comparison."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_scoring.modeling.evaluation import evaluate
from credit_scoring.modeling.research import MonotonicWOE
from credit_scoring.scorecard import ScoreScale
from search_credit_gbdt import SEED, write_json


def run(private, output):
    from optbinning import OptimalBinning
    destination = output/'scorecard-auc-20261203.json'
    if destination.exists():
        raise ValueError('Scorecard report exists; use a fresh output directory.')
    d=joblib.load(private/'development.joblib')
    X,y,folds=d['X'],d['y'],d['folds']
    oof=np.zeros(len(y)); reference_oof=np.zeros(len(y)); rows=[]
    for number,(fit,check) in enumerate(folds):
        # Raw normalized values: no imputation, cap fitting or test-dependent bins.
        woe=MonotonicWOE(bins=10).fit(X.iloc[fit],y.iloc[fit])
        clf=LogisticRegression(max_iter=1000,random_state=SEED).fit(woe.transform(X.iloc[fit]),y.iloc[fit])
        p=clf.predict_proba(woe.transform(X.iloc[check]))[:,1];oof[check]=p
        fitted, held, reference_iv = {},{},{}
        for name in X.columns:
            direction='ascending' if name in ('RevolvingUtilizationOfUnsecuredLines',
                'NumberOfTime30-59DaysPastDueNotWorse','NumberOfTime60-89DaysPastDueNotWorse','NumberOfTimes90DaysLate') else ('descending' if name=='age' else 'auto')
            binner=OptimalBinning(name=name,dtype='numerical',prebinning_method='quantile',
                                 max_n_prebins=10,max_n_bins=10,min_bin_size=.02,monotonic_trend=direction,
                                 solver='cp',time_limit=10)
            binner.fit(X.iloc[fit][name].to_numpy(),y.iloc[fit].to_numpy())
            binner.binning_table.build()
            reference_iv[name]=dict(iv=float(binner.binning_table.iv),status=binner.status,
                auc=float(binner.binning_table.gini/2+.5))
            fitted[name]=binner.transform(X.iloc[fit][name].to_numpy(),metric='woe')
            held[name]=binner.transform(X.iloc[check][name].to_numpy(),metric='woe')
        ref=LogisticRegression(max_iter=1000,random_state=SEED).fit(pd.DataFrame(fitted),y.iloc[fit].to_numpy())
        ref_p=ref.predict_proba(pd.DataFrame(held))[:,1];reference_oof[check]=ref_p
        rows.append(dict(fold=number,monotonic_woe=evaluate(y.iloc[check],p),optbinning=evaluate(y.iloc[check],ref_p),
                         custom_iv=woe.iv_,optbinning_iv=reference_iv))
        print('scorecard fold',number,'AP',rows[-1]['monotonic_woe']['pr_auc'],flush=True)
    pipeline=Pipeline([('woe',MonotonicWOE(bins=10)),('classifier',LogisticRegression(max_iter=1000,random_state=SEED))]).fit(X,y)
    scale=ScoreScale();factor=scale.pdo/np.log(2)
    intercept=float(scale.base_score-factor*np.log(scale.base_odds)-factor*pipeline['classifier'].intercept_[0])
    coefficients=dict(zip(X.columns,pipeline['classifier'].coef_[0]))
    points=[dict(**r,points=float(-factor*coefficients[r['feature']]*r['woe'])) for r in pipeline['woe'].report_]
    np.save(private/'scorecard-oof.npy',oof);np.save(private/'optbinning-oof.npy',reference_oof)
    joblib.dump(pipeline,private/'interpretable-scorecard.joblib')
    write_json(destination,dict(role='Interpretable option; excluded from GBDT blends and final test selection',
        folds=rows,initial_bins=10,age_assumption='decreasing default rate with age; exploratory, not causal/fairness evidence',
        cross_check='Independent optbinning quantile prebins and solver merges; bins differ. '
        'Custom WOE uses additive 0.5 smoothing; optbinning IV is unsmoothed. IV/AUC are comparisons, not equality tests.',
        points_per_bin=points,intercept_points=intercept,scale=dict(base_score=scale.base_score,base_odds=scale.base_odds,pdo=scale.pdo),
        points_formula='total_score = intercept_points + sum(points_for_each_feature_bin); same PDO scaling as ScoreScale',
        iv_interpretation='Training-only separation, not causal importance or held-out discrimination',test_status='never scored'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--private',type=Path,default=Path('data/processed/ml-research-auc-20261203'))
    p.add_argument('--output',type=Path,default=Path('reports/model-improvement'))
    a=p.parse_args();run(a.private,a.output)
