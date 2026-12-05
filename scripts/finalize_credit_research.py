"""Select GBDT blends, cross-fit calibration, then score one frozen final model once."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_scoring.modeling.evaluation import evaluate, threshold_analysis, save_evaluation_plot
from credit_scoring.modeling.research import ResearchGBDT
from credit_scoring.modeling.training import TrainedModel, ARTIFACT_VERSION, dependency_versions, load_model
from credit_scoring.preprocessing import FEATURES, TARGET, DatasetPreprocessor
from credit_scoring.preprocessing.dataset import PREPROCESSING_VERSION
from search_credit_gbdt import SEED, acceptance, cross_validate, grouped_folds, make_model, tree_values, write_json
from evaluate_credit_decisions import decisions, grouped_bootstrap, metrics, profit_policy, comparison_metrics, at_specificity


def fold_metrics(y, p, folds, threshold=.5):
    return [metrics(y.iloc[check], p[check], threshold) for _, check in folds]


def summarize(rows):
    names = ('roc_auc','pr_auc','precision','recall','specificity','ks','gini','brier','log_loss','ece')
    return {name: dict(mean=float(np.mean([r[name] for r in rows])),
                       std=float(np.std([r[name] for r in rows], ddof=1))) for name in names}


def select(private, output):
    target = output / 'selection-auc-20261203.json'
    if target.exists():
        raise ValueError('Selection is immutable; choose a fresh run directory to repeat research.')
    d = joblib.load(private / 'development.joblib')
    X, y, folds = d['X'], d['y'], d['folds']
    baseline = json.loads((output / 'baseline-auc-20261203.json').read_text())
    base_scores = baseline['folds']
    models = [dict(name='baseline', family='baseline', parameters={}, folds=baseline['folds'],
                   prediction=np.load(private / 'baseline.npy'))]
    for family in ('lightgbm','xgboost','catboost'):
        report = json.loads((output / f'{family}-trials-auc-20261203.json').read_text())
        best = report['trials'][report['best_trial']]
        models.append(dict(name=family, family=family, parameters=best['parameters'], folds=best['folds'],
                           prediction=np.load(private / f'{family}-{best["number"]}.npy')))
    results = []
    for a in range(11):
        for b in range(11-a):
            for c in range(11-a-b):
                weights = np.array([a,b,c,10-a-b-c], float)/10
                prediction = sum(w*m['prediction'] for w,m in zip(weights,models))
                scores = [comparison_metrics(y.iloc[check],prediction[check]) for _,check in folds]
                results.append(dict(weights=weights.tolist(),mean_auc=float(np.mean([r['auc'] for r in scores])),
                                    mean_ks=float(np.mean([r['ks'] for r in scores])),
                                    mean_ap=float(np.mean([r['ap'] for r in scores])),
                                    folds=scores,**acceptance(base_scores,scores)))
    eligible = [r for r in results if r['accepted']]
    best_observed=max(results,key=lambda r:(r['mean_auc'],r['mean_ks']))
    best = max(eligible, key=lambda r:(r['mean_auc'],r['mean_ks'])) if eligible else next(r for r in results if r['weights']==[1.,0.,0.,0.])
    p = sum(w*m['prediction'] for w,m in zip(best['weights'],models))
    np.save(private / 'selected-raw-oof.npy', p)
    selected_models = [{k:v for k,v in m.items() if k != 'prediction'} for m in models]
    config = dict(seed=SEED, models=selected_models, choice=best,best_observed_blend=best_observed,
                  baseline_mean_auc=baseline['mean_auc'],
                  acceptance='paired mean AUC gain>=0.002, wins>=4/5, KS/recall95/precision95 nondecreasing',
                  recommendation='GBDT challenger qualifies for research comparison' if eligible else 'Baseline stays',
                  tuning_caveat='Search and blend selection share development folds; these estimates are not independent validation.',
                  test_status='not scored', optional_stacking='omitted; weighted GBDT blend is evaluated without a stacker')
    write_json(output / 'blends-auc-20261203.json', results)
    candidates={m['name']:m['prediction'] for m in models}
    candidates['best_blend']=sum(w*m['prediction'] for w,m in zip(best_observed['weights'],models))
    candidates['selected_raw']=p
    operating={}
    for name,prediction in candidates.items():
        operating[name]=dict(discrimination=[comparison_metrics(y.iloc[check],prediction[check]) for _,check in folds],
            fixed_specificity={str(spec):[at_specificity(y.iloc[check],prediction[check],spec)
                for _,check in folds] for spec in (.90,.95,.97,.99)},
            common_profit_cutoff=fold_metrics(y,prediction,folds,profit_policy()['expected_profit_threshold']))
    write_json(output/'candidate-operating-auc-20261203.json',operating)
    write_json(target, config)
    print(config['recommendation'], best, flush=True)


def fit_calibrator(kind, p, y):
    if kind == 'sigmoid':
        return LogisticRegression(C=1e6, max_iter=1000, random_state=SEED).fit(logit(p).reshape(-1,1),y)
    return IsotonicRegression(out_of_bounds='clip').fit(p,y)


def logit(p):
    p = np.clip(p,1e-8,1-1e-8)
    return np.log(p/(1-p))


def calibrated_predictions(kind, model, p):
    return model.predict_proba(logit(p).reshape(-1,1))[:,1] if kind=='sigmoid' else model.predict(p)


def calibrate(private, output):
    if (output / 'frozen-final-auc-20261203.json').exists():
        raise ValueError('Final choice already frozen.')
    selection = json.loads((output / 'selection-auc-20261203.json').read_text())
    d = joblib.load(private / 'development.joblib')
    X,y,folds = d['X'],d['y'],d['folds']
    raw = np.load(private / 'selected-raw-oof.npy')
    predictions = {'none':raw,'sigmoid':np.zeros(len(y)),'isotonic':np.zeros(len(y))}
    active = [(w,m) for w,m in zip(selection['choice']['weights'],selection['models']) if w>0]
    for number,(fit,check) in enumerate(folds):
        inner_X,inner_y = X.iloc[fit],y.iloc[fit]
        inner_folds = grouped_folds(inner_X,inner_y,n=3)
        inner_p = np.zeros(len(fit))
        for weight,model in active:
            part,_ = cross_validate(model['family'],model['parameters'],inner_X,inner_y,inner_folds)
            inner_p += weight*part
        for kind in ('sigmoid','isotonic'):
            calibrator = fit_calibrator(kind,inner_p,inner_y)
            predictions[kind][check] = calibrated_predictions(kind,calibrator,raw[check])
        print('calibration outer fold',number,'completed',flush=True)
    rows = {kind:fold_metrics(y,p,folds) for kind,p in predictions.items()}
    report = {kind:summarize(r) for kind,r in rows.items()}
    # Calibration is a separate secondary analysis. Keep ranking and the AP gate.
    comparison={kind:[comparison_metrics(y.iloc[check],p[check]) for _,check in folds] for kind,p in predictions.items()}
    raw_auc=np.mean([r['auc'] for r in comparison['none']])
    base_scores=selection['models'][0]['folds']
    eligible = ['none']
    baseline_kept = selection['choice']['weights']==[1.,0.,0.,0.]
    for kind in ('sigmoid','isotonic'):
        gate = acceptance(base_scores,comparison[kind])
        report[kind]['paired_against_baseline'] = gate
        # When no model beats the gate, preserve the uncalibrated baseline.
        if not baseline_kept and gate['accepted'] and np.mean([r['auc'] for r in comparison[kind]])>=raw_auc:
            eligible.append(kind)
    kind = min(eligible,key=lambda k:report[k]['brier']['mean'])
    p = predictions[kind]
    for name,values in predictions.items():
        np.save(private / f'calibration-{name}.npy',values)
    write_json(output / 'calibration-auc-20261203.json',dict(methods=report,selected=kind,
                protocol='Outer 5-fold scores; calibration fit on inner 3-fold OOF within outer training only. '
                'Configuration selected on development; conditional estimates, not nested hyperparameter validation.',
                selection_rule='Baseline remains uncalibrated if no challenger passed. Otherwise lowest Brier among AUC/KS/fixed-specificity-gated methods without AUC loss.'))
    threshold3 = threshold_analysis(y,p,false_negative_cost=3,false_positive_cost=1)['selected_threshold']
    decision = decisions(y,p)
    decision['fixed_specificity']=[at_specificity(y,p,spec) for spec in (.90,.95,.97,.99)]
    write_json(output / 'decision-development-auc-20261203.json',decision)
    final = dict(selection_sha256=hashlib.sha256((output/'selection-auc-20261203.json').read_bytes()).hexdigest(),
                 protocol_sha256=hashlib.sha256((output/'protocol-auc-20261203.json').read_bytes()).hexdigest(),
                 calibration=kind, legacy_cost_threshold=threshold3,
                 precision70_threshold=(decision['precision70_development']['threshold'] if decision['precision70_development'] else None),
                 economic_threshold=profit_policy()['expected_profit_threshold'],
                 recall_thresholds=[dict(target_recall=r['target_recall'],threshold=r['threshold'],
                     cv=summarize(fold_metrics(y,p,folds,r['threshold']))) for r in decision['operating_points']],
                 cv_precision70=(summarize(fold_metrics(y,p,folds,decision['precision70_development']['threshold'])) if decision['precision70_development'] else None),
                 specificity_thresholds=[dict(target_specificity=r['target_specificity'],threshold=r['threshold'],
                     cv=summarize(fold_metrics(y,p,folds,r['threshold']))) for r in decision['fixed_specificity']],
                 primary_threshold='specificity95',
                 cv_at_economic_threshold=summarize(fold_metrics(y,p,folds,profit_policy()['expected_profit_threshold'])),
                 cv_at_legacy_cost_threshold=summarize(fold_metrics(y,p,folds,threshold3)),
                 test_caveat='reused test, not an independent confirmation',test_prediction_calls=1)
    np.save(private/'final-oof.npy',p)
    write_json(output/'frozen-final-auc-20261203.json',final)
    print('frozen final calibration',kind,flush=True)


def final_test(private,output,artifact):
    if artifact.exists() or (output/'final-test-auc-20261203.json').exists() or (private/'test-access-started.json').exists():
        raise ValueError('Refusing to repeat test access or overwrite artifacts. Inspect existing run instead.')
    if 'current' in artifact.parts:
        raise ValueError('Never overwrite models/current.')
    selection = json.loads((output/'selection-auc-20261203.json').read_text())
    frozen_path = output/'frozen-final-auc-20261203.json'
    frozen = json.loads(frozen_path.read_text())
    if hashlib.sha256((output/'selection-auc-20261203.json').read_bytes()).hexdigest()!=frozen['selection_sha256']:
        raise ValueError('Selection changed after freeze.')
    if hashlib.sha256((output/'protocol-auc-20261203.json').read_bytes()).hexdigest()!=frozen['protocol_sha256']:
        raise ValueError('Protocol changed after freeze.')
    d = joblib.load(private/'development.joblib')
    X,y = d['X'],d['y']
    prep = DatasetPreprocessor(tree_features=True).fit(X)
    members,weights = [],[]
    dependencies = {}
    for weight,model in zip(selection['choice']['weights'],selection['models']):
        if weight==0:
            continue
        iterations = int(np.median([r['iterations'] for r in model['folds']]))
        estimator = make_model(model['family'],model['parameters'],iterations)
        estimator.fit(tree_values(prep,X,model['family']),y)
        members.append((model['family'],estimator)); weights.append(weight)
        if model['family']!='baseline':
            dependencies[model['family']] = version(model['family'])
    calibrator = None
    if frozen['calibration']!='none':
        calibrator = fit_calibrator(frozen['calibration'],np.load(private/'selected-raw-oof.npy'),y)
    classifier = ResearchGBDT(members,weights,calibrator,frozen['calibration'],dependencies)
    pipeline = Pipeline([('preprocessing',prep),('classifier',classifier)])
    fingerprint = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    metadata = dict(artifact_version=ARTIFACT_VERSION,model_version=fingerprint[:16],
                    preprocessing_version=PREPROCESSING_VERSION,features=list(FEATURES),
                    python=list(platform.python_version_tuple()[:2]),dependencies=dependency_versions(),
                    research_dependencies=dependencies,model_family='research_gbdt',
                    calibrated=frozen['calibration']!='none',target=TARGET,horizon_years=2,
                    seed=SEED,dataset_sha256=json.loads((output/'protocol-auc-20261203.json').read_text())['dataset_sha256'],
                    fit_population='seed-42 train+validation',fit_rows=len(X),selection_sha256=frozen['selection_sha256'],
                    decision_policy_applied=False)
    model = TrainedModel(pipeline,metadata)
    # Check artifact contract and probability equivalence on development before opening test.
    artifact.mkdir(parents=True)
    model.save(artifact/'model.joblib')
    loaded = load_model(artifact/'model.joblib')
    np.testing.assert_allclose(loaded.predict_pd(X.iloc[:5]),model.predict_pd(X.iloc[:5]))
    prep.save(artifact/'preprocessing.joblib')
    write_json(private/'test-access-started.json',dict(frozen_sha256=fingerprint))
    test = joblib.load(private/'sealed-test.joblib')
    test_X,test_y = test[list(FEATURES)],test[TARGET].astype(int)
    p = model.predict_pd(test_X)  # The only final-test prediction call.
    np.savez(private/'final-test-predictions.npz',p=p,y=test_y.to_numpy(),indices=test.index.to_numpy())
    groups = pd.util.hash_pandas_object(test_X,index=False).to_numpy()
    report = dict(caveat=frozen['test_caveat'],model_version=metadata['model_version'],
                  fit_rows=len(X),test_rows=len(test),frozen_sha256=fingerprint,
                  economic=metrics(test_y,p,frozen['economic_threshold']),
                  legacy_cost=metrics(test_y,p,frozen['legacy_cost_threshold']),
                  economic_bootstrap=grouped_bootstrap(test_y,p,groups,frozen['economic_threshold']),
                  legacy_cost_bootstrap=grouped_bootstrap(test_y,p,groups,frozen['legacy_cost_threshold']),
                  specificity95_bootstrap=grouped_bootstrap(test_y,p,groups,next(
                      r['threshold'] for r in frozen.get('specificity_thresholds',[])
                      if r['target_specificity']==.95)) if frozen.get('specificity_thresholds') else None,
                  cv_precision70=frozen.get('cv_precision70'),
                  precision70=(metrics(test_y,p,frozen['precision70_threshold']) if frozen['precision70_threshold'] is not None else None),
                  frozen_specificity_operating_points=[dict(target_specificity=r['target_specificity'],cv=r['cv'],
                      **metrics(test_y,p,r['threshold'])) for r in frozen.get('specificity_thresholds',[])],
                  frozen_recall_operating_points=[dict(target_recall=r['target_recall'],cv=r['cv'],
                      **metrics(test_y,p,r['threshold'])) for r in frozen['recall_thresholds']],
                  cv_economic=frozen['cv_at_economic_threshold'],cv_legacy_cost=frozen['cv_at_legacy_cost_threshold'])
    write_json(output/'final-test-auc-20261203.json',report)
    save_evaluation_plot(test_y,p,output/'final-test-auc-20261203.png')
    print('single final test completed',report['economic']['pr_auc'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['select','calibrate','test'])
    p.add_argument('--private',type=Path,default=Path('data/processed/ml-research-auc-20261203'))
    p.add_argument('--output',type=Path,default=Path('reports/model-improvement'))
    p.add_argument('--artifact',type=Path,default=Path('models/research-auc-20261203'))
    a=p.parse_args()
    if a.stage=='select': select(a.private,a.output)
    elif a.stage=='calibrate': calibrate(a.private,a.output)
    else: final_test(a.private,a.output,a.artifact)
