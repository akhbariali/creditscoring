"""Aggregate research metrics; thresholds are selected only on development OOF."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from credit_scoring.modeling.evaluation import evaluate, threshold_analysis

RECALL_TARGETS = (.30, .40, .47, .55, .65, .75)
ECONOMICS = dict(annual_interest_rate=.0479, annual_funding_cost=.0294,
                 term_months=24, loss_given_default=.75, illustrative_exposure=10000.,
                 maximum_credit_line=25000., loan_to_monthly_income_ratio=3., review_margin=.20)


def metrics(y, p, threshold):
    result = evaluate(y, p, 1. if threshold is None else threshold)
    if threshold is None:
        y = np.asarray(y)
        result.update(threshold=None, precision=0., recall=0.,
                      confusion_matrix=[[int((y==0).sum()),0],[int((y==1).sum()),0]])
    tn, fp = result['confusion_matrix'][0]
    result.update(specificity=tn/(tn+fp), false_positive_rate=fp/(tn+fp), gini=2*result['roc_auc']-1)
    return result


def at_specificity(y, p, specificity):
    """Largest attainable recall without exceeding the specified false-positive rate."""
    if not 0 < specificity <= 1:
        raise ValueError('Specificity must be in (0,1].')
    fpr, _, thresholds = roc_curve(y,p,drop_intermediate=False)
    cutoff = thresholds[np.flatnonzero(1-fpr >= specificity)[-1]]
    cutoff = float(cutoff) if np.isfinite(cutoff) else None
    return dict(target_specificity=specificity, **metrics(y,p,cutoff))


def comparison_metrics(y,p):
    result=metrics(y,p,.5)
    spec95=at_specificity(y,p,.95)
    return dict(auc=result['roc_auc'],ap=result['pr_auc'],ks=result['ks'],
                recall95=spec95['recall'],precision95=spec95['precision'],
                specificity95=spec95['specificity'])


def operating_points(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    rows = []
    for target in RECALL_TARGETS:
        eligible = np.flatnonzero(recall[:-1] >= target)
        # Largest cutoff attaining at least target recall, without splitting ties.
        cutoff = float(thresholds[eligible[-1]])
        rows.append(dict(target_recall=target, **metrics(y, p, cutoff)))
    return rows


def deciles(y, p):
    y, p = np.asarray(y), np.asarray(p)
    # Stable input-order tie breaking is label blind; deciles can split equal PDs.
    chunks = np.array_split(np.argsort(-p, kind='stable'), 10)
    rows, cumulative = [], 0
    for number, indices in enumerate(chunks, 1):
        defaults = int(y[indices].sum())
        cumulative += defaults
        rows.append(dict(decile=number, rows=len(indices), defaults=defaults,
                         min_pd=float(p[indices].min()), max_pd=float(p[indices].max()),
                         default_rate=float(y[indices].mean()), lift=float(y[indices].mean()/y.mean()),
                         cumulative_gain=float(cumulative/y.sum())))
    return rows


def profit_policy(assumptions=ECONOMICS):
    a = assumptions
    net_return = (a['annual_interest_rate'] - a['annual_funding_cost']) * a['term_months']/12
    if not 0 < net_return or not 0 < a['loss_given_default'] <= 1:
        raise ValueError('Positive net return and LGD in (0,1] required.')
    threshold = net_return / (net_return + a['loss_given_default'])
    return dict(expected_profit_threshold=threshold,
                approve_max_pd=threshold*(1-a['review_margin']),
                reject_min_pd=threshold*(1+a['review_margin']),
                exposure=a['illustrative_exposure'], net_return_fraction=net_return,
                fn_fp_ratio=a['loss_given_default']/net_return)


def decisions(y, p):
    policy = profit_policy()
    precision, recall, thresholds = precision_recall_curve(y, p)
    eligible = np.flatnonzero(precision[:-1] >= .70)
    # A singleton can have precision 1 by chance; show support explicitly.
    precision70 = None
    if len(eligible):
        i = eligible[np.argmax(recall[eligible])]
        precision70 = dict(target_precision=.70, **metrics(y, p, float(thresholds[i])))
        precision70['flagged_rows'] = int((np.asarray(p) >= thresholds[i]).sum())
    sensitivity = []
    for ratio in (1, 2, 3, 5, 10, 20, 40):
        cutoff = threshold_analysis(y, p, false_negative_cost=ratio, false_positive_cost=1)['selected_threshold']
        assessment = metrics(y, p, cutoff)
        (tn, fp), (fn, tp) = assessment['confusion_matrix']
        sensitivity.append(dict(fn_fp_ratio=ratio, mean_cost=(fn*ratio+fp)/len(y), **assessment))
    approved = np.asarray(p) < policy['expected_profit_threshold']
    expected = ECONOMICS['illustrative_exposure']*((1-np.asarray(p))*policy['net_return_fraction']-np.asarray(p)*ECONOMICS['loss_given_default'])
    realized = ECONOMICS['illustrative_exposure']*((1-np.asarray(y))*policy['net_return_fraction']-np.asarray(y)*ECONOMICS['loss_given_default'])
    return dict(precision70_development=precision70, operating_points=operating_points(y, p), deciles=deciles(y, p),
                illustrative_profit=dict(approved_rows=int(approved.sum()),
                    expected_total=float(expected[approved].sum()), realized_total=float(realized[approved].sum()),
                    expected_per_application=float(expected[approved].sum()/len(y)),
                    realized_per_application=float(realized[approved].sum()/len(y))),
                economics=ECONOMICS, suggested_policy=policy,
                economic_metrics=metrics(y, p, policy['expected_profit_threshold']),
                cost_ratio_sensitivity=sensitivity,
                interpretation='Illustrative constant exposure and simple net interest; not an observed loan profit model. '
                'Capital, operating cost, amortization, prepayment, recoveries and reject inference omitted. '
                'No applicant income or exposure is fabricated. Review band is an explicit +/-20% policy buffer.')


def grouped_bootstrap(y, p, groups, threshold, resamples=1000, seed=42):
    y, p = np.asarray(y), np.asarray(p)
    _, inverse = np.unique(groups, return_inverse=True)
    n = int(inverse.max()+1)
    rng = np.random.default_rng(seed)
    values = {name: [] for name in ('auc','ap','ks','precision','recall','specificity')}
    predicted = np.zeros(len(p),bool) if threshold is None else p >= threshold
    attempts = 0
    while len(values['auc']) < resamples:
        attempts += 1
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[inverse]
        if not (weights[y == 0].sum() and weights[y == 1].sum()):
            if attempts > resamples * 100:
                raise ValueError('Too few mixed-class group resamples.')
            continue
        tp = weights[(y == 1) & predicted].sum()
        fp = weights[(y == 0) & predicted].sum()
        tn = weights[(y == 0) & ~predicted].sum()
        fn = weights[(y == 1) & ~predicted].sum()
        fpr,tpr,_=roc_curve(y,p,sample_weight=weights)
        row = dict(auc=roc_auc_score(y, p, sample_weight=weights),ks=float(np.max(tpr-fpr)),
                   ap=average_precision_score(y, p, sample_weight=weights),
                   precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn), specificity=tn/(tn+fp))
        for name, value in row.items():
            values[name].append(float(value))
    return dict(resamples=resamples, attempts=attempts, seed=seed, unit='normalized feature-profile group',
                limitation='Conditional on fixed chosen model and thresholds; does not capture tuning or training uncertainty.',
                intervals={name: np.quantile(v, [.025,.975]).tolist() for name,v in values.items()})
