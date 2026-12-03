"""Render aggregate AUC-first results; preserve historical evidence below the new section."""
import argparse
import json
from pathlib import Path

import numpy as np

from search_credit_gbdt import write_json

START='<!-- paired-research-auc-20261203:start -->'
END='<!-- paired-research-auc-20261203:end -->'


def load(root,name):
    return json.loads((root/f'{name}-auc-20261203.json').read_text())


def estimate(values,percent=False):
    mean,std=np.mean(values),np.std(values,ddof=1)
    return f'{mean:.2%} ± {std:.2%}' if percent else f'{mean:.6f} ± {std:.6f}'


def replace_section(path,section):
    original=path.read_text()
    if START in original:
        before,tail=original.split(START,1);_,after=tail.split(END,1)
        text=before+START+'\n'+section+'\n'+END+after
    else:
        title,body=original.split('\n',1)
        text=title+'\n\n'+START+'\n'+section+'\n'+END+'\n'+body
    path.write_text(text)


def render(root):
    selection=load(root,'selection');test=load(root,'final-test');frozen=load(root,'frozen-final')
    calibration=load(root,'calibration');decision=load(root,'decision-development')
    operating=load(root,'candidate-operating');baseline=load(root,'baseline');choice=selection['choice']
    ci=test['specificity95_bootstrap']['intervals'];p95=next(r for r in test['frozen_specificity_operating_points'] if r['target_specificity']==.95)
    table=['| Candidate | CV AUC ± std | CV KS ± std | CV recall@95 ± std | CV precision@95 ± std | Paired AUC gain / wins | Accepted |',
           '| --- | ---: | ---: | ---: | ---: | --- | --- |']
    for name in ('baseline','lightgbm','xgboost','catboost','best_blend','selected_raw'):
        d=operating[name]['discrimination']
        if name=='baseline':
            gate=None
        elif name=='selected_raw':
            gate=choice
        elif name=='best_blend':
            gate=selection['best_observed_blend']
        else:
            trials=load(root,f'{name}-trials');gate=trials['trials'][trials['best_trial']]
        cells=[estimate([r[k] for r in d],k in ('recall95','precision95')) for k in ('auc','ks','recall95','precision95')]
        delta=f"{gate['mean_auc_gain']:+.6f} / {gate['fold_wins']}/5" if gate else 'reference'
        status=('yes' if gate['accepted'] else 'no') if gate else 'reference'
        table.append('| '+name+' | '+' | '.join(cells)+f' | {delta} | {status} |')
    weights=', '.join(f"{m['name']}={w:.1f}" for m,w in zip(selection['models'],choice['weights']) if w)
    fixed=['| Candidate | Target specificity | CV recall ± std | CV precision ± std | CV achieved specificity ± std |',
           '| --- | ---: | ---: | ---: | ---: |']
    for name in operating:
        for spec,rows in operating[name]['fixed_specificity'].items():
            fixed.append(f'| {name} | {float(spec):.0%} | '+' | '.join(estimate([r[k] for r in rows],True) for k in ('recall','precision','specificity'))+' |')
        rows=operating[name]['common_profit_cutoff']
        fixed.append(f'| {name} | common profit cutoff | '+' | '.join(estimate([r[k] for r in rows],True) for k in ('recall','precision','specificity'))+' |')
    held=['| OOF target specificity | Frozen cutoff | Final specificity (CV mean ± std at frozen cutoff) | Final recall (CV mean ± std) | Final precision (CV mean ± std) |',
          '| ---: | ---: | ---: | ---: | ---: |']
    for r in test['frozen_specificity_operating_points']:
        cells=[f"{r[k]:.2%} (CV {r['cv'][k]['mean']:.2%} ± {r['cv'][k]['std']:.2%})" for k in ('specificity','recall','precision')]
        held.append(f"| {r['target_specificity']:.0%} | {str(r['threshold'])} | "+' | '.join(cells)+' |')
    for label,key,cv_key in [('profit','economic','cv_economic'),('legacy 3:1','legacy_cost','cv_legacy_cost')]:
        r=test[key];reference=test[cv_key]
        cells=[f"{r[k]:.2%} (CV {reference[k]['mean']:.2%} ± {reference[k]['std']:.2%})"
               for k in ('specificity','recall','precision')]
        held.append(f"| {label} | {r['threshold']:.6f} | "+' | '.join(cells)+' |')
    recall_rows=['| Target OOF recall | Frozen cutoff | Final recall (CV mean ± std) | Final precision (CV mean ± std) | Final specificity (CV mean ± std) |',
                 '| ---: | ---: | ---: | ---: | ---: |']
    for r in test['frozen_recall_operating_points']:
        cells=[f"{r[k]:.2%} (CV {r['cv'][k]['mean']:.2%} ± {r['cv'][k]['std']:.2%})" for k in ('recall','precision','specificity')]
        recall_rows.append(f"| {r['target_recall']:.0%} | {r['threshold']:.6f} | "+' | '.join(cells)+' |')
    cv=test['cv_economic'];m=test['economic']
    test_lines=[]
    for label,key,interval in [('AUC','roc_auc','auc'),('KS','ks','ks'),('Gini','gini',None),('AP (secondary)','pr_auc','ap')]:
        line=f"- {label}: {m[key]:.6f} (CV {cv[key]['mean']:.6f} ± {cv[key]['std']:.6f})"
        if interval:
            line+=f"; 95% CI [{ci[interval][0]:.6f}, {ci[interval][1]:.6f}]"
        test_lines.append(line+'.')
    for key in ('recall','precision'):
        test_lines.append(f"- {key.capitalize()} at frozen spec95 cutoff: {p95[key]:.2%} "
                          f"(CV {p95['cv'][key]['mean']:.2%} ± {p95['cv'][key]['std']:.2%}); "
                          f"95% CI [{ci[key][0]:.2%}, {ci[key][1]:.2%}].")
    cal=['| Calibration | CV Brier ± std | CV log loss ± std | CV ECE ± std |','| --- | ---: | ---: | ---: |']
    for name in ('none','sigmoid','isotonic'):
        d=calibration['methods'][name]
        cal.append('| '+name+' | '+' | '.join(f"{d[k]['mean']:.6f} ± {d[k]['std']:.6f}" for k in ('brier','log_loss','ece'))+' |')
    sensitivity=['| FN:FP ratio | OOF-selected cutoff | OOF recall | OOF precision | OOF specificity |',
                 '| ---: | ---: | ---: | ---: | ---: |']
    for r in decision['cost_ratio_sensitivity']:
        sensitivity.append(f"| {r['fn_fp_ratio']}:1 | {r['threshold']:.6f} | {r['recall']:.2%} | {r['precision']:.2%} | {r['specificity']:.2%} |")
    gains=['| Development decile (highest PD first) | Rows | Defaults | Lift | Cumulative gain |','| ---: | ---: | ---: | ---: | ---: |']
    for r in decision['deciles']:
        gains.append(f"| {r['decile']} | {r['rows']} | {r['defaults']} | {r['lift']:.3f} | {r['cumulative_gain']:.2%} |")
    scorecard=load(root,'scorecard')
    card_values={name:{metric:estimate([r[name][metric] for r in scorecard['folds']]) for metric in ('pr_auc','roc_auc','ks')}
                 for name in ('monotonic_woe','optbinning')}
    policies=decision['suggested_policy']
    write_json(root/'suggested-policy-auc-20261203.json',dict(policy={k:policies[k] for k in ('approve_max_pd','reject_min_pd')}))
    d70=decision['precision70_development'];t70=test['precision70'];cv70=test['cv_precision70']
    seventy='No development cutoff attained 70% precision.'
    if d70:
        seventy=f"The OOF-selected 70% precision cutoff was {d70['threshold']:.6f}, supported by {d70['flagged_rows']} flagged development cases. "
        seventy+=' '.join(f"Final {k}: {t70[k]:.2%} (CV {cv70[k]['mean']:.2%} ± {cv70[k]['std']:.2%})." for k in ('recall','precision','specificity'))
        seventy+=' High precision does not establish useful coverage or a guaranteed operating point.'
    summary=f'''## AUC-first paired research — 2026-12-03

**{selection['recommendation']}**. Final weights: **{weights}**. Calibration: **{frozen['calibration']}**.
Serving API, `models/current`, policy defaults and original partitions are unchanged.
The separate local research artifact is `models/research-auc-20261203/`, ID `{test['model_version']}`.

### Discrimination first; operating metrics at common specificity

{chr(10).join(table)}

The gate is unrounded paired mean AUC gain >=0.002, wins >=4/5, and nondecreasing
mean KS, recall@spec95 and precision@spec95. AP is diagnostic, not the selection
objective. Gini = 2*AUC-1; full per-fold Gini and secondary AP are in aggregate JSON.
Std is sample std (`ddof=1`). Search and blend selection share these development
folds: these are conditional selection estimates, not unbiased nested search or
independent external confirmation. The reproduced baseline differs slightly from
the supplied historical summary; no settings or folds were changed to force it.

{chr(10).join(fixed)}

At fixed specificity, fold assessment ROC curves determine comparable attainable
operating points without splitting PD ties. Their cutoffs are not deployment
cutoffs. For final scoring, cutoffs are frozen from pooled development OOF only;
the achieved test specificity is allowed to differ. Common profit-cutoff rows use
the same theoretical economic cutoff for all candidates. Do not compare precision
or recall at separately optimized favorite cutoffs.

### Single final test: reused test, not an independent confirmation

Only the final chosen pipeline was scored, in one prediction call on {test['test_rows']:,}
rows after freezing selection. New refit used {test['fit_rows']:,} development rows;
historical serving training used 90,019. A difference from historical held-out
numbers does not isolate an algorithmic gain.

{chr(10).join(test_lines)}

Intervals use 1,000 feature-profile-group bootstrap resamples with model and
thresholds fixed. They omit search/training uncertainty. Profiles are not verified
borrower identities. Legacy 3:1 and economic-cutoff intervals are also in JSON.

{chr(10).join(held)}

{chr(10).join(recall_rows)}

{seventy}

### Profit policy and sensitivity

The illustrative net-interest/LGD break-even PD is `{policies['expected_profit_threshold']:.6f}`.
Suggested APPROVE <= `{policies['approve_max_pd']:.6f}`, REVIEW between,
REJECT >= `{policies['reject_min_pd']:.6f}`. The review buffer is an explicit
assumption, not optimized lender policy. `suggested-policy-auc-20261203.json`
uses the existing policy-file format, but no serving setting was changed.
[Assumptions, profit formula and omissions](ML_RESEARCH_PROTOCOL.md#precision-specificity-and-economics).
All sensitivity values below describe selection OOF data, not independent validation.

{chr(10).join(sensitivity)}

### Calibration and interpretability

{chr(10).join(cal)}

Calibrators fit inner three-fold OOF scores inside each outer training fold.
Selected method: **{frozen['calibration']}**, under the explicit discrimination/Brier rule.
This does not establish calibrated PD in a future lender population.

Monotonic WOE/logistic: CV AUC {card_values['monotonic_woe']['roc_auc']},
KS {card_values['monotonic_woe']['ks']}, AP {card_values['monotonic_woe']['pr_auc']}.
Independent optbinning/logistic: CV AUC {card_values['optbinning']['roc_auc']},
KS {card_values['optbinning']['ks']}, AP {card_values['optbinning']['pr_auc']}.
Different prebins, optimizer merges and smoothing produce different IV/AUC;
this is a cross-check, not an equality assertion. Both fit training folds only;
neither was scored on the final test or included in GBDT blends. The points/bin
table, intercept, per-feature/fold IV and solver statuses are in `scorecard-auc-20261203.json`.

### Development decile lift/gain

{chr(10).join(gains)}

[Protocol and reproduction](ML_RESEARCH_PROTOCOL.md). There were 12 AUC-objective
trials per family and 286 GBDT weight settings. The ten seeded startup configurations
were identical to the earlier AP investigation and reused verified cached OOFs;
AUC-dependent TPE trials were fitted anew. Earlier `*-20261203.json` AP-only
results are exploratory evidence, superseded by `*-auc-20261203.json` for selection;
they never opened the sealed test. Raw records, predictions and binaries remain
local/ignored. Optional nested stacking and SHAP API changes were omitted.
No unknown timestamps or LendingClub outcome labels were fabricated.
'''
    replace_section(Path('docs/RUN_RESULTS.md'),summary)
    card=f'''## Latest AUC-first research — 2026-12-03

**{selection['recommendation']}**. Final weights: {weights}; calibration: {frozen['calibration']}.
Raw selected CV AUC gain: {choice['mean_auc_gain']:+.6f}; {choice['fold_wins']}/5 paired fold wins.
The gate also requires nondecreasing KS and bad-class recall/precision at 95% specificity.

{chr(10).join(test_lines)}

**Reused test, not an independent confirmation.** The final refit uses all
{test['fit_rows']:,} development rows; historical serving training used 90,019.
Search and blend selection share development folds; bootstrap intervals condition
on the chosen model and thresholds. Final achieved specificity at the frozen
spec95 cutoff is {p95['specificity']:.2%} (CV {p95['cv']['specificity']['mean']:.2%} ± {p95['cv']['specificity']['std']:.2%}).

The serving model/API/policy remain unchanged. The research artifact is separate
and uses the existing manifest contract. The original serving binary remains
unavailable; its historical smoke check is not claimed to have been repeated.
The full labeled CSV was recovered and verified against both recorded hashes.
[Paired results and operating tables](RUN_RESULTS.md#auc-first-paired-research--2026-12-03).
[Protocol](ML_RESEARCH_PROTOCOL.md). Suggested profit cutoffs are illustrative;
70% precision is not guaranteed. Independent mature temporal validation remains required.
'''
    replace_section(Path('docs/MODEL_CARD.md'),card)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('reports/model-improvement'))
    a=p.parse_args();render(a.output)
