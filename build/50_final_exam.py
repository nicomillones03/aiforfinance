"""Step 5: the final exam on the locked years 2015-2023. Run once.

Frozen model (written to data/frozen_model.json before any exam result is computed):
  clues: Group A (13 ranked within year) + Palepu mismatch + R&D/assets (ranked within year)
  HistGradientBoosting: lr 0.05, 150 trees, 31 leaves, min 1,000 per leaf, L2 1.0
Each exam year T: train on all years <= T-1 (answers known by 30 June T), predict year T.
Compared with: simple logistic model (step 4a inputs), industry clue alone, chance.
Also: placebo (answers shuffled in training years, x3) and calibration (predicted vs actual).
"""
import os, sys, json, datetime
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from framework import _check_fold, LOCKBOX_YEARS, FIRST_YEAR, LAST_YEAR

A = ['roa', 'roic', 'ind_adj_ret', 'mb', 'tobin_q', 'ebitda_ev', 'sales_growth', 'cash_assets',
     'leverage', 'log_mktcap', 'log_assets', 'ind_deals_12m', 'ppe_assets']
FROZEN = dict(clues=A + ['mismatch', 'rd_assets'],
              params=dict(learning_rate=0.05, max_iter=150, max_leaf_nodes=31, min_samples_leaf=1000,
                          l2_regularization=1.0, random_state=0),
              exam_years=[LOCKBOX_YEARS.start, LOCKBOX_YEARS.stop - 1],
              frozen_at=datetime.datetime.now().isoformat(timespec='seconds'))
json.dump(FROZEN, open('data/frozen_model.json', 'w'), indent=1)
print("frozen:", FROZEN)

df = pd.read_parquet('data/clues_b.parquet')
df = df[df.year.between(FIRST_YEAR, LAST_YEAR)].reset_index(drop=True)
for c in ['rd_assets']: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
y = df.y.values
X = pd.DataFrame({c: df.groupby('year')[c].rank(pct=True) for c in A + ['rd_assets']})
X['mismatch'] = df.mismatch
XL = X[A].fillna(0.5).copy(); XL['mismatch'] = df.mismatch.fillna(0)
XL['miss_accounts'] = df.roa.isna().astype(int); XL['miss_return'] = df.ind_adj_ret.isna().astype(int)
XL['miss_valuation'] = df.mb.isna().astype(int)
cols = FROZEN['clues']
make = lambda: HistGradientBoostingClassifier(**FROZEN['params'])


def score(p, te):
    d = pd.DataFrame({'s': p, 'y': y[te]})
    return dict(hits100=int(d.nlargest(100, 's').y.sum()), chance100=100 * d.y.mean(),
                top10=d.nlargest(len(d) // 10, 's').y.mean(), base=d.y.mean(), auc=roc_auc_score(d.y, d.s), n=len(d))


rows, preds = [], []
rng = np.random.default_rng(2024)
placebo = {s: [] for s in range(3)}
for T in range(LOCKBOX_YEARS.start, LOCKBOX_YEARS.stop):
    tr, te = df.index[df.year <= T - 1], df.index[df.year == T]
    _check_fold(df, tr, te)
    m = make().fit(X.loc[tr, cols], y[tr]); p = m.predict_proba(X.loc[te, cols])[:, 1]
    pl = LogisticRegression(max_iter=2000).fit(XL.loc[tr], y[tr]).predict_proba(XL.loc[te])[:, 1]
    pi = X.loc[te, 'ind_deals_12m'].fillna(0).values + 1e-9 * rng.random(len(te))
    rows.append(dict(year=T, **{f'ml_{k}': v for k, v in score(p, te).items()},
                     **{f'simple_{k}': v for k, v in score(pl, te).items() if k in ('hits100', 'top10', 'auc')},
                     **{f'ind_{k}': v for k, v in score(pi, te).items() if k in ('hits100', 'top10', 'auc')}))
    preds.append(pd.DataFrame({'year': T, 'p': p, 'y': y[te]}))
    for s in placebo:
        ys = df.loc[tr].groupby('year').y.transform(lambda v: pd.Series(rng.permutation(v.values), index=v.index)).values
        pp = make().fit(X.loc[tr, cols], ys).predict_proba(X.loc[te, cols])[:, 1]
        placebo[s].append(score(pp, te))
    print(rows[-1]['year'], 'ML hits', rows[-1]['ml_hits100'], 'chance', round(rows[-1]['ml_chance100'], 1), flush=True)

R = pd.DataFrame(rows); P = pd.concat(preds)
# significance: total hits in 900 picks vs chance (binomial), and paired t-test across years
tot_hits, tot_exp = R.ml_hits100.sum(), R.ml_chance100.sum()
binom_p = stats.binomtest(int(tot_hits), 100 * len(R), tot_exp / (100 * len(R)), alternative='greater').pvalue
t_ml = stats.ttest_1samp(R.ml_hits100 - R.ml_chance100, 0, alternative='greater').pvalue
t_vs_simple = stats.ttest_rel(R.ml_hits100, R.simple_hits100, alternative='greater').pvalue
# calibration: deciles of predicted chance
P['dec'] = pd.qcut(P.p, 10, labels=False)
cal = P.groupby('dec').agg(pred=('p', 'mean'), actual=('y', 'mean'), n=('y', 'size')).round(4)
top = P.groupby('year', group_keys=False).apply(lambda d: d.nlargest(100, 'p'))
pl_summary = [dict(hits100=np.mean([r['hits100'] for r in v]), auc=np.mean([r['auc'] for r in v])) for v in placebo.values()]

out = dict(frozen=FROZEN,
           summary=dict(ml_hits100=R.ml_hits100.mean(), simple_hits100=R.simple_hits100.mean(), ind_hits100=R.ind_hits100.mean(),
                        chance100=R.ml_chance100.mean(), ml_top10=R.ml_top10.mean(), simple_top10=R.simple_top10.mean(),
                        ind_top10=R.ind_top10.mean(), base=R.ml_base.mean(), ml_auc=R.ml_auc.mean(), simple_auc=R.simple_auc.mean(),
                        ind_auc=R.ind_auc.mean(), years_ml_beat_chance=int((R.ml_hits100 > R.ml_chance100).sum()),
                        years_ml_beat_simple=int((R.ml_hits100 > R.simple_hits100).sum()), n_years=len(R),
                        total_hits=int(tot_hits), total_expected=round(tot_exp, 1), binom_p=binom_p, t_p_vs_chance=t_ml,
                        t_p_vs_simple=t_vs_simple, top100_pred_mean=top.p.mean(), top100_actual=top.y.mean(),
                        mean_pred=P.p.mean(), mean_actual=P.y.mean()),
           by_year=R.round(4).to_dict(orient='records'), calibration=cal.reset_index().to_dict(orient='records'),
           placebo=pl_summary)
json.dump(out, open('data/final_exam.json', 'w'), indent=1, default=float)
print(json.dumps(out['summary'], indent=1, default=float))
print(cal.to_string()); print("placebo:", pl_summary)
print(R[['year', 'ml_hits100', 'simple_hits100', 'ind_hits100', 'ml_chance100', 'ml_auc', 'simple_auc']].round(3).to_string(index=False))
