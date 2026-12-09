"""Second layer: 'rival just bought' and 'failure screen', tested on the model's top 100 per year, 1995-2014 only.

Rival just bought (leak-safe version): a company in the same 4-digit (or 3-digit) industry whose takeover
  CLOSED (stock delisted by merger) in the 12 / 6 months up to 30 June. Closing dates are actual, not estimated.
Rival deal pending (uses our estimated announcement dates -> small leak risk, shown separately):
  a same-industry company with an announced-but-not-closed takeover on 30 June.
Failure screen (all from data public on 30 June, already in the clues):
  money-losing AND cash runway < 4 quarters (cash / quarterly loss), or very small (< $50m) and losing money.
Outcomes within 12 months after 30 June: bought (y) and failed (delisted for distress: bankruptcy, liquidation,
  delinquent filings, insufficient capital, low price/market value, etc.).
"""
import os, json, numpy as np, pandas as pd, wrds

P = pd.read_parquet('data/dev_predictions.parquet')
top = P[P['rank'] <= 100].copy()
lab = pd.read_parquet('data/labels.parquet')
clu = pd.read_parquet('data/clues_b.parquet')[['permno', 'year', 'roa', 'cash_assets', 'mktcap_musd', 'leverage']]

HAVE_DL = os.path.exists('data/raw_delistings_all.parquet')
if HAVE_DL:
    dl = pd.read_parquet('data/raw_delistings_all.parquet'); sic = pd.read_parquet('data/raw_last_sic.parquet')
else:   # rival-only mode: merger targets and their industry from the answer sheet
    last = lab.sort_values('year').drop_duplicates('permno', keep='last')
    dl = lab.dropna(subset=['delistingdt'])[['permno', 'delistingdt']].drop_duplicates('permno').assign(delactiontype='MER', delreasontype='UNAV')
    sic = last[['permno', 'siccd']]
DISTRESS = {'BKPY', 'INSC', 'DELQ', 'LP', 'INSF', 'CORQ', 'FING', 'EQRQ', 'MVOT', 'MTMK', 'SHLD', 'LIQ', 'VCL'}
print("delisting reasons among non-merger delistings:", dl[dl.delactiontype != 'MER'].delreasontype.value_counts().head(15).to_dict())

# ----- outcome: failed within 12 months -----
fail = dl[(dl.delactiontype != 'MER') & dl.delreasontype.isin(DISTRESS)][['permno', 'delistingdt']].rename(columns={'delistingdt': 'fail_dt'})
top = top.merge(fail, on='permno', how='left')
top['failed'] = ((top.fail_dt > top.pred_date) & (top.fail_dt <= top.pred_date + pd.DateOffset(years=1))).astype(int)
top = top.drop(columns='fail_dt').drop_duplicates(['permno', 'year'])

# ----- rival signals -----
# industry for each stock at each June (from the answer sheet), and closed / pending deals with the target's industry
ind_now = lab[['permno', 'year', 'siccd']].copy()
deals = dl[dl.delactiontype == 'MER'][['permno', 'delistingdt']].merge(sic, on='permno', how='left')
ann = lab.dropna(subset=['ann_date'])[['permno', 'ann_date']].drop_duplicates('permno')
deals = deals.merge(ann, on='permno', how='left')
deals['sic4'] = pd.to_numeric(deals.siccd, errors='coerce'); deals['sic3'] = deals.sic4 // 10
top = top.merge(ind_now, on=['permno', 'year'], how='left')
top['sic4'] = pd.to_numeric(top.siccd, errors='coerce'); top['sic3'] = top.sic4 // 10


def count(row_t, row_sic, level, months, kind):
    d = deals[deals[level] == row_sic]
    if kind == 'closed':
        return int(((d.delistingdt > row_t - pd.DateOffset(months=months)) & (d.delistingdt <= row_t)).sum())
    return int(((d.ann_date <= row_t) & (d.delistingdt > row_t)).sum())        # pending


for level in ['sic4', 'sic3']:
    for months in [6, 12]:
        top[f'rival_closed_{level}_{months}m'] = [count(t, s, level, months, 'closed') if pd.notna(s) else 0
                                                  for t, s in zip(top.pred_date, top[level])]
    top[f'rival_pending_{level}'] = [count(t, s, level, 0, 'pending') if pd.notna(s) else 0 for t, s in zip(top.pred_date, top[level])]
# the stock itself must not count as its own rival (it is alive at t, so it can't be closed; pending firms were removed)

# ----- failure screen -----
top = top.merge(clu, on=['permno', 'year'], how='left', suffixes=('', '_c'))
for c in ['roa', 'cash_assets', 'mktcap_musd', 'leverage']:
    top[c] = pd.to_numeric(top[c], errors='coerce').astype(float)
roa, cash = top.roa, top.cash_assets
runway_q = np.where(roa < 0, 4 * cash / (-roa), np.inf)        # quarters of cash at the current loss rate
top['runway_q'] = runway_q
top['fail_flag'] = (((roa < 0) & (runway_q < 4)) | ((top.mktcap_musd < 50) & (roa < 0))).astype(int)


def compare(flag):
    g = top.groupby(top[flag] > 0)
    d = g.agg(n=('y', 'size'), bought=('y', 'mean'), failed=('failed', 'mean'))
    # within-year difference (removes merger-wave timing)
    by = top.groupby(['year', top[flag] > 0]).y.mean().unstack()
    diff = (by[True] - by[False]).dropna() if True in by and False in by else pd.Series(dtype=float)
    return dict(with_signal=dict(n=int(d.loc[True, 'n']) if True in d.index else 0,
                                 bought=float(d.loc[True, 'bought']) if True in d.index else None,
                                 failed=float(d.loc[True, 'failed']) if True in d.index else None),
                without=dict(n=int(d.loc[False, 'n']), bought=float(d.loc[False, 'bought']), failed=float(d.loc[False, 'failed'])),
                within_year_gap=float(diff.mean()) if len(diff) else None, years_signal_better=int((diff > 0).sum()), years=int(len(diff)))


sigs = [c for c in top.columns if c.startswith('rival_')] + ['fail_flag']
res = {s: compare(s) for s in sigs}
for s, r in res.items():
    w, o = r['with_signal'], r['without']
    print(f"{s:26s} with: n={w['n']:5d} bought={w['bought'] or 0:.3f} failed={w['failed'] or 0:.3f} | without: n={o['n']:5d} "
          f"bought={o['bought']:.3f} failed={o['failed']:.3f} | within-year gap={r['within_year_gap'] or 0:+.3f} "
          f"better in {r['years_signal_better']}/{r['years']} yrs")

# combined layer: drop failure-flagged, keep those with a closed rival deal (4-digit, 12m)
keep_nf = top[top.fail_flag == 0]
comb = keep_nf[keep_nf['rival_closed_sic4_12m'] > 0]
summary = dict(top100=dict(n_per_year=100, bought=top.y.mean(), failed=top.failed.mean()),
               after_fail_screen=dict(n_per_year=len(keep_nf) / 20, bought=keep_nf.y.mean(), failed=keep_nf.failed.mean()),
               fail_screen_plus_rival=dict(n_per_year=len(comb) / 20, bought=comb.y.mean(), failed=comb.failed.mean(),
                                           zero_years=int((comb.groupby('year').y.sum().reindex(range(1995, 2015), fill_value=0) == 0).sum())))
print(json.dumps(summary, indent=1, default=float))
top.to_parquet('data/top100_dev_signals.parquet', index=False)
json.dump(dict(signals=res, summary=summary), open('data/layer_signals.json', 'w'), indent=1, default=float)
