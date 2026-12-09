"""Second layer, signals 3 and 4: 'stopped giving earnings guidance' and 'interim CEO'. Development years only.

Stopped guidance (I/B/E/S company guidance, announcement dates from 1993):
  guider_prev  = the company issued at least one guidance item in the 12 months before (30 Jun t - 12m)
  guide_stop   = guider_prev AND no guidance announced in the 12 months up to 30 June t
  Only announcement dates <= 30 June t are used. Usable from 1995 (needs 2 years of history).
Interim CEO (BoardEx role histories, reliable from ~2000):
  interim_now  = an 'interim' / 'acting' CEO role started on or before 30 June t and still running on 30 June t
  interim_12m  = an interim/acting CEO role was running at any time in the 12 months up to 30 June t
  ceo_new_12m  = a (non-interim) CEO role started in the 12 months up to 30 June t
  A role that is 'still running on 30 June' is knowable on 30 June (the person is in post that day).
Links: I/B/E/S cusip and BoardEx ISIN (characters 3-10 = 8-digit cusip) -> CRSP cusip in the answer sheet.
Tested two ways, within each year: (a) the whole universe, (b) the model's top 100 picks (dev predictions).
"""
import json, numpy as np, pandas as pd

lab = pd.read_parquet('data/labels.parquet')[['permno', 'year', 'pred_date', 'cusip', 'y']]
lab = lab[lab.year.between(1995, 2014)].copy()
P = pd.read_parquet('data/dev_predictions.parquet')[['permno', 'year', 'p', 'rank']]
U = P.merge(lab, on=['permno', 'year'], how='left')           # model universe (Compustat-matched), dev years
# map cusip by permno-year via the answer sheet
print("universe rows", len(U), "with cusip", U.cusip.notna().mean().round(3))

# ---------------- guidance ----------------
g = pd.read_parquet('data/raw_guidance.parquet', columns=['ticker', 'anndats'])
g['anndats'] = pd.to_datetime(g.anndats)
ids = pd.read_parquet('data/raw_guidance_ids.parquet').dropna(subset=['cusip'])
ids['cusip'] = ids.cusip.str[:8]
ids = ids.drop_duplicates(['ticker', 'cusip'])
gc = g.merge(ids[['ticker', 'cusip']], on='ticker', how='inner')[['cusip', 'anndats']].drop_duplicates()
print("guidance items linked to a cusip:", round(len(gc) / len(g.drop_duplicates()), 3))
gc = gc.sort_values('anndats')
# per (cusip, year): count items in (t-12m, t] and (t-24m, t-12m]
rows = []
for yr in range(1995, 2015):
    t = pd.Timestamp(f'{yr}-06-30')
    last = gc[(gc.anndats > t - pd.DateOffset(years=1)) & (gc.anndats <= t)].groupby('cusip').size()
    prev = gc[(gc.anndats > t - pd.DateOffset(years=2)) & (gc.anndats <= t - pd.DateOffset(years=1))].groupby('cusip').size()
    d = pd.DataFrame({'n_last': last, 'n_prev': prev}).fillna(0).reset_index().rename(columns={'index': 'cusip'})
    d['year'] = yr
    rows.append(d)
G = pd.concat(rows)
U = U.merge(G, on=['cusip', 'year'], how='left')
U[['n_last', 'n_prev']] = U[['n_last', 'n_prev']].fillna(0)
U['guider_prev'] = (U.n_prev > 0).astype(int)
U['guider_now'] = (U.n_last > 0).astype(int)
U['guide_stop'] = ((U.n_prev > 0) & (U.n_last == 0)).astype(int)

# ---------------- BoardEx CEO roles ----------------
b = pd.read_parquet('data/raw_boardex_ceo.parquet',
                    columns=['rolename', 'datestartrole', 'dateendrole', 'companyid', 'isin', 'directorid', 'hocountryname'])
b = b[b['isin'].fillna('').str.startswith('US')].copy()
b['cusip'] = b['isin'].str[2:10]
b['start'] = pd.to_datetime(b.datestartrole, errors='coerce')
b['end'] = pd.to_datetime(b.dateendrole, errors='coerce')        # missing end = still in post at download
rn = b.rolename.str.lower()
b = b[rn.str.contains('ceo') | rn.str.contains('chief executive')]
rn = b.rolename.str.lower()
b['interim'] = rn.str.contains('interim') | rn.str.contains('acting')
b = b.dropna(subset=['start'])
print("BoardEx US CEO roles:", len(b), "interim/acting:", int(b.interim.sum()))
far = pd.Timestamp('2100-01-01')
b['end_f'] = b.end.fillna(far)
rows = []
for yr in range(1995, 2015):
    t = pd.Timestamp(f'{yr}-06-30'); t0 = t - pd.DateOffset(years=1)
    known = b[b.start <= t]                                           # only roles that had started by 30 June t
    now = known[known.interim & (known.end_f > t)].groupby('cusip').size()
    in12 = known[known.interim & (known.end_f > t0)].groupby('cusip').size()
    new12 = known[~known.interim & (known.start > t0)].groupby('cusip').size()
    anyceo = known[known.end_f > t].groupby('cusip').size()           # BoardEx covers the firm at t
    d = pd.DataFrame({'interim_now': now, 'interim_12m': in12, 'ceo_new_12m': new12, 'bx_cov': anyceo}).fillna(0)
    d = (d > 0).astype(int).reset_index().rename(columns={'index': 'cusip'}); d['year'] = yr
    rows.append(d)
B = pd.concat(rows)
U = U.merge(B, on=['cusip', 'year'], how='left')
for c in ['interim_now', 'interim_12m', 'ceo_new_12m', 'bx_cov']:
    U[c] = U[c].fillna(0).astype(int)
cov = U.groupby('year')[['guider_prev', 'bx_cov']].mean().round(3)
print("coverage by year (share of universe):\n", cov.T.to_string())


def compare(D, flag, base=None):
    """Takeover rate with vs without the flag, plus average within-year gap (removes merger-wave timing)."""
    if base is not None:
        D = D[D[base] == 1]
    by = D.groupby(['year', flag]).y.agg(['mean', 'size']).unstack()
    yrs = by['mean'].dropna()
    yrs = yrs[(by['size'][1] >= 3) & (by['size'][0] >= 3)] if 1 in by['size'] else yrs.iloc[:0]
    gap = (yrs[1] - yrs[0]) if len(yrs) else pd.Series(dtype=float)
    agg = D.groupby(flag).y.agg(['mean', 'size'])
    return dict(n_with=int(agg.loc[1, 'size']) if 1 in agg.index else 0,
                rate_with=float(agg.loc[1, 'mean']) if 1 in agg.index else None,
                n_without=int(agg.loc[0, 'size']), rate_without=float(agg.loc[0, 'mean']),
                within_year_gap=float(gap.mean()) if len(gap) else None,
                years_better=int((gap > 0).sum()), years=int(len(gap)),
                per_year_with=float(agg.loc[1, 'size'] / D.year.nunique()) if 1 in agg.index else 0)


top = U[U['rank'] <= 100]
tests = {
    # guidance: among firms that used to guide, does stopping predict a takeover?
    'guide_stop | universe, prior guiders': (U, 'guide_stop', 'guider_prev'),
    'guide_stop | top100, prior guiders': (top, 'guide_stop', 'guider_prev'),
    'guide_stop | top100, all': (top, 'guide_stop', None),
    # CEO: among BoardEx-covered firms (2000+ effectively)
    'interim_now | universe, BoardEx covered': (U, 'interim_now', 'bx_cov'),
    'interim_12m | universe, BoardEx covered': (U, 'interim_12m', 'bx_cov'),
    'ceo_new_12m | universe, BoardEx covered': (U, 'ceo_new_12m', 'bx_cov'),
    'interim_now | top100, all': (top, 'interim_now', None),
    'interim_12m | top100, all': (top, 'interim_12m', None),
    'ceo_new_12m | top100, all': (top, 'ceo_new_12m', None),
}
res = {}
for name, (D, f, base) in tests.items():
    r = compare(D, f, base); res[name] = r
    print(f"{name:42s} with n={r['n_with']:6d} ({r['per_year_with']:6.1f}/yr) rate={r['rate_with'] or 0:.3f} | without "
          f"rate={r['rate_without']:.3f} | within-yr gap={r['within_year_gap'] or 0:+.3f} better {r['years_better']}/{r['years']}")

# split periods for robustness (guidance)
for per, (a, z) in {'1995-2004': (1995, 2004), '2005-2014': (2005, 2014)}.items():
    for name, (D, f, base) in [('guide_stop | universe', (U, 'guide_stop', 'guider_prev')),
                               ('interim_12m | universe', (U, 'interim_12m', 'bx_cov'))]:
        r = compare(D[D.year.between(a, z)], f, base); res[f'{name} {per}'] = r
        print(f"  {name} {per}: with {r['rate_with'] or 0:.3f} (n={r['n_with']}) vs {r['rate_without']:.3f}, gap {r['within_year_gap'] or 0:+.3f}, better {r['years_better']}/{r['years']}")

U[['permno', 'year', 'guider_prev', 'guider_now', 'guide_stop', 'interim_now', 'interim_12m', 'ceo_new_12m', 'bx_cov']] \
    .to_parquet('data/info_signals_dev.parquet', index=False)
json.dump(dict(tests=res, coverage=cov.reset_index().to_dict(orient='records')),
          open('data/layer_guidance_ceo.json', 'w'), indent=1, default=float)
