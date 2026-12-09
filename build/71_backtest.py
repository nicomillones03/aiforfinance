"""Backtest of the frozen model, following the rules fixed beforehand in data/backtest_plan.json.

Portfolios formed each 30 June from data/predictions_all.parquet; monthly returns from data/raw_returns.parquet.
Outputs data/backtest_monthly.parquet (monthly returns per portfolio) and data/backtest_summary.json.
"""
import json, numpy as np, pandas as pd

PLAN = json.load(open('data/backtest_plan.json'))
P = pd.read_parquet('data/predictions_all.parquet')
R = pd.read_parquet('data/raw_returns.parquet')
R['m'] = R.mthcaldt.dt.to_period('M')
R['mthret'] = pd.to_numeric(R.mthret, errors='coerce')
R = R.drop_duplicates(['permno', 'm'])
dl = pd.read_parquet('data/raw_delistings_all.parquet')[['permno', 'delistingdt', 'delactiontype']]
dl['m'] = dl.delistingdt.dt.to_period('M')
R = R.merge(dl[['permno', 'm', 'delactiontype']], on=['permno', 'm'], how='left')
R['delactiontype'] = R.delactiontype.astype(object).fillna('')
miss = R.mthret.isna()
R.loc[miss, 'mthret'] = np.where(R.loc[miss, 'delactiontype'] == 'MER', 0.0, np.where(R.loc[miss, 'delactiontype'] != '', -0.30, np.nan))
print('missing returns filled: merger', int((miss & (R.delactiontype == 'MER')).sum()), 'other delisting', int((miss & ~R.delactiontype.isin(['', 'MER'])).sum()))
R = R.dropna(subset=['mthret'])
RET = R.set_index(['m', 'permno']).mthret
mkt = pd.read_parquet('data/raw_market.parquet'); mkt['m'] = mkt.mthcaldt.dt.to_period('M')
ff = pd.read_parquet('data/raw_ff.parquet'); ff['m'] = ff.date.dt.to_period('M')
FF = ff.set_index('m')[['mktrf', 'smb', 'hml', 'umd', 'rf']].astype(float)
MKT = mkt.set_index('m').vwretd.astype(float)


def cost_rate(mcap_musd):
    return np.where(mcap_musd < 100, 0.01, np.where(mcap_musd < 1000, 0.005, 0.002))


def holding_year(w, year):
    """Buy-and-hold for Jul year .. Jun year+1. w: Series permno -> starting weight. Returns monthly returns and end weights."""
    months = pd.period_range(f'{year}-07', f'{year + 1}-06', freq='M')
    v = w.copy().astype(float); out = []
    for m in months:
        r = RET.get(m)
        r = r.reindex(v.index) if r is not None else pd.Series(np.nan, index=v.index)
        alive = r.notna() & (v > 0)
        if alive.sum() == 0:
            out.append(np.nan); continue
        vv = v[alive]; port = float((vv * r[alive]).sum() / vv.sum())
        out.append(port)
        # stocks with no return this month have left: their value is reinvested pro rata (drop them)
        v = (vv * (1 + r[alive]))
    return pd.Series(out, index=months), v / v.sum()


def portfolio_weights(year, kind):
    d = P[P.year == year]
    if kind == 'top100': s = d[d['rank'] <= 100]
    elif kind == 'top50': s = d[d['rank'] <= 50]
    elif kind == 'layer': s = d[d.layer == 1]
    elif kind == 'universe_ew': s = d
    else: raise ValueError(kind)
    return pd.Series(1 / len(s), index=s.permno.values), d.set_index('permno').mktcap_musd


def size_matched_weights(year, pick_kind):
    d = P[P.year == year].copy()
    d['q'] = pd.qcut(d.mktcap_musd.rank(method='first'), 5, labels=False)
    picks, _ = portfolio_weights(year, pick_kind)
    share = d.set_index('permno').loc[picks.index, 'q'].value_counts(normalize=True)
    n_q = d.q.value_counts()
    w = d.q.map(lambda q: share.get(q, 0) / n_q[q])
    return pd.Series(w.values, index=d.permno.values), d.set_index('permno').mktcap_musd


def run(kind, cost_mult=1.0, matched_to=None):
    rets, turns, prev = [], [], pd.Series(dtype=float)
    for year in range(1995, 2024):
        w, mcap = size_matched_weights(year, matched_to) if kind == 'size_matched' else portfolio_weights(year, kind)
        w = w[w > 0]
        allp = w.index.union(prev.index)
        trade = (w.reindex(allp, fill_value=0) - prev.reindex(allp, fill_value=0)).abs()
        c = cost_rate(mcap.reindex(allp).fillna(100).values)
        cost = float((trade.values * c).sum()) * cost_mult
        turns.append(float(trade.sum() / 2) if len(prev) else 1.0)
        r, prev = holding_year(w, year)
        r.iloc[0] = (1 + r.iloc[0]) * (1 - cost) - 1           # pay the trading cost at formation
        rets.append(r)
    return pd.concat(rets), float(np.mean(turns))


def nw_alpha(y, X, lags=3):
    X = np.column_stack([np.ones(len(X)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    n = len(y); XtX_inv = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, lags + 1):
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None]); S += (1 - l / (lags + 1)) * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b[0], b[0] / np.sqrt(V[0, 0]), b[1:]


def stats(r, rf, bench=None):
    r = r.dropna(); rf = rf.reindex(r.index)
    wealth = (1 + r).cumprod(); dd = (wealth / wealth.cummax() - 1).min()
    ex = r - rf
    out = dict(ann_return=float(wealth.iloc[-1] ** (12 / len(r)) - 1), ann_vol=float(r.std() * np.sqrt(12)),
               sharpe=float(ex.mean() / ex.std() * np.sqrt(12)), max_drawdown=float(dd), months=len(r))
    f = FF.set_axis(FF.index.to_timestamp()).reindex(r.index)
    a, t, betas = nw_alpha(ex.values, f[['mktrf', 'smb', 'hml', 'umd']].values)
    out.update(alpha_4f_ann=float(a * 12), alpha_t=float(t), beta_mkt=float(betas[0]), beta_smb=float(betas[1]),
               beta_hml=float(betas[2]), beta_umd=float(betas[3]))
    if bench is not None:
        d = (r - bench.reindex(r.index)).dropna()
        out.update(excess_vs_bench_ann=float(d.mean() * 12), tracking_error=float(d.std() * np.sqrt(12)),
                   info_ratio=float(d.mean() / d.std() * np.sqrt(12)))
    return out


series, turnover = {}, {}
for k in ['top100', 'top50', 'layer', 'universe_ew']:
    series[k], turnover[k] = run(k)
    series[k + '_2xcost'], _ = run(k, cost_mult=2)
    series[k + '_gross'], _ = run(k, cost_mult=0)
    print(k, 'done', flush=True)
for k in ['top100', 'top50', 'layer']:
    series[f'size_matched_{k}'], turnover[f'size_matched_{k}'] = run('size_matched', matched_to=k)
series['market'] = MKT.reindex(series['top100'].index)
M = pd.DataFrame(series); M.index = M.index.to_timestamp()
rf = FF.rf.copy(); rf.index = rf.index.to_timestamp()
M.to_parquet('data/backtest_monthly.parquet')

periods = {'development 1995-2014': ('1995-07', '2015-06'), 'exam 2015-2023': ('2015-07', '2024-06'), 'full 1995-2023': ('1995-07', '2024-06')}
summary = {}
for pname, (a, z) in periods.items():
    S = M.loc[a:z]; summary[pname] = {}
    for k in M.columns:
        bench = S['size_matched_' + k.split('_')[0]] if k.split('_')[0] in ('top100', 'top50', 'layer') and not k.startswith('size') else None
        summary[pname][k] = stats(S[k], rf, bench)
    # hit rate and yearly returns
    y0, y1 = int(a[:4]), int(z[:4]) - 1
    d = P[P.year.between(y0, y1)]
    summary[pname]['hit_rates'] = dict(top100=float(d[d['rank'] <= 100].y.mean()), top50=float(d[d['rank'] <= 50].y.mean()),
                                       layer=float(d[d.layer == 1].y.mean()), universe=float(d.y.mean()))
yr = M.copy(); yr['hold_year'] = [t.year if t.month >= 7 else t.year - 1 for t in yr.index]
yearly = yr.groupby('hold_year')[['top100', 'top50', 'layer', 'universe_ew', 'size_matched_top100', 'market']].apply(lambda g: (1 + g).prod() - 1)
summary['turnover'] = turnover
summary['yearly'] = yearly.round(4).reset_index().to_dict(orient='records')
summary['plan_written_at'] = PLAN['written_at']
json.dump(summary, open('data/backtest_summary.json', 'w'), indent=1, default=float)

cols = ['ann_return', 'ann_vol', 'sharpe', 'max_drawdown', 'alpha_4f_ann', 'alpha_t', 'excess_vs_bench_ann', 'info_ratio']
for pname in periods:
    print('\n==', pname, '== hit rates', {k: round(v, 3) for k, v in summary[pname]['hit_rates'].items()})
    T = pd.DataFrame({k: v for k, v in summary[pname].items() if k != 'hit_rates'}).T
    print(T.reindex(columns=cols).round(3).to_string())
print('\nturnover', {k: round(v, 2) for k, v in turnover.items()})
print(yearly.round(3).to_string())
