"""Export the prepared dataset used by the capstone notebook (capstone/data/). Built from the WRDS pipeline (src/10-71).

panel.parquet    one row per company per year (30 June 1985-2023): answer (y), the 15 model clues (raw values),
                 the date each accounting input became public, market cap, industry, second-layer inputs.
returns.parquet  monthly stock returns Jul 1995 - Jun 2024 for every company in the panel (takeover payment included
                 in the final month).
factors.parquet  monthly Fama-French factors + momentum + T-bill rate and the CRSP value-weighted market return.
"""
import os, numpy as np, pandas as pd

os.makedirs('capstone/data', exist_ok=True)
c = pd.read_parquet('data/clues_b.parquet')
CLUES = ['roa', 'roic', 'ind_adj_ret', 'mb', 'tobin_q', 'ebitda_ev', 'sales_growth', 'cash_assets', 'leverage',
         'log_mktcap', 'log_assets', 'ind_deals_12m', 'ppe_assets', 'mismatch', 'rd_assets']
keep = ['permno', 'year', 'pred_date', 'y', 'mktcap_musd', 'acct_public_date', 'rd_public_date'] + CLUES
panel = c[keep].copy()
for col in ['mktcap_musd'] + CLUES:
    panel[col] = pd.to_numeric(panel[col], errors='coerce').astype('float64')
panel['y'] = panel.y.astype(int); panel['permno'] = panel.permno.astype(int); panel['year'] = panel.year.astype(int)

pa = pd.read_parquet('data/predictions_all.parquet')[['permno', 'year', 'sic4', 'rival_n']]
lab = pd.read_parquet('data/labels.parquet')[['permno', 'year', 'siccd', 'ann_date', 'delistingdt']]
lab['sic4'] = pd.to_numeric(lab.siccd, errors='coerce')
panel = panel.merge(lab[['permno', 'year', 'sic4']], on=['permno', 'year'], how='left')
panel = panel.merge(pa[['permno', 'year', 'rival_n']], on=['permno', 'year'], how='left')
# delisted for distress within 12 months (outcome used only to evaluate the failure screen)
dl = pd.read_parquet('data/raw_delistings_all.parquet')
DISTRESS = {'BKPY', 'INSC', 'DELQ', 'LP', 'INSF', 'CORQ', 'FING', 'EQRQ', 'MVOT', 'MTMK', 'SHLD', 'LIQ', 'VCL'}
f = dl[(dl.delactiontype != 'MER') & dl.delreasontype.isin(DISTRESS)][['permno', 'delistingdt']].drop_duplicates('permno')
panel = panel.merge(f.rename(columns={'delistingdt': 'fail_dt'}), on='permno', how='left')
panel['failed_12m'] = ((panel.fail_dt > panel.pred_date) & (panel.fail_dt <= panel.pred_date + pd.DateOffset(years=1))).astype(int)
panel = panel.drop(columns='fail_dt')
info = pd.read_parquet('data/info_signals_dev.parquet')[['permno', 'year', 'guider_prev', 'guide_stop', 'bx_cov', 'interim_12m']]
panel = panel.merge(info, on=['permno', 'year'], how='left')
panel['sic4'] = panel.sic4.astype('float64'); panel['rival_n'] = panel.rival_n.astype('float64')
panel = panel.reset_index(drop=True)   # keep the original row order (tree fitting is order-sensitive at the last decimal)
panel.to_parquet('capstone/data/panel.parquet', index=False)

R = pd.read_parquet('data/raw_returns.parquet')
R['mthret'] = pd.to_numeric(R.mthret, errors='coerce').astype('float64')
R = R[R.permno.isin(panel.permno.unique()) & (R.mthcaldt >= '1995-07-01') & (R.mthcaldt <= '2024-06-30')]
R = R.dropna(subset=['mthret']).drop_duplicates(['permno', 'mthcaldt'])
R['month'] = R.mthcaldt.dt.to_period('M').dt.to_timestamp()
R[['permno', 'month', 'mthret']].rename(columns={'mthret': 'ret'}).to_parquet('capstone/data/returns.parquet', index=False)

ff = pd.read_parquet('data/raw_ff.parquet'); ff['month'] = ff.date.dt.to_period('M').dt.to_timestamp()
mk = pd.read_parquet('data/raw_market.parquet'); mk['month'] = mk.mthcaldt.dt.to_period('M').dt.to_timestamp()
F = ff[['month', 'mktrf', 'smb', 'hml', 'umd', 'rf']].merge(mk[['month', 'vwretd']], on='month')
F[[c for c in F.columns if c != 'month']] = F[[c for c in F.columns if c != 'month']].astype('float64')
F.to_parquet('capstone/data/factors.parquet', index=False)
for n in ['panel', 'returns', 'factors']:
    d = pd.read_parquet(f'capstone/data/{n}.parquet')
    print(n, d.shape, round(os.path.getsize(f'capstone/data/{n}.parquet') / 1e6, 1), 'MB')
