"""Download what the backtest needs (run in your own terminal if the saved WRDS login has expired):
    cd ~/ma_predict && .venv/bin/python src/64_pull_returns.py
- Monthly returns of every common stock, Jul 1995 - Dec 2024 (CRSP v2: the final month's return already includes
  the delisting payment, e.g. the cash paid in a takeover).
- CRSP value-weighted and equal-weighted market returns (crsp.msi).
- Fama-French 3 factors + momentum + risk-free rate (monthly) for risk-adjusted returns.
"""
import os, wrds

db = wrds.Connection(wrds_username=open(os.path.expanduser("~/.pgpass")).read().strip().split(":")[3])
print("connected", flush=True)
ret = db.raw_sql("""
    select permno, mthcaldt, mthret, mthcap, mthprc
    from crsp.msf_v2
    where mthcaldt between '1995-06-01' and '2024-12-31'
      and sharetype='NS' and securitytype='EQTY' and securitysubtype='COM' and usincflg='Y'
      and issuertype in ('ACOR','CORP') and primaryexch in ('N','A','Q')
""", date_cols=['mthcaldt'])
print("stock-months", len(ret), flush=True)
mkt = db.raw_sql("select date as mthcaldt, vwretd, ewretd from crsp.msi where date between '1995-06-01' and '2024-12-31'",
                 date_cols=['mthcaldt'])
print("market months", len(mkt), flush=True)
ff = db.raw_sql("select date, mktrf, smb, hml, umd, rf from ff.factors_monthly where date between '1995-06-01' and '2024-12-31'",
                date_cols=['date'])
print("factor months", len(ff), flush=True)
db.close()
ret.to_parquet('data/raw_returns.parquet', index=False)
mkt.to_parquet('data/raw_market.parquet', index=False)
ff.to_parquet('data/raw_ff.parquet', index=False)
print("saved. You can close this terminal.")
