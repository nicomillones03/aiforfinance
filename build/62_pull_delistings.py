"""Download all CRSP delisting reasons + last known industry per stock. Run in your own terminal and approve Duo:
    cd ~/ma_predict && .venv/bin/python src/62_pull_delistings.py
"""
import wrds
import os
db = wrds.Connection(wrds_username=open(os.path.expanduser("~/.pgpass")).read().strip().split(":")[3])
dl = db.raw_sql("select permno, delistingdt, delactiontype, delreasontype from crsp.stkdelists", date_cols=['delistingdt'])
sic = db.raw_sql("select distinct on (permno) permno, siccd from crsp.msf_v2 where siccd is not null order by permno, mthcaldt desc")
db.close()
dl.to_parquet('data/raw_delistings_all.parquet', index=False); sic.to_parquet('data/raw_last_sic.parquet', index=False)
print("saved", len(dl), "delistings and", len(sic), "industry codes. You can close this terminal.")
