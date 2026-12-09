"""Download raw data for the Group B clues (CEO age/tenure, R&D). Run in your own terminal:
    cd ~/ma_predict && .venv/bin/python src/25_pull_groupB.py
Approve the Duo push if asked. Saves data/raw_ceo.parquet, data/raw_funda_dates.parquet, data/raw_rd.parquet.
"""
import os, wrds

db = wrds.Connection(wrds_username=open(os.path.expanduser("~/.pgpass")).read().strip().split(":")[3])
print("connected", flush=True)
ceo = db.raw_sql("""
    select gvkey, year, execid, ceoann, age, becameceo, leftofc
    from execcomp.anncomp where ceoann = 'CEO'
""", date_cols=['becameceo', 'leftofc'])
print("CEO rows", len(ceo), flush=True)
fy = db.raw_sql("""
    select gvkey, fyear, datadate from comp.funda
    where indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C' and fyear >= 1990
""", date_cols=['datadate'])
print("fiscal-year dates", len(fy), flush=True)
rd = db.raw_sql("""
    select gvkey, datadate, rdq, xrdq from comp.fundq
    where indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C'
      and datadate between '1981-01-01' and '2023-06-30'
""", date_cols=['datadate', 'rdq'])
print("R&D rows", len(rd), flush=True)
db.close()
os.makedirs('data', exist_ok=True)
ceo.to_parquet('data/raw_ceo.parquet', index=False)
fy.to_parquet('data/raw_funda_dates.parquet', index=False)
rd.to_parquet('data/raw_rd.parquet', index=False)
print("saved. You can close this terminal.")
