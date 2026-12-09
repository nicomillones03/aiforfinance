"""Download raw data for the 'stopped giving guidance' and 'interim CEO' signals."""
import os, wrds
db = wrds.Connection(wrds_username=open(os.path.expanduser("~/.pgpass")).read().strip().split(":")[3])
def cols(s, t): return db.raw_sql(f"select column_name from information_schema.columns where table_schema='{s}' and table_name='{t}'").column_name.tolist()
print("guidance cols:", cols('ibes', 'det_guidance'), flush=True)
print("boardex emp cols:", cols('boardex', 'na_wrds_dir_profile_emp'), flush=True)
g = db.raw_sql("select * from ibes.det_guidance where anndats >= '1993-01-01' and usfirm = 1", date_cols=['anndats'])
print("guidance rows", len(g), flush=True); g.to_parquet('data/raw_guidance.parquet', index=False)
gid = db.raw_sql("select distinct ticker, cusip, cname from ibes.id_guidance")
gid.to_parquet('data/raw_guidance_ids.parquet', index=False)
e = db.raw_sql("""select * from boardex.na_wrds_dir_profile_emp
                  where (rolename ilike '%%CEO%%' or rolename ilike '%%chief executive%%')""")
print("CEO role rows", len(e), flush=True); e.to_parquet('data/raw_boardex_ceo.parquet', index=False)
db.close(); print("saved")
