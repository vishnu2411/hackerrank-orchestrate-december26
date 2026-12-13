import sys, json, sqlite3, hashlib, glob, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.data import DataStore, DATASET_DIR
before = {p: hashlib.md5(open(p,'rb').read()).hexdigest() for p in glob.glob(str(DATASET_DIR/'*.sqlite'))}
ds = DataStore()
print(json.dumps(ds.inventory(), indent=1))
# cross-db join without qualifiers
print(ds.query("""SELECT d.delivery_id, a.brand, s.case_id, s.eligible, o.event, o.count, sr.metric, sr.numerator, sr.denominator
 FROM delivery_report d JOIN ads a USING(ad_id) JOIN case_scopes s USING(scope_id)
 JOIN outcome_reports o USING(delivery_id) LEFT JOIN secondary_reports sr USING(delivery_id)
 WHERE d.delivery_id='delivery_01' AND o.stage='outcome'"""))
print(ds.query("SELECT * FROM ad_limits JOIN delivery_report USING(scope_id, ad_id) LIMIT 1"))
print("briefs map to ads campaigns:", set(ds.briefs) >= {r['campaign_id'] for r in ds.query("SELECT DISTINCT campaign_id FROM ads")})
print("requests' campaigns have briefs:", all(r['campaign_id'] in ds.briefs for r in ds.requests+ds.sample_requests))
for stmt in ["DELETE FROM ads", "CREATE TABLE x(a)", "INSERT INTO ads.ads(ad_id,campaign_id,ad_source,brand) VALUES('x','y','peer','z')"]:
    try: ds.conn.execute(stmt); print("WRITE ALLOWED!", stmt)
    except sqlite3.Error as e: print("blocked:", stmt.split()[0], "-", e)
ds.close()
after = {p: hashlib.md5(open(p,'rb').read()).hexdigest() for p in before}
print("source files unchanged:", before == after, "| journal files:", glob.glob(str(DATASET_DIR/'*-journal'))+glob.glob(str(DATASET_DIR/'*-wal')))
