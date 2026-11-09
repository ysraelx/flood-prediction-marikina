# scraper/holdout_scraper.py  (v2: fixes the SSL error and the progress-file bug)
# Scrapes the NEW holdout window (after the original data ended on 2026-06-30).
# Re-uses your existing, tested fetch functions. Does NOT touch your old files.
#
# RUN (from the scraper folder, venv active):
#   python holdout_scraper.py --test              (3 days, about 1 minute)
#   python holdout_scraper.py                     (full run, about 50-60 minutes; safe to stop and re-run)
#   python holdout_scraper.py --insecure          (only if the normal run still shows SSL errors)
import sys, os, time, argparse
from datetime import datetime, timedelta
import pandas as pd
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--test", action="store_true", help="only 3 days")
ap.add_argument("--insecure", action="store_true",
                help="skip SSL certificate check (public read-only data; use only if needed)")
ARGS = ap.parse_args()

# 1) Preferred fix: use the Windows certificate store (it can fetch the missing intermediate certificate)
if not ARGS.insecure:
    try:
        import truststore
        truststore.inject_into_ssl()
        print("SSL: using Windows certificate store (truststore)")
    except ImportError:
        print("SSL: 'truststore' not installed. Run: pip install truststore   (or use --insecure)")
# 2) Fallback: skip certificate verification for this scrape only
if ARGS.insecure:
    import urllib3
    urllib3.disable_warnings()
    _orig_post = requests.post
    requests.post = lambda *a, **k: _orig_post(*a, **{**k, "verify": False})
    print("SSL: certificate check DISABLED for this run (note this in your methods)")

sys.path.insert(0, '.')
from station_config import WATER_STATIONS, RAINFALL_STATIONS
from water_level_scraper import fetch_one_day
from rainfall_scraper import fetch_rainfall_one_day

HOLDOUT_START = "2026-07-01"
HOLDOUT_END   = "2026-11-08"
USED_WL = ["Sto Nino", "Tumana Bridge", "Rodriguez", "Nangka", "San Mateo-1", "Montalban", "Burgos"]
OUT_DIR = os.path.join("..", "data", "raw", "holdout_2026")
DELAY = 1.5
MAX_CONSECUTIVE_FAILS = 12

def jobs_for(kind):
    if kind == "wl":
        return [(i["obscd"], i["name"]) for i in WATER_STATIONS.values() if i["name"] in USED_WL]
    return [(i["obscd"], i["name"]) for i in RAINFALL_STATIONS.values()]

def run(kind, start, end):
    fetch = fetch_one_day if kind == "wl" else fetch_rainfall_one_day
    tag = "water_level" if kind == "wl" else "rainfall"
    os.makedirs(OUT_DIR, exist_ok=True)
    prog_path = os.path.join(OUT_DIR, f"{tag}_progress.txt")
    ckpt_path = os.path.join(OUT_DIR, f"{tag}_checkpoint.csv")
    out_path  = os.path.join(OUT_DIR, f"{tag}_holdout.csv")
    jobs = jobs_for(kind)
    print(f"[{tag}] stations used ({len(jobs)}): {[n for _, n in jobs]}")
    done = set()
    if os.path.exists(prog_path):
        done = {l.strip() for l in open(prog_path) if l.strip()}
    records = pd.read_csv(ckpt_path).to_dict("records") if os.path.exists(ckpt_path) else []
    failed, n_req, consec = [], 0, 0
    d = start
    while d <= end:
        for obscd, name in jobs:
            key = f"{obscd}_{d.strftime('%Y-%m-%d')}"
            if key in done:
                continue
            recs = fetch(obscd, d)
            if not recs:
                time.sleep(3)
                recs = fetch(obscd, d)
            if recs:
                records.extend(recs)
                with open(prog_path, "a") as f:      # progress is saved ONLY for successful days
                    f.write(key + "\n")
                consec = 0
            else:
                failed.append({"obscd": obscd, "name": name, "date": str(d.date())})
                consec += 1
                if consec >= MAX_CONSECUTIVE_FAILS:
                    pd.DataFrame(records).to_csv(ckpt_path, index=False)
                    print(f"\nSTOPPED: {consec} failures in a row. Something is wrong (SSL, internet, or the site). "
                          f"Nothing was marked as done. Fix it and run the same command again.")
                    sys.exit(1)
            n_req += 1
            if n_req % 50 == 0:
                pd.DataFrame(records).to_csv(ckpt_path, index=False)
                print(f"  [{tag}] {d.date()}  {n_req} requests, {len(records):,} records")
            time.sleep(DELAY)
        d += timedelta(days=1)
    df = pd.DataFrame(records)
    if len(df):
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values(["station_name", "datetime"]).drop_duplicates(["obscd", "datetime"])
        df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%d %H:%M")
        df.to_csv(out_path, index=False)
        print(f"[{tag}] saved {len(df):,} rows -> {out_path}")
    if failed:
        pd.DataFrame(failed).to_csv(os.path.join(OUT_DIR, f"{tag}_failed.csv"), index=False)
        print(f"[{tag}] station-days with no data: {len(failed)} (re-run the command to retry them)")

if __name__ == "__main__":
    s = datetime.strptime(HOLDOUT_START, "%Y-%m-%d")
    e = datetime.strptime(HOLDOUT_END, "%Y-%m-%d")
    if ARGS.test:
        e = s + timedelta(days=2)
        OUT_DIR = os.path.join("..", "data", "raw", "holdout_2026_TEST")
    run("wl", s, e)
    run("rf", s, e)
    print("DONE")