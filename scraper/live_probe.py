# scraper/live_probe.py
# READ-ONLY test. It asks the PAGASA site what it returns for "now" and prints a short report.
# It does not touch your data files. It saves the raw replies in scraper\probe_out\ (do not commit).
#
# RUN (from the scraper folder, venv active):
#   cd C:\Users\Mananquil\flood_prediction_system\scraper
#   python live_probe.py
#   python live_probe.py --insecure      (only if the normal run shows SSL errors)
#
# Total: 6 requests, about 15 seconds.

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--insecure", action="store_true", help="skip SSL certificate check (read-only public data)")
ARGS = ap.parse_args()

if not ARGS.insecure:
    try:
        import truststore

        truststore.inject_into_ssl()
        print("SSL: using Windows certificate store (truststore)")
    except ImportError:
        print("SSL: truststore not installed. Run: pip install truststore (or use --insecure)")
else:
    import urllib3

    urllib3.disable_warnings()
    print("SSL: certificate check DISABLED for this run")

sys.path.insert(0, ".")
from station_config import WL_DETAIL_URL, RF_DETAIL_URL, WATER_STATIONS, RAINFALL_STATIONS

HEADERS = {
    "Content-Type": "application/x-www-form-urlencoded",
    "Referer": "https://pasig-marikina-tullahanffws.pagasa.dost.gov.ph/",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
}
OUT_DIR = "probe_out"
os.makedirs(OUT_DIR, exist_ok=True)


def floor_10min(dt):
    return dt.replace(minute=(dt.minute // 10) * 10, second=0, microsecond=0)


def probe(label, url, obscd, when):
    ymdhm = when.strftime("%Y%m%d%H%M")
    print(f"\n--- {label} | obscd={obscd} | ymdhm={ymdhm} ---")
    try:
        r = requests.post(
            url,
            data={"obscd": obscd, "ymdhm": ymdhm},
            headers=HEADERS,
            timeout=30,
            verify=not ARGS.insecure,
        )
    except Exception as e:
        print("  REQUEST FAILED:", e)
        return None
    print("  HTTP status:", r.status_code)
    try:
        data = r.json()
    except Exception as e:
        print("  Not JSON:", e, "| first 200 characters:", r.text[:200].replace("\n", " "))
        return None
    path = os.path.join(OUT_DIR, f"{label}_{ymdhm}.json".replace(" ", "_"))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    if not isinstance(data, list) or not data:
        print("  Reply is empty or not a list:", str(data)[:200])
        return data
    times = sorted(i.get("timestr", "") for i in data if i.get("timestr"))
    print(f"  records: {len(data)}")
    print(f"  first timestr: {times[0] if times else None}")
    print(f"  last  timestr: {times[-1] if times else None}")
    print(f"  keys of one record: {sorted(data[0].keys())}")
    print(f"  one record: {data[0]}")
    print(f"  saved: {path}")
    return data


now = datetime.now()
print(f"Your computer time now: {now:%Y-%m-%d %H:%M}")
q_now = floor_10min(now)

wl = WATER_STATIONS["sto_nino"]
rf = RAINFALL_STATIONS["marikina_youth_camp"]

d1 = probe("WL_now", WL_DETAIL_URL, wl["obscd"], q_now)
time.sleep(1.5)
d2 = probe("WL_24h_ago", WL_DETAIL_URL, wl["obscd"], q_now - timedelta(hours=24))
time.sleep(1.5)
d3 = probe("WL_72h_ago", WL_DETAIL_URL, wl["obscd"], q_now - timedelta(hours=72))
time.sleep(1.5)
d4 = probe("RF_now", RF_DETAIL_URL, rf["obscd"], q_now)
time.sleep(1.5)
d5 = probe("RF_24h_ago", RF_DETAIL_URL, rf["obscd"], q_now - timedelta(hours=24))
time.sleep(1.5)
# A second water level station, to see whether the lag is the same
wl2 = WATER_STATIONS["burgos"]
d6 = probe("WL_Burgos_now", WL_DETAIL_URL, wl2["obscd"], q_now)

print("\nDONE. Paste everything above (from 'SSL:' to here) into the chat.")