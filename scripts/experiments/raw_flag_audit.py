# Raw-feed audit: how much of each station's 10-minute data is flagged "(*)" by PAGASA
# and how much is stale (value identical for >= 48 h). Read-only. Writes a CSV table.
# Run from project root:  python scripts\experiments\raw_flag_audit.py data\raw\water_level_all_stations.csv
import sys, pandas as pd, numpy as np
path = sys.argv[1]
USED = ["Sto Nino","Tumana Bridge","Rodriguez","Nangka","San Mateo-1","Montalban","Burgos"]
d = pd.read_csv(path)
d["dt"] = pd.to_datetime(d["datetime"])
d["star"] = d["raw_wl"].astype(str).str.contains(r"\*", regex=True)
d["wl"] = pd.to_numeric(d["water_level"], errors="coerce")
rows = []
for s in USED:
    g = d[d.station_name == s].sort_values("dt").drop_duplicates("dt")
    w = g["wl"].reset_index(drop=True)
    run = w.ne(w.shift()).cumsum()
    flat48 = (w.groupby(run).transform("size") >= 288) & w.notna()   # 288 x 10 min = 48 h
    star = g["star"].reset_index(drop=True)
    chg = w.diff().abs() > 0
    rows.append(dict(station=s, readings=len(g),
        pct_starred=round(100*star.mean(),1),
        pct_flat48=round(100*flat48.mean(),1),
        p_change_if_starred=round(chg[star].mean(),4),
        p_change_if_not_starred=round(chg[~star].mean(),4),
        pct_flat48_that_is_starred=round(100*star[flat48].mean(),1) if flat48.any() else 0.0))
t = pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv("raw_flag_audit.csv", index=False)