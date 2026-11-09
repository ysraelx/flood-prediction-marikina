# scripts/experiments/upstream_skill.py
#
# Does information from OTHER stations (and rain gauges) help predict a station's level
# better than persistence? Quick test with a plain linear (ridge) model. No TensorFlow.
#
# Target: change in level over the horizon, y = L(t+h) - L(t).  Persistence predicts y = 0.
# skill = 1 - RMSE_model / RMSE_persistence   (> 0 means better than persistence)
# Train: target time < 2025-07-01.   Test: target time >= 2025-09-01.
#
# Variants:  own = own level + own recent changes
#            +others = adds recent changes of the other stations
#            +rain = adds rainfall sums of all gauges
# Also prints Nangka's monthly levels (checking for a level shift or sensor problem).
#
# RUN: python scripts\experiments\upstream_skill.py

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

STATIONS = ['Sto Nino', 'Tumana Bridge', 'Rodriguez', 'Nangka', 'San Mateo-1', 'Montalban', 'Burgos']
HORIZONS = [1, 3, 6]
LAGS = (1, 3, 6)
WL_PATH = 'data/processed/water_level_hourly.csv'
RF_PATH = 'data/processed/rainfall_hourly.csv'
TRAIN_END = pd.Timestamp('2025-07-01')
TEST_START = pd.Timestamp('2025-09-01')

wl = pd.read_csv(WL_PATH, parse_dates=['datetime'])
rf = pd.read_csv(RF_PATH, parse_dates=['datetime'])
W = wl[wl['station_name'].isin(STATIONS)].pivot_table(
    index='datetime', columns='station_name', values='water_level', aggfunc='mean')
idx = pd.date_range(W.index.min(), W.index.max(), freq='h')
W = W.reindex(idx)
R = rf.pivot_table(index='datetime', columns='station_name', values='rainfall_mm',
                   aggfunc='mean').reindex(idx).fillna(0.0)
present = [s for s in STATIONS if s in W.columns]

print("Nangka monthly level (meters): check for a sudden jump")
if 'Nangka' in W.columns:
    g = W['Nangka'].groupby(W.index.to_period('M')).agg(['mean', 'min', 'max'])
    print(g.round(2).to_string())

def feats(S, variant):
    cols = {f'own_level': W[S]}
    for k in LAGS:
        cols[f'own_d{k}'] = W[S] - W[S].shift(k)
    if variant in ('+others', '+rain'):
        for O in present:
            if O != S:
                for k in LAGS:
                    cols[f'{O}_d{k}'] = W[O] - W[O].shift(k)
    if variant == '+rain':
        for gname in R.columns:
            cols[f'rain_{gname}_3h'] = R[gname].rolling(3).sum()
            cols[f'rain_{gname}_12h'] = R[gname].rolling(12).sum()
    return pd.DataFrame(cols)

variants = ['own', '+others', '+rain']
rows = []
for S in present:
    for h in HORIZONS:
        y = (W[S].shift(-h) - W[S]).rename('y')
        rec = {'station': S, 'h': h}
        for v in variants:
            D = feats(S, v).join(y).dropna()
            tr = D[D.index < TRAIN_END - pd.Timedelta(hours=h)]
            te = D[D.index >= TEST_START - pd.Timedelta(hours=h)]
            if len(tr) < 500 or len(te) < 200:
                rec[v] = np.nan; rec[v + '_big'] = np.nan; continue
            sc = StandardScaler().fit(tr.drop(columns='y'))
            m = Ridge(alpha=10.0).fit(sc.transform(tr.drop(columns='y')), tr['y'])
            p = m.predict(sc.transform(te.drop(columns='y')))
            e_m, e_p = p - te['y'].values, -te['y'].values
            rec[v] = 1 - np.sqrt((e_m ** 2).mean()) / np.sqrt((e_p ** 2).mean())
            big = np.abs(te['y'].values) >= np.quantile(np.abs(te['y'].values), 0.9)
            rec[v + '_big'] = 1 - np.sqrt((e_m[big] ** 2).mean()) / np.sqrt((e_p[big] ** 2).mean())
        rows.append(rec)

T = pd.DataFrame(rows)
print("\nSKILL vs persistence on the test period (positive = better than persistence)")
print(f"{'station':<14}{'h':>2}{'own':>9}{'+others':>9}{'+rain':>9}   | big moves: {'own':>7}{'+others':>9}{'+rain':>8}")
for _, r in T.iterrows():
    print(f"{r['station']:<14}{int(r['h']):>2}{r['own']:>+9.3f}{r['+others']:>+9.3f}{r['+rain']:>+9.3f}"
          f"   |             {r['own_big']:>+7.3f}{r['+others_big']:>+9.3f}{r['+rain_big']:>+8.3f}")
print("\nMean skill by horizon (all rows):")
for h in HORIZONS:
    s = T[T.h == h]
    print(f"  h{h}: own {s['own'].mean():+.3f}   +others {s['+others'].mean():+.3f}   +rain {s['+rain'].mean():+.3f}"
          f"   | positive (+rain): {int((s['+rain'] > 0).sum())}/{len(s)}")