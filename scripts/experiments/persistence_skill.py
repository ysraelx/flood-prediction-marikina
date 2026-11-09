# scripts/experiments/persistence_skill.py
# Does the LSTM beat "persistence" (future level = current level) in plain water-level error?
# skill = 1 - RMSE_lstm / RMSE_persistence.   skill > 0 means the LSTM beats persistence.
# Run: python scripts\experiments\persistence_skill.py
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ablation_temporal as A
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--since', default='2025-09-01')
since = np.datetime64(ap.parse_args().since)

print(f"Rows with target time >= {since}. Meters.")
print(f"{'station':<14}{'h':>2}{'n':>6}{'RMSE lstm':>11}{'RMSE pers':>11}{'skill':>8}"
      f"{'  | big moves (top 10%): skill':>30}")
by_h = {1: [], 3: [], 6: []}
by_h_big = {1: [], 3: [], 6: []}
for st in A.STATIONS:
    for hz in A.HORIZONS:
        d = A.load_station_horizon(st, hz)
        dts, stats = A.load_extra(st, hz)
        npz = np.load(os.path.join(A.AUG_DIR, f"{A.safe(st)}_h{hz}.npz"), allow_pickle=True)
        rng = stats['wl_max'] - stats['wl_min']
        to_m = lambda v: np.asarray(v, dtype=np.float64) * rng + stats['wl_min']
        y = to_m(npz['y_true_norm'])
        pred = to_m(d['features_m4'][:, 64])
        now = to_m(d['features_m2'][:, 1])
        m = dts >= since
        if m.sum() < 50:
            print(f"{st:<14}{hz:>2}  too few rows"); continue
        e_l, e_p = pred[m] - y[m], now[m] - y[m]
        r_l, r_p = np.sqrt((e_l**2).mean()), np.sqrt((e_p**2).mean())
        move = np.abs(y[m] - now[m])
        big = move >= np.quantile(move, 0.9)
        rb_l, rb_p = np.sqrt((e_l[big]**2).mean()), np.sqrt((e_p[big]**2).mean())
        sk, skb = 1 - r_l / r_p, 1 - rb_l / rb_p
        by_h[hz].append(sk); by_h_big[hz].append(skb)
        print(f"{st:<14}{hz:>2}{int(m.sum()):>6}{r_l:>11.4f}{r_p:>11.4f}{sk:>+8.3f}{skb:>+30.3f}")
print("\nMean skill by horizon (positive = LSTM beats persistence):")
for hz in (1, 3, 6):
    if by_h[hz]:
        print(f"  h{hz}: all rows {np.mean(by_h[hz]):+.3f}   big moves {np.mean(by_h_big[hz]):+.3f}")