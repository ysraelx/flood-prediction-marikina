# scripts/burgos_check.py
# READ-ONLY check. It only reads data/processed/combined/water_level_hourly.csv.
# It changes no data file and overwrites no experiment output.
# It prints the result and also saves the same text to docs/burgos_check_output.txt.
#
# Questions it answers:
#   A. Is there a stuck sensor (long runs of identical values) at Burgos?
#   B. Is the Burgos September 2026 plateau (91% Alert) normal compared with
#      other months of 2024 to 2026?
#   C. Do the other stations show the same pattern in July to November 2026?
#   D. On the days with Burgos Critical hours, did the other stations also rise?
#   E. Daily detail for Burgos, 1 Sep to 15 Oct 2026.
#   F. The biggest one-hour jumps at Burgos since 1 July 2026 (a sudden step
#      can mean a sensor or datum change).
#
# RUN (Command Prompt):
#   cd C:\Users\Mananquil\flood_prediction_system
#   venv\Scripts\activate
#   python scripts\burgos_check.py

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
os.chdir(ROOT)

DATA = os.path.join('data', 'processed', 'combined', 'water_level_hourly.csv')
OUT = os.path.join('docs', 'burgos_check_output.txt')
STALE_HOURS = 48          # the stuck-sensor rule used in the study
STATION = 'Burgos'
FIRST_2026 = pd.Timestamp('2026-07-01')

lines = []


def say(text=''):
    text = str(text)
    print(text)
    lines.append(text)


def run_stats(values):
    """Return (longest run of identical hourly values, hours inside runs >= 48)."""
    v = np.round(np.asarray(values, dtype=float), 2)
    if len(v) == 0:
        return 0, 0
    change = np.r_[True, v[1:] != v[:-1]]
    group = np.cumsum(change)
    lengths = np.bincount(group)[1:]
    longest = int(lengths.max())
    in_long = int(lengths[lengths >= STALE_HOURS].sum())
    return longest, in_long


def monthly(df):
    rows = []
    for m, g in df.groupby('month'):
        g = g.sort_values('datetime')
        longest, in_long = run_stats(g['water_level'].to_numpy())
        rows.append({
            'month': str(m),
            'hours': len(g),
            'alert': int((g['risk_class'] == 'Alert').sum()),
            'critical': int((g['risk_class'] == 'Critical').sum()),
            'zeros': int((g['water_level'] == 0).sum()),
            'missing': int(g['water_level'].isna().sum()),
            'distinct': int(g['water_level'].round(2).nunique()),
            'longest_same_run_h': longest,
            'hours_in_runs_ge48': in_long,
            'min': round(float(g['water_level'].min()), 2),
            'max': round(float(g['water_level'].max()), 2),
        })
    out = pd.DataFrame(rows)
    out['alert_pct'] = (100.0 * out['alert'] / out['hours']).round(1)
    return out


def main():
    pd.set_option('display.width', 250, 'display.max_rows', 500,
                  'display.max_columns', 50)

    if not os.path.exists(DATA):
        raise SystemExit(f"File not found: {DATA}. Run this from the project folder.")

    d = pd.read_csv(DATA, parse_dates=['datetime'])
    d = d.sort_values(['station_name', 'datetime']).reset_index(drop=True)
    d['month'] = d['datetime'].dt.to_period('M')
    d['day'] = d['datetime'].dt.date

    say("File: " + DATA)
    say("Date range: " + str(d['datetime'].min()) + " to " + str(d['datetime'].max()))
    say("Stations in file: " + ", ".join(sorted(d['station_name'].unique())))

    if STATION not in set(d['station_name']):
        say("Station name 'Burgos' not found. Send this list to the assistant.")
        save()
        return

    b = d[d['station_name'] == STATION].copy()

    # ---- B (also answers A): Burgos, every month of the file ----
    say("\n=== B. Burgos, every month (alert = hours classed Alert; "
        "critical = hours classed Critical; alert_pct = alert / hours) ===")
    say(monthly(b).to_string(index=False))

    # ---- C: all stations, July to November 2026 ----
    say("\n=== C. All stations, 2026-07 onward ===")
    for st in sorted(d['station_name'].unique()):
        g = d[(d['station_name'] == st) & (d['datetime'] >= FIRST_2026)]
        if len(g) == 0:
            say(f"\n{st}: no rows")
            continue
        say(f"\n{st}")
        say(monthly(g).to_string(index=False))

    # ---- D: Burgos Critical days against other stations ----
    crit = b[b['risk_class'] == 'Critical']
    days = sorted(crit['day'].unique())
    say(f"\n=== D. Days with Burgos Critical hours: {len(days)} days, "
        f"{len(crit)} Critical hours in total ===")
    if days:
        mx = d.pivot_table(index='day', columns='station_name',
                           values='water_level', aggfunc='max').reindex(days).round(2)
        say("Daily MAX water level (m) at every station on those days:")
        say(mx.to_string())
        cc = (d[d['risk_class'] == 'Critical']
              .groupby(['day', 'station_name']).size().unstack(fill_value=0)
              .reindex(days, fill_value=0))
        say("\nCritical hours per station on those days:")
        say(cc.to_string())
        ac = (d[d['risk_class'] == 'Alert']
              .groupby(['day', 'station_name']).size().unstack(fill_value=0)
              .reindex(days, fill_value=0))
        say("\nAlert hours per station on those days:")
        say(ac.to_string())

    # ---- E: Burgos daily detail ----
    e = b[(b['datetime'] >= '2026-09-01') & (b['datetime'] < '2026-10-16')]
    say("\n=== E. Burgos daily detail, 2026-09-01 to 2026-10-15 ===")
    if len(e):
        daily = e.groupby('day').agg(
            hours=('water_level', 'size'),
            min=('water_level', 'min'),
            mean=('water_level', 'mean'),
            max=('water_level', 'max'),
            distinct=('water_level', lambda s: s.round(2).nunique()),
            alert=('risk_class', lambda s: int((s == 'Alert').sum())),
        ).round(2)
        say(daily.to_string())

    # ---- F: biggest one-hour jumps since July 2026 ----
    f = b[b['datetime'] >= FIRST_2026].sort_values('datetime').copy()
    f['previous'] = f['water_level'].shift(1)
    f['change'] = (f['water_level'] - f['previous']).round(3)
    f['abs_change'] = f['change'].abs()
    top = f.sort_values('abs_change', ascending=False).head(10)
    say("\n=== F. Ten biggest one-hour changes at Burgos since 2026-07-01 ===")
    say(top[['datetime', 'previous', 'water_level', 'change']]
        .round(2).to_string(index=False))

    save()


def save():
    os.makedirs('docs', exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write("\n".join(lines))
    print("\nSaved a copy to " + OUT)


if __name__ == '__main__':
    main()