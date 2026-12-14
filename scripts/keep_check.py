# scripts/keep_check.py
# READ-ONLY. Reads the feature files (.npz) and counts, for each station and horizon,
# how many July to November 2026 (hold-out) rows exist and how many were kept after
# the stale-sensor rule (48 or more identical hourly values removed).
# It changes no file. It saves a copy of the text to docs/keep_check_output.txt.
#
# RUN (Command Prompt):
#   cd C:\Users\Mananquil\flood_prediction_system
#   venv\Scripts\activate
#   python scripts\keep_check.py

import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, 'experiments'))
os.chdir(ROOT)

import numpy as np
import pandas as pd

import m4_revision as mr

OUT = os.path.join('docs', 'keep_check_output.txt')
lines = []


def say(text=''):
    text = str(text)
    print(text)
    lines.append(text)


def main():
    pd.set_option('display.width', 250, 'display.max_rows', 500, 'display.max_columns', 50)

    say("Feature folder: " + str(mr.FEAT_DIR))
    files = sorted(glob.glob(os.path.join(mr.FEAT_DIR, '*_h*.npz')))
    if not files:
        say("No .npz files found in that folder. Send this message to the assistant.")
        save()
        return

    first = np.load(files[0], allow_pickle=True)
    say("Keys inside one feature file: " + ", ".join(first.files))

    rows = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        hold = z['is_holdout'].astype(bool)
        keep = z['keep'].astype(bool)
        row = {
            'file': os.path.basename(f),
            'rows_total': int(len(hold)),
            'holdout_rows': int(hold.sum()),
            'holdout_kept': int((hold & keep).sum()),
            'holdout_removed': int((hold & ~keep).sum()),
            'removed_all_periods': int((~keep).sum()),
        }
        if 'y' in z.files:
            y = np.asarray(z['y']).astype(str)
            kept = hold & keep
            for c in ('Normal', 'Alert', 'Critical'):
                row[f'kept_{c}'] = int((kept & (y == c)).sum())
                row[f'removed_{c}'] = int((hold & ~keep & (y == c)).sum())
        rows.append(row)

    table = pd.DataFrame(rows)
    say("\n=== Hold-out rows (July to 8 November 2026) per station and horizon ===")
    say(table.to_string(index=False))

    say("\nReference: 131 days x 24 = 3144 hourly rows per station and horizon.")
    say("Stuck periods seen in the hourly file: San Mateo-1 July+August (1488 h), "
        "Sto Nino November (192 h) and a 136 h run in October, Burgos one 50 h run in October.")
    save()


def save():
    os.makedirs('docs', exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write("\n".join(lines))
    print("\nSaved a copy to " + OUT)


if __name__ == '__main__':
    main()