# scripts/experiments/m4_revision.py
# Revised designs M3r and M4r. Candidates are fitted on rows with target time
# <= 2025-06-30 and chosen on 2025-07-01 .. 2025-08-30. The chosen design is
# refit on rows <= 2025-08-30 and evaluated once on 2025-09-01 .. 2026-06-30.
# Plan: scripts\experiments\M4_REVISION_PLAN.txt (written before this run).
# RUN: python scripts\experiments\m4_revision.py

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix

from src.models.rf_comparison import RF_PARAMS, RANDOM_STATE
from src.models.lstm_model import inverse_normalize
from src.data.preprocessor import assign_risk_class

FEAT_DIR = os.path.join('data', 'processed', 'holdout_features')
MODEL_DIR = os.path.join('models', 'lstm_resid_clean')
ELIG = os.path.join('data', 'processed', 'combined', 'station_eligibility.csv')
OUT_LOG = os.path.join('models', 'rf', 'm4_revision_validation_log.csv')
OUT_TEST = os.path.join('models', 'rf', 'm4_revision_test_table.csv')

FIT_END = pd.Timestamp('2025-06-30 23:59:59')
VAL_START = pd.Timestamp('2025-07-01')
TRAIN_END = pd.Timestamp('2025-08-30')   # same cut as the original scripts
TEST_START = pd.Timestamp('2025-09-01')
CLASSES = ['Normal', 'Alert', 'Critical']
THR = {'Sto Nino': (15.00, 17.00), 'Rodriguez': (28.80, 30.70),
       'San Mateo-1': (18.00, 20.00), 'Burgos': (27.40, 28.40)}
TAU_GRID = [round(0.05 * i, 2) for i in range(1, 20)]
ORIG = {'c1': 0, 'cw': 'balanced', 'leaf': 20, 'k': 10}
KNOWN = {'M3': np.array([[68867, 720, 103], [127, 1497, 59], [3, 14, 16]]),
         'M4': np.array([[68852, 801, 37], [122, 1512, 49], [4, 13, 16]])}

LOG = []
CACHE = {}
N_SETTINGS = 0


def load_all():
    elig = pd.read_csv(ELIG)
    stations = elig.loc[elig['eligible'].astype(bool), 'station'].tolist()
    data = {}
    for st in stations:
        if st not in THR:
            raise ValueError(f"No thresholds for {st}")
        a, c = THR[st]
        if assign_risk_class(a, st) != 'Alert' or assign_risk_class(c, st) != 'Critical':
            raise ValueError(f"Thresholds in this script do not match the project for {st}")
        safe = st.replace(' ', '_').replace('-', '_')
        for h in (1, 3, 6):
            d = np.load(os.path.join(FEAT_DIR, f"{safe}_h{h}.npz"), allow_pickle=True)
            feats, raw = d['features'], d['raw_features']
            dts = pd.DatetimeIndex(d['datetimes'])
            y = np.asarray(d['y_labels']).astype(str)
            ok = (~d['is_holdout'].astype(bool)) & d['keep'].astype(bool)
            with open(os.path.join(MODEL_DIR, f"{safe}_h{h}_stats.json")) as f:
                stats = json.load(f)
            level = raw[:, 1].astype(np.float32)
            lm = np.array([inverse_normalize(float(v), stats) for v in level])
            pm = np.array([inverse_normalize(float(v), stats) for v in feats[:, 64]])
            base = np.column_stack([level, feats[:, 64], feats[:, 65], feats[:, 66],
                                    feats[:, 64] - level]).astype(np.float32)
            c1 = np.column_stack([pm - a, pm - c, lm - c]).astype(np.float32)
            cls_p = np.where(pm >= c, 2, np.where(pm >= a, 1, 0))
            cls_l = np.where(lm >= c, 2, np.where(lm >= a, 1, 0))
            c1b = np.column_stack([c1, cls_p, cls_l]).astype(np.float32)
            data[(st, h)] = {
                'y': y, 'base': base, 'c1': c1, 'c1b': c1b, 'H': feats[:, :64],
                'fit': ok & np.asarray(dts <= FIT_END),
                'val': ok & np.asarray((dts >= VAL_START) & (dts <= TRAIN_END)),
                'all': ok & np.asarray(dts <= TRAIN_END),
                'test': ok & np.asarray(dts >= TEST_START)}
            print(f"loaded {st} h{h}")
    return data


def fit_proba(cfg, which, d, trk, tek):
    if cfg['c1'] == 2:
        X = np.hstack([d['base'], d['c1b']])
    elif cfg['c1'] == 1:
        X = np.hstack([d['base'], d['c1']])
    else:
        X = d['base']
    xtr, xte = X[d[trk]], X[d[tek]]
    if which == 'M4r':
        pca = PCA(n_components=cfg['k'], random_state=RANDOM_STATE)
        xtr = np.hstack([xtr, pca.fit_transform(d['H'][d[trk]])])
        xte = np.hstack([xte, pca.transform(d['H'][d[tek]])])
    params = dict(RF_PARAMS)
    params['min_samples_leaf'] = cfg['leaf']
    params['max_features'] = 'sqrt'
    params['class_weight'] = cfg['cw']
    rf = RandomForestClassifier(**params).fit(xtr, d['y'][d[trk]])
    pr = rf.predict_proba(xte)
    P = np.zeros((pr.shape[0], 3))
    for i, c in enumerate(rf.classes_):
        P[:, CLASSES.index(c)] = pr[:, i]
    return P


def run(cfg, which, data, phase):
    key = (phase, which, cfg['c1'], str(cfg['cw']), cfg['leaf'],
           cfg['k'] if which == 'M4r' else 0)
    if key in CACHE:
        return CACHE[key]
    trk, tek = ('fit', 'val') if phase == 'val' else ('all', 'test')
    ys, Ps = [], []
    for k in data:
        d = data[k]
        ys.append(d['y'][d[tek]])
        Ps.append(fit_proba(cfg, which, d, trk, tek))
    CACHE[key] = (np.concatenate(ys), np.vstack(Ps))
    return CACHE[key]


def decide(P, tau):
    if tau is None:
        idx = P.argmax(axis=1)
    else:
        idx = np.where(P[:, 2] >= tau, 2, P[:, :2].argmax(axis=1))
    return np.array(CLASSES)[idx]


def crit_scores(y, P, tau):
    pr, rc, f1, _ = precision_recall_fscore_support(
        y, decide(P, tau), labels=CLASSES, zero_division=0)
    return f1[2], rc[2]


def avg_score(cfg, data, tau):
    fs, rs = [], []
    for w in ('M3r', 'M4r'):
        y, P = run(cfg, w, data, 'val')
        f, r = crit_scores(y, P, tau)
        fs.append(f)
        rs.append(r)
    return float(np.mean(fs)), float(np.mean(rs))


def note(step, setting, f, r, extra=''):
    global N_SETTINGS
    N_SETTINGS += 1
    LOG.append({'step': step, 'setting': setting, 'val_critical_f1': f,
                'val_critical_recall': r, 'note': extra})
    print(f"  [{step}] {setting}: val Critical F1={f:.4f} recall={r:.4f} {extra}")


def pick(cands):
    # cands: list of (f, r, order, payload); highest f, then highest r, then lowest order
    cands = sorted(cands, key=lambda t: (-round(t[0], 10), -round(t[1], 10), t[2]))
    return cands[0]


def report(name, y, pred):
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
    cm = confusion_matrix(y, pred, labels=CLASSES)
    print(f"\n{name} | accuracy={accuracy_score(y, pred):.4f}")
    print(f"  {'class':<10}{'precision':>10}{'recall':>9}{'F1':>8}{'support':>9}")
    rows = []
    for i, c in enumerate(CLASSES):
        print(f"  {c:<10}{pr[i]:>10.4f}{rc[i]:>9.4f}{f1[i]:>8.4f}{int(sup[i]):>9}")
        rows.append({'model': name, 'class': c, 'precision': pr[i], 'recall': rc[i],
                     'f1': f1[i], 'support': int(sup[i]), 'accuracy': accuracy_score(y, pred)})
    print("  confusion matrix (rows=true, cols=pred, Normal/Alert/Critical):")
    print(cm)
    print(f"  Critical caught {cm[2, 2]} of {cm[2].sum()}, false Critical alarms "
          f"{cm[:2, 2].sum()}")
    return rows, cm


def main():
    data = load_all()
    n_val_crit = sum(int(((d['y'] == 'Critical') & d['val']).sum()) for d in data.values())
    print("\nValidation Critical rows:", n_val_crit)
    if n_val_crit < 20:
        raise SystemExit("Fewer than 20 validation Critical rows: use the plan's fallback.")

    # C1: input options 0, 1, 2
    print("\nC1: input options (0 base, 1 threshold distances, 2 distances + classes)")
    c1c = []
    for i, opt in enumerate([0, 1, 2]):
        cfg = dict(ORIG, c1=opt)
        f, r = avg_score(cfg, data, None)
        note('C1', f"input option={opt}", f, r)
        c1c.append((f, r, i, opt))
    c1_opt = pick(c1c)[3]
    print("  chosen: input option =", c1_opt)

    # C2
    print("\nC2: class weights and leaf size")
    c2c, order = [], 0
    for cw in ['balanced', 'balanced_subsample', None]:
        for leaf in (5, 20, 50):
            cfg = dict(ORIG, c1=c1_opt, cw=cw, leaf=leaf)
            f, r = avg_score(cfg, data, None)
            note('C2', f"class_weight={cw}, leaf={leaf}", f, r)
            c2c.append((f, r, order, (cw, leaf)))
            order += 1
    cw_best, leaf_best = pick(c2c)[3]
    print("  chosen: class_weight =", cw_best, ", leaf =", leaf_best)
    cfg = dict(ORIG, c1=c1_opt, cw=cw_best, leaf=leaf_best)

    # C3
    print("\nC3: Critical decision threshold tau")
    f0, r0 = avg_score(cfg, data, None)
    print(f"  plain argmax: val Critical F1={f0:.4f} recall={r0:.4f} (not counted)")
    c3c = []
    for i, tau_v in enumerate(TAU_GRID):
        f, r = avg_score(cfg, data, tau_v)
        note('C3', f"tau={tau_v}", f, r)
        c3c.append((f, r, i, tau_v))
    bf, br, _, btau = pick(c3c)
    tau = btau if bf > f0 else None
    print("  chosen tau:", tau)

    # C4 (M4r only)
    print("\nC4: PCA components for M4r (M3r unchanged)")
    c4c = []
    for i, k in enumerate([10, 5, 20]):      # 10 first so it wins ties
        ck = dict(cfg, k=k)
        y, P = run(ck, 'M4r', data, 'val')
        f, r = crit_scores(y, P, tau)
        note('C4', f"PCA components={k} (M4r only)", f, r)
        c4c.append((f, r, i, k))
    k_best = pick(c4c)[3]
    cfg['k'] = k_best
    print("  chosen PCA components:", k_best)
    print(f"\nSettings tried (counted): {N_SETTINGS}")
    print("FINAL DESIGN:", cfg, "tau =", tau)
    pd.DataFrame(LOG).to_csv(OUT_LOG, index=False)

    # Reproduction check of the original design (not used to choose anything)
    print("\n=== Reproduction check, original design on the test split ===")
    for w, nm in (('M3r', 'M3'), ('M4r', 'M4')):
        y, P = run(ORIG, w, data, 'test')
        cm = confusion_matrix(y, decide(P, None), labels=CLASSES)
        print(nm, "matches Table 3:", bool(np.array_equal(cm, KNOWN[nm])))

    # Final single evaluation on the test split
    print("\n=== Revised designs on the test split (evaluated once) ===")
    out = []
    for w, nm in (('M3r', 'M3r revised'), ('M4r', 'M4r revised')):
        y, P = run(cfg, w, data, 'test')
        rows, _ = report(nm, y, decide(P, tau))
        out += rows
    pd.DataFrame(out).to_csv(OUT_TEST, index=False)
    print("\nSaved", OUT_LOG, "and", OUT_TEST)


if __name__ == "__main__":
    main()