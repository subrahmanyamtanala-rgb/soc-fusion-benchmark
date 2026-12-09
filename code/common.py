"""Shared data loading for all experiment scripts."""
import os, sys, glob, re
import numpy as np
W = os.environ['CS_WORKDIR']
sys.path.insert(0, f"{W}/results/code")
import scipy.io as sio
import features as F

Q = 2.9
D = f"{W}/.cache/pan18650pf"
TRAIN_P = ['Cycle_1', 'Cycle_2', 'Cycle_3', 'Cycle_4', 'NN']


def load_mat(f, uniform=True):
    """1 s bin averages; with uniform=True, bins without samples (rests logged at about
    1/60 Hz) are filled by linear interpolation in time, so every array is on a true
    1 Hz grid and moving windows, ECM dynamics and offset integration use real seconds."""
    m = sio.loadmat(f, squeeze_me=True, struct_as_record=False)['meas']
    t = np.asarray(m.Time, float)
    k = np.floor(t).astype(int)
    n = k.max() + 1
    c = np.bincount(k, minlength=n)
    ok = c > 0
    agg = lambda x: np.bincount(k, np.asarray(x, float), minlength=n)[ok] / c[ok]
    tk = np.arange(n)[ok].astype(float)
    out = dict(t=tk, V=agg(m.Voltage), I=agg(m.Current), Ah=agg(m.Ah), T=agg(m.Battery_Temp_degC))
    if uniform:
        tg = np.arange(tk[0], tk[-1] + 1.0)
        out = {key: (tg if key == 't' else np.interp(tg, tk, v)) for key, v in out.items()}
        out['filled'] = ~np.isin(tg, tk)
    return out


def build_cache():
    """Bin the 45 standard drive-cycle files to 1 Hz and save .cache/recs_1hz_v2.npy.
    Combined multi-cycle files are skipped; at 25 degC the complete HWFET run is 'HWFTb'."""
    recs = []
    for f in sorted(glob.glob(f"{D}/**/*.mat", recursive=True)):
        if not re.search(r'Drive [cC]ycles', f):
            continue
        b = os.path.basename(f)
        t = re.search(r'(n?\d+)degC', b).group(1)
        t = -int(t[1:]) if t.startswith('n') else int(t)
        p = re.sub(r'.*degC_(.*)_Pan18650PF\.mat', r'\1', b)
        if ('_' in p and not p.startswith('Cycle')) or p == 'HWFTa':
            continue
        r = load_mat(f)
        r['soc'] = 1 + r['Ah'] / Q
        r['temp'] = t
        r['prof'] = 'HWFET' if p == 'HWFTb' else p
        recs.append(r)
    np.save(f"{W}/.cache/recs_1hz_v2.npy", np.array(recs, dtype=object), allow_pickle=True)
    return recs


def load_standard():
    if not os.path.exists(f"{W}/.cache/recs_1hz_v2.npy"):
        build_cache()
    recs = list(np.load(f"{W}/.cache/recs_1hz_v2.npy", allow_pickle=True))
    for i, r in enumerate(recs):
        r['id'] = i
        r['X'] = F.make_features(r['V'], r['I'], r['T'])
    return recs


def load_trise():
    out = []
    for f in sorted(glob.glob(f"{D}/-20degC Trise/*.mat") + glob.glob(f"{D}/10degC Trise/*.mat")):
        mm = re.search(r'(n?\d+)degC_trise_(.*)_Pan18650PF', os.path.basename(f))
        if not mm:
            continue
        p = mm.group(2)
        if '_' in p and not p.startswith('Cycle'):
            continue
        r = load_mat(f)
        r['soc'] = 1 + r['Ah'] / Q
        r['temp'] = -20 if mm.group(1).startswith('n') else int(mm.group(1))
        r['prof'] = p
        out.append(r)
    for i, r in enumerate(out):
        r['id'] = 100 + i
        r['X'] = F.make_features(r['V'], r['I'], r['T'])
    return out


def ranking():
    import pandas as pd
    return list(pd.read_csv(f"{W}/results/feature_ranking_consensus.csv", index_col=0).index)
