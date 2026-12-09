"""LG HG2 (McMaster, Kollmeyer et al.) drive-cycle recordings, binned to a 1 Hz grid like the
Panasonic data. Reference SoC uses the rated 3.0 Ah. Cache: .cache/lg/recs_lg_1hz.npy."""
import os, glob, re
import numpy as np, pandas as pd
import features as F

W = os.environ['CS_WORKDIR']
DL = f"{W}/.cache/lg/Dataset_Li-ion"
Q_LG = 3.0
TEMPS = {'n20degC': -20, 'n10degC': -10, '0degC': 0, '10degC': 10, '25degC': 25, '40degC': 40}
PROFS = ['UDDS', 'HWFET', 'LA92', 'US06'] + [f'Mixed{i}' for i in range(1, 9)]


def _secs(s):
    h, m, x = s.split(':')
    return int(h) * 3600 + int(m) * 60 + float(x)


def load_csv(f):
    with open(f, errors='ignore') as fh:
        lines = fh.readlines()
    h = next(i for i, l in enumerate(lines) if l.startswith('Time Stamp'))
    df = pd.read_csv(f, skiprows=h, header=0, low_memory=False, encoding_errors='ignore').iloc[1:]
    t = df['Prog Time'].astype(str).map(_secs).to_numpy()
    V, I = df['Voltage'].astype(float).to_numpy(), df['Current'].astype(float).to_numpy()
    T, Ah = df['Temperature'].astype(float).to_numpy(), df['Capacity'].astype(float).to_numpy()
    t = t - t[0]
    k = np.floor(t).astype(int)
    n = k.max() + 1
    c = np.bincount(k, minlength=n)
    ok = c > 0
    agg = lambda x: np.bincount(k, x, minlength=n)[ok] / c[ok]
    tk = np.arange(n)[ok].astype(float)
    out = dict(t=tk, V=agg(V), I=agg(I), Ah=agg(Ah), T=agg(T))
    tg = np.arange(tk[0], tk[-1] + 1.0)
    out = {key: (tg if key == 't' else np.interp(tg, tk, v)) for key, v in out.items()}
    out['filled'] = ~np.isin(tg, tk)
    return out


def build_cache():
    recs = []
    for dname, temp in TEMPS.items():
        for f in sorted(glob.glob(f"{DL}/{dname}/*.csv")):
            m = re.match(r'\d+_(.*)\.csv', os.path.basename(f))
            if not m or m.group(1) not in PROFS:
                continue
            r = load_csv(f)
            r['soc'] = 1 + r['Ah'] / Q_LG
            r['temp'], r['prof'], r['file'] = temp, m.group(1), os.path.basename(f)
            recs.append(r)
    np.save(f"{W}/.cache/lg/recs_lg_1hz.npy", np.array(recs, dtype=object), allow_pickle=True)


def load_lg():
    f = f"{W}/.cache/lg/recs_lg_1hz.npy"
    if not os.path.exists(f):
        build_cache()
    recs = list(np.load(f, allow_pickle=True))
    for i, r in enumerate(recs):
        r['id'] = 1000 + i
        r['X'] = F.make_features(r['V'], r['I'], r['T'])
    return recs
