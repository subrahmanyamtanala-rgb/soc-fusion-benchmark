"""Third review round, resumable; writes .cache/rev3/.
 1. LOCO-strict: Protocol A with every training sample removed that lies in a 120 s window whose
    current profile repeats a held-out cycle segment at the same temperature (within 10 % RMS).
    Regressor, out-of-fold residuals, conformal calibration and ECM fit use only the kept samples;
    feature ranking/selection is the one from the Protocol-A fold. 3 seeds.
 2. Rerun of every fold x 3 seeds (deterministic, same settings as run_revision.py, no MHE) to
    obtain error by operating region for all seeds.
 3. Additional sensor faults on Protocol A, seed 0: temperature-sensor offset, voltage and
    current gain errors."""
import os, sys, pickle, warnings, time
warnings.filterwarnings('ignore')
W = os.environ['CS_WORKDIR']
sys.path.insert(0, f"{W}/results/code")
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(1)
import common as C, experiment as X

SRC = f"{W}/.cache/rev"
OUT = f"{W}/.cache/rev3"
os.makedirs(OUT, exist_ok=True)
recs = C.load_standard()
trise = C.load_trise()
tr = [r for r in recs if r['prof'] in C.TRAIN_P]
te = [r for r in recs if r['prof'] not in C.TRAIN_P]
logf = open(f"{OUT}/log.txt", "a")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def overlap_mask(train, test, L=120, tol=0.1):
    test_I = {}
    for r in test:
        test_I.setdefault(r['temp'], []).append(r['I'][~r['filled']])
    mask = {}
    for r in train:
        I = r['I']
        keep = np.ones(len(I), bool)
        idx = np.arange(0, len(I) - L, 5)
        A = np.stack([I[i:i + L] for i in idx])
        act = A.std(1) > 0.2
        best = np.full(len(A), np.inf)
        for tI in test_I[r['temp']]:
            B = np.stack([tI[i:i + L] for i in range(0, len(tI) - L)])
            for j in range(0, len(B), 2000):
                bb = B[j:j + 2000]
                dd = ((A ** 2).sum(1)[:, None] + (bb ** 2).sum(1)[None] - 2 * A @ bb.T) / L
                best = np.minimum(best, dd.min(1))
        hit = act & (np.sqrt(np.maximum(best, 0)) < tol * np.sqrt((A ** 2).mean(1)))
        for i in idx[hit]:
            keep[i:i + L] = False
        mask[r['id']] = keep
    return mask


fm = f"{OUT}/mask_LOCO.pkl"
if not os.path.exists(fm):
    pickle.dump(overlap_mask(tr, te), open(fm, 'wb'))
mask = pickle.load(open(fm, 'rb'))
log(f'strict mask: {1 - np.concatenate(list(mask.values())).mean():.3f} of training samples removed')

jobs = [('LOCO-strict', 'LOCO', tr, te, 'prof', mask)]
jobs.append(('LOCO', 'LOCO', tr, te, 'prof', None))
for T in [-20, -10, 0, 10, 25]:
    jobs.append((f'LOTO{T}', f'LOTO{T}', [r for r in recs if r['temp'] != T], [r for r in recs if r['temp'] == T], 'temp', None))
jobs.append(('TRISE', 'TRISE', recs, trise, 'prof', None))
for name, selname, trn, tst, gk, m in jobs:
    sel = pickle.load(open(f"{SRC}/sel_{selname}.pkl", 'rb'))
    for seed in (0, 1, 2):
        fo = f"{OUT}/res_{name}_s{seed}.pkl"
        if os.path.exists(fo):
            continue
        res = X.run_protocol(name, trn, tst, sel['feats'], gk, model=sel['model'], seed=seed, log=log,
                             with_mhe=False, keep_traces=False, mask=m)
        pickle.dump(res, open(fo, 'wb'))

fo = f"{OUT}/res_LOCO-faults_s0.pkl"
if not os.path.exists(fo):
    sel = pickle.load(open(f"{SRC}/sel_LOCO.pkl", 'rb'))
    base = dict(ds0=0.0, bias=0.0, nV=0.0, nI=0.0)
    sc = {'S0 nominal': dict(base)}
    for v in (-5.0, 5.0):
        sc[f'T offset {v:+.0f} K'] = dict(base, bT=v)
    for v in (-0.005, 0.005):
        sc[f'V gain {100 * v:+.1f} %'] = dict(base, gV=v)
    for v in (-0.02, 0.02):
        sc[f'I gain {100 * v:+.0f} %'] = dict(base, gI=v)
    res = X.run_protocol('LOCO-faults', tr, te, sel['feats'], 'prof', model=sel['model'], seed=0, log=log,
                         scenarios=sc, with_mhe=False, keep_traces=False)
    pickle.dump(res, open(fo, 'wb'))
log('REV3 DONE')
