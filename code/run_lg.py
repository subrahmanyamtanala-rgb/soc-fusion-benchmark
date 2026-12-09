"""Second, independent cell: LG HG2 (NMC, 3.0 Ah). The pipeline is frozen as selected on the
Panasonic data (MLP on all 31 features, same grids, scenarios and settings); every fit,
calibration and tuning step uses only the training recordings of each LG fold.
Protocols: LG-A (train Mixed1-8, test UDDS/HWFET/LA92/US06 at all six temperatures),
LG-A* (same, without training samples that repeat a test-cycle segment), LG-B (leave one
temperature out, six folds). Resumable; writes .cache/lg/res_*.pkl.
Run with SOC_QAH=3.0 and a separate NUMBA_CACHE_DIR (set below before numba is imported)."""
import os, sys, pickle, warnings
warnings.filterwarnings('ignore')
W = os.environ['CS_WORKDIR']
os.environ['SOC_QAH'] = '3.0'
os.environ['NUMBA_CACHE_DIR'] = f"{W}/.cache/numba_lg"
sys.path.insert(0, f"{W}/results/code")
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(1)
import lg_data as L, experiment as X, estimators as E
assert abs(E.Q_AH - 3.0) < 1e-9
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

OUT = f"{W}/.cache/lg"
logf = open(f"{OUT}/log.txt", "a")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


recs = [r for r in L.load_lg() if np.all(np.isfinite(r['soc'])) and len(r['soc']) > 2000
        and r['soc'].min() < 0.7 and abs(np.median(r['T']) - r['temp']) < 8]
STD = ['UDDS', 'HWFET', 'LA92', 'US06']
sel = pickle.load(open(f"{W}/.cache/rev/sel_LOCO.pkl", 'rb'))
assert sel['model'] == 'MLP' and len(sel['feats']) == 31
tr = [r for r in recs if r['prof'] not in STD]
te = [r for r in recs if r['prof'] in STD]
log(f'LG recordings used: {len(recs)} (train A: {len(tr)}, test A: {len(te)})')
jobs = []
which = os.environ.get('LG_JOBS', 'A,Astar,B').split(',')
if 'A' in which:
    jobs.append(('LG-A', tr, te, 'prof', None))
if 'Astar' in which:
    fm = f"{OUT}/mask_LG-A.pkl"
    if not os.path.exists(fm):
        pickle.dump(overlap_mask(tr, te), open(fm, 'wb'))
    m = pickle.load(open(fm, 'rb'))
    log(f'LG-A* mask: {1 - np.concatenate(list(m.values())).mean():.3f} of training samples removed')
    jobs.append(('LG-AstarE', tr, te, 'prof', m))
if 'B' in which:
    for T in sorted(set(r['temp'] for r in recs)):
        jobs.append((f'LG-B{T}', [r for r in recs if r['temp'] != T], [r for r in recs if r['temp'] == T], 'temp', None))
order = [(j, seed) for seed in (0, 1, 2) for j in jobs] if os.environ.get('LG_SEED_MAJOR') else \
    [(j, seed) for j in jobs for seed in (0, 1, 2)]
for (name, trn, tst, gk, m), seed in order:
    if True:
        fo = f"{OUT}/res_{name}_s{seed}.pkl"
        if os.path.exists(fo):
            continue
        res = X.run_protocol(name, trn, tst, sel['feats'], gk, model='MLP', seed=seed, log=log,
                             with_mhe=False, keep_traces=(seed == 0), mask=m, ecm_full=name.endswith('E'))
        pickle.dump(res, open(fo, 'wb'))
log(f'LG DONE {which}')
