"""Fifth round (fix of the round-4 critique), resumable; writes .cache/rev5/.
CELL=PAN: every Panasonic fold x 3 seeds with the inflation-gated switch (theta chosen by nested
          leave-one-training-temperature-out on training recordings), reusing the tuning of
          .cache/rev3; plus Protocol A* with the ECM fitted on ALL training samples (LOCO-strictE,
          full tuning), for a like-with-like comparison with LG-A*.
CELL=LG:  every LG fold x 3 seeds with the switch, reusing the tuning of .cache/lg.
Estimates of the earlier estimators must reproduce the earlier runs exactly (checked in aggregate_rev5.py)."""
import os, sys, pickle, warnings
warnings.filterwarnings('ignore')
W = os.environ['CS_WORKDIR']
CELL = os.environ.get('CELL', 'PAN')
if CELL == 'LG':
    os.environ['SOC_QAH'] = '3.0'
    os.environ['NUMBA_CACHE_DIR'] = f"{W}/.cache/numba_lg"
sys.path.insert(0, f"{W}/results/code")
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(1)
import experiment as X, estimators as E

OUT = f"{W}/.cache/rev5"
os.makedirs(OUT, exist_ok=True)
logf = open(f"{OUT}/log_{CELL}.txt", "a")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


jobs = []   # (name, sel, train, test, group_key, mask, ecm_full, tuning_file or None)
if CELL == 'PAN':
    assert abs(E.Q_AH - 2.9) < 1e-9
    import common as C
    SRC, R3 = f"{W}/.cache/rev", f"{W}/.cache/rev3"
    recs, trise = C.load_standard(), C.load_trise()
    tr = [r for r in recs if r['prof'] in C.TRAIN_P]
    te = [r for r in recs if r['prof'] not in C.TRAIN_P]
    mask = pickle.load(open(f"{R3}/mask_LOCO.pkl", 'rb'))
    S = lambda n: pickle.load(open(f"{SRC}/sel_{n}.pkl", 'rb'))
    jobs.append(('LOCO-strictE', S('LOCO'), tr, te, 'prof', mask, True, None))
    jobs.append(('LOCO', S('LOCO'), tr, te, 'prof', None, False, f"{R3}/res_LOCO_s{{}}.pkl"))
    jobs.append(('LOCO-strict', S('LOCO'), tr, te, 'prof', mask, False, f"{R3}/res_LOCO-strict_s{{}}.pkl"))
    for T in [-20, -10, 0, 10, 25]:
        jobs.append((f'LOTO{T}', S(f'LOTO{T}'), [r for r in recs if r['temp'] != T],
                     [r for r in recs if r['temp'] == T], 'temp', None, False, f"{R3}/res_LOTO{T}_s{{}}.pkl"))
    jobs.append(('TRISE', S('TRISE'), recs, trise, 'prof', None, False, f"{R3}/res_TRISE_s{{}}.pkl"))
else:
    assert abs(E.Q_AH - 3.0) < 1e-9
    import lg_data as L
    D = f"{W}/.cache/lg"
    recs = [r for r in L.load_lg() if np.all(np.isfinite(r['soc'])) and len(r['soc']) > 2000
            and r['soc'].min() < 0.7 and abs(np.median(r['T']) - r['temp']) < 8]
    STD = ['UDDS', 'HWFET', 'LA92', 'US06']
    sel = pickle.load(open(f"{W}/.cache/rev/sel_LOCO.pkl", 'rb'))
    sel = dict(model='MLP', feats=sel['feats'])
    tr = [r for r in recs if r['prof'] not in STD]
    te = [r for r in recs if r['prof'] in STD]
    m = pickle.load(open(f"{D}/mask_LG-A.pkl", 'rb'))
    jobs.append(('LG-A', sel, tr, te, 'prof', None, False, f"{D}/res_LG-A_s{{}}.pkl"))
    jobs.append(('LG-AstarE', sel, tr, te, 'prof', m, True, f"{D}/res_LG-AstarE_s{{}}.pkl"))
    for T in sorted(set(r['temp'] for r in recs)):
        jobs.append((f'LG-B{T}', sel, [r for r in recs if r['temp'] != T], [r for r in recs if r['temp'] == T],
                     'temp', None, False, f"{D}/res_LG-B{T}_s{{}}.pkl"))

ONLY = os.environ.get('JOBS')
SEEDS = [int(x) for x in os.environ.get('SEEDS', '0,1,2').split(',')]
for seed in SEEDS:
    for name, sel, trn, tst, gk, m, ef, tf in jobs:
        if ONLY and name not in ONLY.split(','):
            continue
        fo = f"{OUT}/res_{name}_s{seed}.pkl"
        if os.path.exists(fo):
            continue
        tun = pickle.load(open(tf.format(seed), 'rb'))['tuning'] if tf else None
        res = X.run_protocol(name, trn, tst, sel['feats'], gk, model=sel['model'], seed=seed, log=log,
                             with_mhe=False, keep_traces=False, mask=m, ecm_full=ef, tuning=tun, switch=True)
        pickle.dump(res, open(fo, 'wb'))
log(f'REV5 {CELL} DONE')
