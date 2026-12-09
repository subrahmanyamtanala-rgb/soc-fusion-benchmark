"""Revision runs: nested selection per fold, then three seeds per protocol. Resumable."""
import os, sys, pickle, warnings, time
warnings.filterwarnings('ignore')
W = os.environ['CS_WORKDIR']
sys.path.insert(0, f"{W}/results/code")
import numpy as np
import common as C, features as F, experiment as X, selection as S

OUT = f"{W}/.cache/rev"
os.makedirs(OUT, exist_ok=True)
SEEDS = (0, 1, 2)
recs = C.load_standard()
trise = C.load_trise()
tr = [r for r in recs if r['prof'] in C.TRAIN_P]
te = [r for r in recs if r['prof'] not in C.TRAIN_P]
logf = open(f"{OUT}/log.txt", "a")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


jobs = [('LOCO', tr, te, 'prof')]
for T_out in [-20, -10, 0, 10, 25]:
    jobs.append((f'LOTO{T_out}', [r for r in recs if r['temp'] != T_out],
                 [r for r in recs if r['temp'] == T_out], 'temp'))
jobs.append(('TRISE', recs, trise, 'prof'))
only = os.environ.get('REV_ONLY')
for name, trn, tst, gk in jobs:
    if only and name not in only.split(','):
        continue
    fsel = f"{OUT}/sel_{name}.pkl"
    if not os.path.exists(fsel):
        t0 = time.time()
        log(f'[{name}] nested selection ...')
        sel = S.select(trn, gk, log=log)
        pickle.dump(sel, open(fsel, 'wb'))
        log(f'[{name}] selected {sel["model"]} k={sel["k"]} ({time.time() - t0:.0f}s)')
    sel = pickle.load(open(fsel, 'rb'))
    for seed in SEEDS:
        fo = f"{OUT}/res_{name}_s{seed}.pkl"
        if os.path.exists(fo):
            continue
        res = X.run_protocol(name, trn, tst, sel['feats'], gk, model=sel['model'], seed=seed, log=log,
                             with_mhe=(seed == 0), keep_traces=(seed == 0))
        pickle.dump(res, open(fo, 'wb'))
log('ALL DONE')
