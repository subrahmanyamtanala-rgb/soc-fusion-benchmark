"""Run every protocol with the CV-selected regressor; resumable (skips saved results)."""
import os, sys, pickle, warnings
warnings.filterwarnings('ignore')
W = os.environ['CS_WORKDIR']
sys.path.insert(0, f"{W}/results/code")
import numpy as np
import common as C, features as F, experiment as X

recs = C.load_standard()
trise = C.load_trise()
for r in recs + trise:
    d = np.diff(r['t'])
    if (d > 1.5).any():
        print(f"gap note {r['temp']} {r['prof']}: {int((d > 1.5).sum())} gaps, {int(d[d > 1.5].sum())} s, max {int(d.max())} s")
tr = [r for r in recs if r['prof'] in C.TRAIN_P]
te = [r for r in recs if r['prof'] not in C.TRAIN_P]
sel = F.ALL_FEATURES
logf = open(f"{W}/.cache/final2_log.txt", "a")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


jobs = [('LOCO', tr, te, 'prof')]
for T_out in [-20, -10, 0, 10, 25]:
    jobs.append((f'LOTO{T_out}', [r for r in recs if r['temp'] != T_out],
                 [r for r in recs if r['temp'] == T_out], 'temp'))
jobs.append(('TRISE', recs, trise, 'prof'))
for name, trn, tst, gk in jobs:
    out = f"{W}/.cache/final2_{name}.pkl"
    if os.path.exists(out):
        continue
    res = X.run_protocol(name, trn, tst, sel, gk, log=log)
    pickle.dump({k: v for k, v in res.items() if k not in ('model', 'conf')}, open(out, 'wb'))
log('ALL DONE')
