"""Third review: a conformal construction with an independent, group-held-out calibration set.
For each fold and seed, the training recordings are split by group (profile in Protocols A and C,
temperature in B; alternate groups in sorted order go to calibration). The predictor is trained on
the proper-training groups only. On the calibration recordings its residuals are split again by
recording: one half fits the difficulty model, the other gives the conformal quantile. Coverage and
half-width are then measured on the test recordings under S0 and S3, per sample and per recording.
Writes .cache/rev3/side_conformal.pkl."""
import os, sys, pickle, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
W = os.environ['CS_WORKDIR']
sys.path.insert(0, f"{W}/results/code")
import common as C, experiment as X, features as F, ml as M

OUT = f"{W}/.cache/rev3/side_conformal.pkl"
SCN = ('S0 nominal', 'S3 combined + noise')


def run():
    t0 = time.time()
    recs = C.load_standard()
    trise = C.load_trise()
    tr = [r for r in recs if r['prof'] in C.TRAIN_P]
    te = [r for r in recs if r['prof'] not in C.TRAIN_P]
    jobs = [('LOCO', 'LOCO', tr, te, 'prof')]
    for T in [-20, -10, 0, 10, 25]:
        jobs.append((f'LOTO{T}', 'LOTO', [r for r in recs if r['temp'] != T], [r for r in recs if r['temp'] == T], 'temp'))
    jobs.append(('TRISE', 'TRISE', recs, trise, 'prof'))
    feats_cache = {}
    PART = OUT + '.part'
    rows = pickle.load(open(PART, 'rb')) if os.path.exists(PART) else []
    done = {(r['fold'], r['seed']) for r in rows}
    for name, grp, trn, tst, gk in jobs:
        sel = pickle.load(open(f"{W}/.cache/rev/sel_{name}.pkl", 'rb'))
        groups = sorted(set(r[gk] for r in trn))
        cal_g = set(groups[1::2])
        ptr = [r for r in trn if r[gk] not in cal_g]
        cal = [r for r in trn if r[gk] in cal_g]
        for seed in (0, 1, 2):
            if (name, seed) in done:
                continue
            reg = M.make_model(sel['model'], seed).fit(
                np.vstack([X.X_of(r, sel['feats'])[::X.STRIDE] for r in ptr]),
                np.concatenate([r['soc'][::X.STRIDE] for r in ptr]))
            ids = sorted(r['id'] for r in cal)
            A_ids = set(ids[0::2])
            XA, eA, XB, eB = [], [], [], []
            for r in cal:
                Xr = X.X_of(r, sel['feats'])[::3]
                e = np.abs(reg.predict(Xr) - r['soc'][::3])
                if r['id'] in A_ids:
                    XA.append(Xr); eA.append(e)
                else:
                    XB.append(Xr); eB.append(e)
            sig = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=100,
                                                random_state=0).fit(np.vstack(XA), np.log(np.concatenate(eA) + 1e-3))
            sgm = lambda Z: np.exp(sig.predict(Z)) + 1e-3
            sc = np.concatenate(eB) / sgm(np.vstack(XB))
            n = len(sc)
            q = np.quantile(sc, min(1.0, np.ceil((n + 1) * 0.9) / n))
            for scn in SCN:
                for r in tst:
                    key = (scn, r['id'])
                    if key not in feats_cache:
                        Vc, Ic = X.corrupt(r, X.SCENARIOS[scn], 1000 + r['id'])
                        Xc = F.make_features(Vc, Ic, r['T'])
                        feats_cache[key] = Xc
                    Xc = feats_cache[key]
                    Z = np.column_stack([Xc[k] for k in sel['feats']])
                    y = reg.predict(Z)
                    h = q * sgm(Z)
                    rows.append(dict(fold=name, group=grp, seed=seed, scenario=scn, temp=r['temp'], prof=r['prof'],
                                     n=len(y), covered=int(np.sum(np.abs(y - r['soc']) <= h)),
                                     halfwidth_sum=float(np.sum(h)), SSE=float(np.sum((np.clip(y, 0, 1) - r['soc']) ** 2)),
                                     n_cal_rec=len(cal), n_cal_samples=n))
            pickle.dump(rows, open(PART, 'wb'))
            print(name, seed, f'q={q:.2f}', f'{time.time() - t0:.0f}s', flush=True)
    out = pd.DataFrame(rows)
    pickle.dump(out, open(OUT, 'wb'))
    return out


from threadpoolctl import threadpool_limits
threadpool_limits(1)
if __name__ == '__main__' or not os.path.exists(OUT):
    out = run()
