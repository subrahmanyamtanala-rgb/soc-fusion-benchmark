"""Fifth round, LG HG2 side studies; writes .cache/rev5/.
1. Group-held-out split conformal (as side_conformal.py) on LG-A and the six LG-B folds, 3 seeds.
2. ECM with the OCV taken from the C/20 test (mean of the C/20 discharge and charge branches at
   each training temperature; R0, R1, tau fitted on the drive cycles as before), LG-B folds,
   seed 0, with full tuning and the inflation-gated switch. Only training temperatures are used."""
import os, sys, pickle, time, warnings
warnings.filterwarnings('ignore')
W = os.environ['CS_WORKDIR']
os.environ['SOC_QAH'] = '3.0'
os.environ['NUMBA_CACHE_DIR'] = f"{W}/.cache/numba_lg"
sys.path.insert(0, f"{W}/results/code")
import glob
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
threadpool_limits(1)
from sklearn.ensemble import HistGradientBoostingRegressor
import lg_data as L, experiment as X, estimators as E, features as F, ml as M

OUT = f"{W}/.cache/rev5"
os.makedirs(OUT, exist_ok=True)
SCN = ('S0 nominal', 'S3 combined + noise')
recs = [r for r in L.load_lg() if np.all(np.isfinite(r['soc'])) and len(r['soc']) > 2000
        and r['soc'].min() < 0.7 and abs(np.median(r['T']) - r['temp']) < 8]
STD = ['UDDS', 'HWFET', 'LA92', 'US06']
sel = pickle.load(open(f"{W}/.cache/rev/sel_LOCO.pkl", 'rb'))['feats']
tr = [r for r in recs if r['prof'] not in STD]
te = [r for r in recs if r['prof'] in STD]
jobs = [('LG-A', tr, te, 'prof')]
for T in sorted(set(r['temp'] for r in recs)):
    jobs.append((f'LG-B{T}', [r for r in recs if r['temp'] != T], [r for r in recs if r['temp'] == T], 'temp'))


def conformal_part():
    fo = f"{OUT}/lg_side_conformal.pkl"
    if os.path.exists(fo):
        return
    rows, t0 = [], time.time()
    for name, trn, tst, gk in jobs:
        groups = sorted(set(r[gk] for r in trn))
        cal_g = set(groups[1::2])
        ptr = [r for r in trn if r[gk] not in cal_g]
        cal = [r for r in trn if r[gk] in cal_g]
        for seed in (0, 1, 2):
            reg = M.make_model('MLP', seed).fit(np.vstack([X.X_of(r, sel)[::X.STRIDE] for r in ptr]),
                                                np.concatenate([r['soc'][::X.STRIDE] for r in ptr]))
            ids = sorted(r['id'] for r in cal)
            A_ids = set(ids[0::2])
            XA, eA, XB, eB = [], [], [], []
            for r in cal:
                Xr = X.X_of(r, sel)[::3]
                e = np.abs(reg.predict(Xr) - r['soc'][::3])
                (XA if r['id'] in A_ids else XB).append(Xr)
                (eA if r['id'] in A_ids else eB).append(e)
            sig = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=100,
                                                random_state=0).fit(np.vstack(XA), np.log(np.concatenate(eA) + 1e-3))
            sgm = lambda Z: np.exp(sig.predict(Z)) + 1e-3
            sc = np.concatenate(eB) / sgm(np.vstack(XB))
            n = len(sc)
            q = np.quantile(sc, min(1.0, np.ceil((n + 1) * 0.9) / n))
            for scn in SCN:
                for r in tst:
                    Vc, Ic = X.corrupt(r, X.SCENARIOS[scn], 1000 + r['id'])
                    Xc = F.make_features(Vc, Ic, r['T'])
                    Z = np.column_stack([Xc[k] for k in sel])
                    y, h = reg.predict(Z), q * sgm(Z)
                    rows.append(dict(fold=name, group='LG-B' if name.startswith('LG-B') else name, seed=seed,
                                     scenario=scn, temp=r['temp'], prof=r['prof'], n=len(y),
                                     covered=int(np.sum(np.abs(y - r['soc']) <= h)), halfwidth_sum=float(np.sum(h)),
                                     SSE=float(np.sum((np.clip(y, 0, 1) - r['soc']) ** 2)), n_cal_rec=len(cal)))
            print(name, seed, f'q={q:.2f}', f'{time.time() - t0:.0f}s', flush=True)
    pickle.dump(pd.DataFrame(rows), open(fo, 'wb'))


def c20_ocv():
    """OCV(s) per temperature from the C/20 test: mean of discharge and charge branches."""
    out = {}
    for dname, T in L.TEMPS.items():
        f = sorted(glob.glob(f"{L.DL}/{dname}/*C20DisCh.csv"))[0]
        r = L.load_csv(f)
        s = 1 + r['Ah'] / L.Q_LG
        d, c = r['I'] < -0.05, r['I'] > 0.05
        grid = np.linspace(max(s[d].min(), s[c].min()) + 0.005, min(s[d].max(), s[c].max(), 1.0) - 0.002, 400)
        od = np.interp(grid, *zip(*sorted(zip(s[d], r['V'][d]))))
        oc = np.interp(grid, *zip(*sorted(zip(s[c], r['V'][c]))))
        out[T] = (grid, 0.5 * (od + oc))
    return out


OCV = None


def ecm_c20(train, temps):
    params = []
    for t in temps:
        rr = [r for r in train if r['temp'] == t]
        g, o = OCV[t]
        cc, *_ = np.linalg.lstsq(E.ocv_basis(g), o, rcond=None)
        best = None
        for tau in (10, 20, 40, 80, 160, 320):
            a = np.exp(-E.DT / tau)
            A, y = [], []
            for r in rr:
                st = slice(None, None, 2)
                A.append(np.column_stack([r['I'][st], E._filt(r['I'], a)[st]]))
                y.append((r['V'] - E.ocv_basis(r['soc']) @ cc)[st])
            A, y = np.vstack(A), np.concatenate(y)
            th, *_ = np.linalg.lstsq(A, y, rcond=None)
            rmse = np.sqrt(np.mean((A @ th - y) ** 2))
            if best is None or rmse < best['rmse']:
                best = dict(tau=float(tau), c=cc, R0=th[0], R1=th[1], rmse=rmse,
                            Tm=float(np.mean(np.concatenate([r['T'] for r in rr]))))
        params.append(best)
    return params


def c20_part():
    global OCV
    OCV = c20_ocv()
    for name, trn, tst, gk in jobs[1:]:
        fo = f"{OUT}/res_{name}-C20_s0.pkl"
        if os.path.exists(fo):
            continue
        res = X.run_protocol(name + '-C20', trn, tst, sel, gk, model='MLP', seed=0, log=print, with_mhe=False,
                             keep_traces=False, switch=True, ecm_params=ecm_c20)
        pickle.dump(res, open(fo, 'wb'))


if __name__ == '__main__':
    conformal_part()
    c20_part()
    print('SIDE_LG5 DONE')
