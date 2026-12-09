"""Second review round (seed 0 of every fold, re-using stored regressor outputs):
 (1) cross-correlation of regressor error and ECM voltage residual (training OOF and test),
     and a hybrid EKF with a non-diagonal measurement covariance (rho from training);
 (2) sensitivity of the adaptive weighting to the forgetting factor and the inflation cap;
 (3) error by operating region (interpolated rest, measured rest, discharge, charge/regen),
     recording-wise RMSE and absolute-error quantiles;
 (4) Protocol A with training samples that repeat held-out cycle segments removed.
Writes .cache/rev/side_review2.pkl."""
import os, sys, pickle, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from numba import njit
W = os.environ['CS_WORKDIR']
sys.path.insert(0, f"{W}/results/code")
import common as C, experiment as X, estimators as E, ml as M

D = f"{W}/.cache/rev"
OUT = f"{D}/side_review2.pkl"


@njit(cache=True)
def ekf_corr(V, I, Cc, R0, R1, TAU, Bg, dBg, y, sig, s0, q_s, q_v, q_b, r_v, rho, p0s, p0v, p0b):
    """Hybrid EKF with one joint update of [voltage, pseudo-SoC] and a non-diagonal
    measurement covariance R = [[r_v, c], [c, sig^2]], c = rho * sqrt(r_v) * sig."""
    n = len(V)
    x = np.array([s0, 0.0, 0.0])
    P = np.diag(np.array([p0s, p0v, p0b]))
    q = np.array([q_s, q_v, q_b])
    out = np.empty(n)
    for k in range(n):
        if k > 0:
            a = np.exp(-1.0 / TAU[k - 1])
            x, P = E._aug_predict(x, P, I[k - 1], a, R1[k - 1], q)
        o, d = E._ocv(x[0], Cc[k], Bg, dBg)
        h = o + R0[k] * (I[k] - x[2]) + x[1]
        H = np.zeros((2, 3))
        H[0, 0] = d
        H[0, 1] = 1.0
        H[0, 2] = -R0[k]
        H[1, 0] = 1.0
        e = np.array([V[k] - h, y[k] - x[0]])
        c = rho * np.sqrt(r_v) * sig[k]
        Rm = np.array([[r_v, c], [c, sig[k] ** 2]])
        S = H @ P @ H.T + Rm
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ e
        P = P - K @ H @ P
        P = 0.5 * (P + P.T)
        x, P = E._clamp_decorrelate(x, P)
        out[k] = x[0]
    return out


def vres(r, table):
    """ECM voltage residual with the reference SoC and the measured current."""
    Cc, R0, R1, TAU = table.series(r['T'])
    v1 = np.zeros(len(r['I']))
    for k in range(1, len(v1)):
        a = np.exp(-1.0 / TAU[k - 1])
        v1[k] = a * v1[k - 1] + R1[k - 1] * (1 - a) * r['I'][k - 1]
    ocv = np.einsum('ij,ij->i', E.ocv_basis(np.clip(r['soc'], 0, 1)), Cc)
    return r['V'] - (ocv + R0 * r['I'] + v1)


def sse(e, s):
    return float(np.sum((np.clip(e, 0, 1) - s) ** 2))


def regions(r):
    I = r['I']
    filled = r.get('filled', np.zeros(len(I), bool))
    reg = np.full(len(I), 'discharge', dtype=object)
    reg[I > 0.05] = 'charge (regen)'
    rest = np.abs(I) <= 0.05
    reg[rest & ~filled] = 'rest, measured'
    reg[rest & filled] = 'rest, interpolated'
    reg[filled & ~rest] = 'rest, interpolated'
    return reg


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
    LAMS = (1 / 60, 1 / 300, 1 / 600, 1 / 1800, 1 / 3600)
    AMAXS = (10.0, 100.0, 1000.0)
    SCN = ('S0 nominal', 'S3 combined + noise')
    corr_rows, fus_rows, ad_rows, reg_rows, q_rows = [], [], [], [], []
    for name, grp, trn, tst, gk in jobs:
        sel = pickle.load(open(f"{D}/sel_{name}.pkl", 'rb'))
        res = pickle.load(open(f"{D}/res_{name}_s0.pkl", 'rb'))
        temps = sorted(set(r['temp'] for r in trn))
        params = [E.identify_ecm([r for r in trn if r['temp'] == t]) for t in temps]
        table = E.ECMTable(params)
        kc = res['tuning']['conformal']
        # (1) training-side correlation from out-of-fold regressor errors
        oof = X.oof_predictions(trn, sel['feats'], gk, sel['model'], 0)
        eml = np.concatenate([oof[r['id']] - r['soc'] for r in trn])
        ev = np.concatenate([vres(r, table) for r in trn])
        rho_tr = float(np.corrcoef(eml, ev)[0, 1])
        for sc in SCN:
            for r in tst:
                tr_ = res['traces'][(sc, r['temp'], r['prof'])]
                y, h, s = tr_['ml'], tr_['h'], r['soc']
                if sc == 'S0 nominal':
                    e1, e2 = y - s, vres(r, table)
                    corr_rows.append(dict(fold=name, group=grp, temp=r['temp'], prof=r['prof'], n=len(s),
                                          rho_test=float(np.corrcoef(e1, e2)[0, 1]), rho_train=rho_tr))
                    rg = regions(r)
                    for en in ('Coulomb counting', 'ECM-EKF', 'ECM-EKF + bias state', 'ML only',
                               'CC+ML KF (conformal)', 'Hybrid EKF, constant weight', 'Hybrid EKF, conformal weight',
                               'Hybrid EKF, adaptive conformal', 'CP-MHE'):
                        if en not in tr_:
                            continue
                        for scn2 in SCN:
                            t2 = res['traces'][(scn2, r['temp'], r['prof'])]
                            err = np.clip(t2[en].astype(float), 0, 1) - s
                            for g in np.unique(rg):
                                m = rg == g
                                reg_rows.append(dict(group=grp, scenario=scn2, estimator=en, region=g,
                                                     temp=r['temp'], prof=r['prof'], n=int(m.sum()),
                                                     SSE=float(np.sum(err[m] ** 2)),
                                                     MaxAE=float(100 * np.abs(err[m]).max())))
                            q_rows.append(dict(group=grp, scenario=scn2, estimator=en, temp=r['temp'],
                                               prof=r['prof'], err=np.abs(err).astype(np.float32)))
                Vc, Ic = X.corrupt(r, X.SCENARIOS[sc], 1000 + r['id'])
                s0 = s[0] + X.SCENARIOS[sc]['ds0']
                Cc, R0, R1, TAU = table.series(r['T'])
                rv = X.rv_of(table, params, r['T'])
                sig = kc['kappa'] * h
                base = E.ekf_aug(Vc, Ic, Cc, R0, R1, TAU, E.B_GRID, E.DB_GRID, y, sig, s0, True, True,
                                 X.QS, X.QV, kc['q_b'], rv, X.P0['p0s'], X.P0['p0v'], X.P0['p0b'])[0]
                cor = ekf_corr(Vc, Ic, Cc, R0, R1, TAU, E.B_GRID, E.DB_GRID, y, sig, s0, X.QS, X.QV,
                               max(kc['q_b'], 0.0), rv, rho_tr, X.P0['p0s'], X.P0['p0v'], X.P0['p0b'])
                fus_rows.append(dict(fold=name, group=grp, scenario=sc, temp=r['temp'], prof=r['prof'], n=len(s),
                                     SSE_diag=sse(base, s), SSE_corr=sse(cor, s), rho=rho_tr))
                # (2) adaptive-weighting sensitivity
                for lam in LAMS:
                    for amax in AMAXS:
                        o, b, av, ay = E.ekf_aug_adapt(Vc, Ic, Cc, R0, R1, TAU, E.B_GRID, E.DB_GRID, y, sig, s0,
                                                       X.QS, X.QV, kc['q_b'], rv, X.P0['p0s'], X.P0['p0v'],
                                                       X.P0['p0b'], lam, amax)
                        ad_rows.append(dict(fold=name, group=grp, scenario=sc, temp=r['temp'], prof=r['prof'],
                                            n=len(s), lam=lam, amax=amax, SSE=sse(o, s),
                                            MaxAE=float(100 * np.abs(np.clip(o, 0, 1) - s).max()),
                                            mean_av=float(av.mean()), mean_ay=float(ay.mean())))
        print(name, f'rho_train={rho_tr:+.3f}', f'{time.time() - t0:.0f}s', flush=True)

    # (4) Protocol A without training samples that repeat held-out cycle segments
    test_I = {}
    for r in te:
        test_I.setdefault(r['temp'], []).append(r['I'][~r['filled']])
    L = 120
    masked = []
    for r in tr:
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
        hit = act & (np.sqrt(np.maximum(best, 0)) < 0.1 * np.sqrt((A ** 2).mean(1)))
        for i in idx[hit]:
            keep[i:i + L] = False
        masked.append(keep)
    frac_removed = 1 - np.concatenate(masked).mean()
    sel = pickle.load(open(f"{D}/sel_LOCO.pkl", 'rb'))
    ov_rows = []
    for seed in (0, 1, 2):
        for variant in ('all training samples', 'overlapping segments removed'):
            Xs, ys = [], []
            for r, keep in zip(tr, masked):
                m = np.ones(len(keep), bool) if variant.startswith('all') else keep
                ii = np.where(m)[0][::X.STRIDE]
                Xs.append(X.X_of(r, sel['feats'])[ii])
                ys.append(r['soc'][ii])
            reg = M.make_model(sel['model'], seed).fit(np.vstack(Xs), np.concatenate(ys))
            for r in te:
                yp = reg.predict(X.X_of(r, sel['feats']))
                ov_rows.append(dict(seed=seed, variant=variant, temp=r['temp'], prof=r['prof'], n=len(yp),
                                    SSE=sse(yp, r['soc'])))
        print('overlap seed', seed, f'{time.time() - t0:.0f}s', flush=True)
    out = dict(corr=pd.DataFrame(corr_rows), fusion=pd.DataFrame(fus_rows), adapt=pd.DataFrame(ad_rows),
               regions=pd.DataFrame(reg_rows), errs=q_rows, overlap=pd.DataFrame(ov_rows),
               frac_removed=frac_removed)
    pickle.dump(out, open(OUT, 'wb'))
    print('review2 done', f'{time.time() - t0:.0f}s', flush=True)
    return out


if __name__ == '__main__' or not os.path.exists(OUT):
    out = run()
