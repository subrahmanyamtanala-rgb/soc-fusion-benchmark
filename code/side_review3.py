"""Third review, seed-0 analyses re-using stored regressor outputs (.cache/rev traces):
 (a) hybrid EKF with a non-diagonal measurement covariance for fixed rho in {-0.6,...,0.6};
 (b) sensitivity of the filters to ECM parameter errors (R0, R1 x0.8/x1.2; OCV +-10 mV);
 (c) CP-MHE with 2, 5 and 10 Gauss-Newton iterations per step (Protocol A, S3);
 (d) posterior standard deviation of the current-offset state (practical identifiability).
Writes .cache/rev3/side_review3.pkl."""
import os, sys, pickle, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from numba import njit
W = os.environ['CS_WORKDIR']
sys.path.insert(0, f"{W}/results/code")
import common as C, experiment as X, estimators as E
from side_review2 import ekf_corr

OUT = f"{W}/.cache/rev3/side_review3.pkl"


@njit(cache=True)
def ekf_aug_P(V, I, Cc, R0, R1, TAU, Bg, dBg, y, sig, s0, q_s, q_v, q_b, r_v, p0s, p0v, p0b):
    """Hybrid EKF as in estimators.ekf_aug, also returning the posterior std of the offset."""
    n = len(V)
    x = np.array([s0, 0.0, 0.0])
    P = np.diag(np.array([p0s, p0v, p0b]))
    q = np.array([q_s, q_v, q_b])
    out = np.empty(n)
    sb = np.empty(n)
    for k in range(n):
        if k > 0:
            a = np.exp(-1.0 / TAU[k - 1])
            x, P = E._aug_predict(x, P, I[k - 1], a, R1[k - 1], q)
        o, d = E._ocv(x[0], Cc[k], Bg, dBg)
        h = o + R0[k] * (I[k] - x[2]) + x[1]
        H = np.array([d, 1.0, -R0[k]])
        x, P = E._scalar_update(x, P, H, V[k] - h, r_v)
        H2 = np.array([1.0, 0.0, 0.0])
        x, P = E._scalar_update(x, P, H2, y[k] - x[0], sig[k] ** 2)
        x, P = E._clamp_decorrelate(x, P)
        out[k] = x[0]
        sb[k] = np.sqrt(max(P[2, 2], 0.0))
    return out, sb


class Scaled:
    def __init__(self, t, kR0=1.0, kR1=1.0, dV=0.0):
        self.t, self.kR0, self.kR1, self.dV = t, kR0, kR1, dV
        self.T = t.T

    def series(self, T):
        c, R0, R1, TAU = self.t.series(T)
        return c + self.dV, R0 * self.kR0, R1 * self.kR1, TAU   # B-spline basis sums to 1: shift = +dV


def sse(e, s):
    return float(np.sum((np.clip(e, 0, 1) - s) ** 2))


def run():
    t0 = time.time()
    recs = C.load_standard()
    trise = C.load_trise()
    tr = [r for r in recs if r['prof'] in C.TRAIN_P]
    te = [r for r in recs if r['prof'] not in C.TRAIN_P]
    jobs = [('LOCO', 'LOCO', tr, te)]
    for T in [-20, -10, 0, 10, 25]:
        jobs.append((f'LOTO{T}', 'LOTO', [r for r in recs if r['temp'] != T], [r for r in recs if r['temp'] == T]))
    jobs.append(('TRISE', 'TRISE', recs, trise))
    rho_rows, ecm_rows, mhe_rows, obs_rows = [], [], [], []
    for name, grp, trn, tst in jobs:
        res = pickle.load(open(f"{W}/.cache/rev/res_{name}_s0.pkl", 'rb'))
        temps = sorted(set(r['temp'] for r in trn))
        params = [E.identify_ecm([r for r in trn if r['temp'] == t]) for t in temps]
        table = E.ECMTable(params)
        tun = res['tuning']
        kc, ke, kb = tun['conformal'], tun['ekf'], tun['ekf_b']
        for scn in ('S0 nominal', 'S3 combined + noise'):
            sc = X.SCENARIOS[scn]
            for r in tst:
                tr_ = res['traces'][(scn, r['temp'], r['prof'])]
                y, h, s = tr_['ml'], tr_['h'], r['soc']
                Vc, Ic = X.corrupt(r, sc, 1000 + r['id'])
                s0 = s[0] + sc['ds0']
                sig = kc['kappa'] * h
                Cc, R0, R1, TAU = table.series(r['T'])
                rv = X.rv_of(table, params, r['T'])
                for rho in (-0.6, -0.3, 0.0, 0.3, 0.6):
                    o = ekf_corr(Vc, Ic, Cc, R0, R1, TAU, E.B_GRID, E.DB_GRID, y, sig, s0, X.QS, X.QV,
                                 kc['q_b'], rv, rho, X.P0['p0s'], X.P0['p0v'], X.P0['p0b'])
                    rho_rows.append(dict(fold=name, group=grp, scenario=scn, temp=r['temp'], prof=r['prof'],
                                         n=len(s), rho=rho, SSE=sse(o, s)))
                if grp == 'LOCO':
                    for lab, tb in (('nominal', table), ('R0 x0.8', Scaled(table, kR0=0.8)), ('R0 x1.2', Scaled(table, kR0=1.2)),
                                    ('R1 x0.8', Scaled(table, kR1=0.8)), ('R1 x1.2', Scaled(table, kR1=1.2)),
                                    ('OCV -10 mV', Scaled(table, dV=-0.01)), ('OCV +10 mV', Scaled(table, dV=0.01))):
                        est = {
                            'ECM-EKF': X.ekf_plain(Vc, Ic, r['T'], tb, params, s0, ke['rv_scale'], ke['q_s'])[0],
                            'ECM-EKF + bias state': X.ekf_plain(Vc, Ic, r['T'], tb, params, s0, kb['rv_scale'], kb['q_s'], kb['q_b'])[0],
                            'Hybrid EKF, conformal weight': X.hybrid_ekf(Vc, Ic, r['T'], tb, params, y, sig, s0, kc['q_b'])[0],
                            'Hybrid EKF, adaptive conformal': X.hybrid_adapt(Vc, Ic, r['T'], tb, params, y, sig, s0, kc['q_b'])[0],
                        }
                        for en, e in est.items():
                            ecm_rows.append(dict(scenario=scn, perturbation=lab, estimator=en, temp=r['temp'],
                                                 prof=r['prof'], n=len(s), SSE=sse(e, s)))
                    if scn == 'S3 combined + noise':
                        outs = {}
                        for ngn in (2, 5, 10):
                            tm = time.time()
                            o = E.mhe_aug(Vc, Ic, Cc, R0, R1, TAU, E.B_GRID, E.DB_GRID, y, sig, s0, X.QS, X.QV,
                                          max(kc['q_b'], 1e-16), rv, X.P0['p0s'], X.P0['p0v'], X.P0['p0b'],
                                          X.MHE_N, X.MHE_HUBER, ngn)[0]
                            outs[ngn] = o
                            mhe_rows.append(dict(temp=r['temp'], prof=r['prof'], n=len(s), n_gn=ngn, SSE=sse(o, s),
                                                 sec=time.time() - tm))
                        for ngn in (2, 5):
                            mhe_rows[-3 + (0 if ngn == 2 else 1)]['maxdiff_vs10_pp'] = float(100 * np.max(np.abs(outs[ngn] - outs[10])))
                    if scn == 'S0 nominal':
                        for scn2 in ('S2 current offset +0.1 A',):
                            Vb, Ib = X.corrupt(r, X.SCENARIOS[scn2], 1000 + r['id'])
                            y2 = res['traces'][(scn2, r['temp'], r['prof'])]['ml']
                            h2 = res['traces'][(scn2, r['temp'], r['prof'])]['h']
                            o, sb = ekf_aug_P(Vb, Ib, Cc, R0, R1, TAU, E.B_GRID, E.DB_GRID, y2, kc['kappa'] * h2, s[0],
                                              X.QS, X.QV, max(kc['q_b'], 1e-16), rv, X.P0['p0s'], X.P0['p0v'], X.P0['p0b'])
                            I = r['I']
                            act = np.abs(I) > 0.05
                            first = np.argmax(act) if act.any() else 0
                            obs_rows.append(dict(temp=r['temp'], prof=r['prof'], n=len(s),
                                                 sd_b_start=float(sb[0]), sd_b_end_initial_rest=float(sb[max(first - 1, 0)]),
                                                 sd_b_after_600s_load=float(sb[min(first + 600, len(sb) - 1)]),
                                                 sd_b_end=float(sb[-1]), initial_rest_s=int(first)))
        print(name, f'{time.time() - t0:.0f}s', flush=True)
    out = dict(rho=pd.DataFrame(rho_rows), ecm=pd.DataFrame(ecm_rows), mhe=pd.DataFrame(mhe_rows), obs=pd.DataFrame(obs_rows))
    pickle.dump(out, open(OUT, 'wb'))
    print('review3 done', flush=True)
    return out


if __name__ == '__main__' or not os.path.exists(OUT):
    out = run()
