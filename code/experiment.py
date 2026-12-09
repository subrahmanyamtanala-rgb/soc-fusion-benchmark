"""End-to-end protocol (revision): regressor -> conformal -> physics-anchored fusion,
evaluated on held-out recordings under sensor disturbances.  Every fitted, calibrated or
tuned quantity uses the training recordings of the fold only."""
import time
import numpy as np
import pandas as pd
import features as F
import ml as M
import estimators as E

SCENARIOS = {
    'S0 nominal': dict(ds0=0.0, bias=0.0, nV=0.0, nI=0.0),
    'S1 init. error -20%': dict(ds0=-0.2, bias=0.0, nV=0.0, nI=0.0),
    'S2 current offset +0.1 A': dict(ds0=0.0, bias=0.1, nV=0.0, nI=0.0),
    'S3 combined + noise': dict(ds0=-0.2, bias=0.1, nV=0.005, nI=0.05),
}
MHE_N, MHE_HUBER, MHE_GN = 20, 2.0, 2
P0 = dict(p0s=0.04, p0v=1e-4, p0b=0.01)
QS, QV = 1e-10, 1e-6
KAPPAS = (0.5, 1, 2, 4, 8, 16, 32, 64)
QBS = (0.0, 1e-12)
EKF_RV_SCALES = (0.25, 1.0, 4.0)
EKF_QS = (1e-10, 1e-8)
EKF_QB = (1e-12, 1e-10, 1e-8)
ADAPT_LAM, ADAPT_AMAX = 1.0 / 600.0, 100.0   # fixed a priori, not tuned
STRIDE = 4
TRAIN_SCS = [dict(ds0=0.0, bias=0.0, nV=0.0, nI=0.0), dict(ds0=-0.2, bias=0.1, nV=0.0, nI=0.0)]


def X_of(r, fl, X=None):
    X = r['X'] if X is None else X
    return np.column_stack([X[k] for k in fl])


def corrupt(r, sc, seed):
    rng = np.random.default_rng(seed)
    V = r['V'] * (1 + sc.get('gV', 0.0)) + sc.get('bV', 0.0) + sc['nV'] * rng.standard_normal(len(r['V']))
    I = r['I'] * (1 + sc.get('gI', 0.0)) + sc['bias'] + sc['nI'] * rng.standard_normal(len(r['I']))
    return V, I


def _rows(r, mask):
    return np.arange(len(r['soc'])) if mask is None else np.where(mask[r['id']])[0]


def oof_predictions(train, sel, group_key, model, seed, mask=None):
    keys = sorted(set(r[group_key] for r in train))
    out = {}
    for g in keys:
        fit = [r for r in train if r[group_key] != g]
        Xf = np.vstack([X_of(r, sel)[_rows(r, mask)[::STRIDE]] for r in fit])
        yf = np.concatenate([r['soc'][_rows(r, mask)[::STRIDE]] for r in fit])
        m = M.make_model(model, seed).fit(Xf, yf)
        for r in train:
            if r[group_key] == g:
                out[r['id']] = m.predict(X_of(r, sel))
    return out


def rv_of(table, params, T):
    p = sorted(params, key=lambda d: d['Tm'])
    return max(np.interp(np.clip(np.mean(T), table.T[0], table.T[-1]), table.T,
                         [q['rmse'] for q in p]), 5e-3) ** 2


def ekf_plain(Vc, Ic, T, table, params, s0, rv_scale, qs, qb=None):
    """Voltage-only ECM-EKF; with qb given, the current-offset state is included."""
    C, R0, R1, TAU = table.series(T)
    rv = rv_of(table, params, T) * rv_scale
    z = np.zeros(len(Vc))
    return E.ekf_aug(Vc, Ic, C, R0, R1, TAU, E.B_GRID, E.DB_GRID, z, z + 1, s0, False, qb is not None,
                     qs, QV, 0.0 if qb is None else qb, rv, P0['p0s'], P0['p0v'], P0['p0b'])


def hybrid_ekf(Vc, Ic, T, table, params, y, sig, s0, qb):
    C, R0, R1, TAU = table.series(T)
    rv = rv_of(table, params, T)
    return E.ekf_aug(Vc, Ic, C, R0, R1, TAU, E.B_GRID, E.DB_GRID, y, sig, s0, True, True,
                     QS, QV, qb, rv, P0['p0s'], P0['p0v'], P0['p0b'])


def hybrid_adapt(Vc, Ic, T, table, params, y, sig, s0, qb):
    C, R0, R1, TAU = table.series(T)
    rv = rv_of(table, params, T)
    return E.ekf_aug_adapt(Vc, Ic, C, R0, R1, TAU, E.B_GRID, E.DB_GRID, y, sig, s0,
                           QS, QV, qb, rv, P0['p0s'], P0['p0v'], P0['p0b'], ADAPT_LAM, ADAPT_AMAX)


def cp_mhe(Vc, Ic, T, table, params, y, sig, s0, qb):
    C, R0, R1, TAU = table.series(T)
    rv = rv_of(table, params, T)
    return E.mhe_aug(Vc, Ic, C, R0, R1, TAU, E.B_GRID, E.DB_GRID, y, sig, s0, QS, QV, max(qb, 1e-16), rv,
                     P0['p0s'], P0['p0v'], P0['p0b'], MHE_N, MHE_HUBER, MHE_GN)


def _rmse_pooled(pairs):
    se = sum(np.sum((e - s) ** 2) for e, s in pairs)
    n = sum(len(s) for _, s in pairs)
    return np.sqrt(se / n)


def tune(train, oof, conf, sel, rmse_oof, table, params):
    """Grid search on TRAINING recordings (out-of-fold regressor outputs); objective =
    mean of the pooled RMSE under nominal sensors and under S1+S2.  The same objective and
    data are used for the hybrid weights (conformal and constant) and for the noise
    settings of the two voltage-only EKF baselines."""
    caches = []
    for sc in TRAIN_SCS:
        cache = []
        for r in train:
            Vc, Ic = corrupt(r, sc, 0)
            Xc = F.make_features(Vc, Ic, r['T'])
            h = conf.halfwidth(np.column_stack([Xc[k] for k in sel]))
            cache.append((Vc, Ic, r['T'], oof[r['id']], h, r['soc'], r['soc'][0] + sc['ds0']))
        caches.append(cache)
    best, grid = {}, []

    def search(kind, combos, fn):
        best[kind] = (np.inf, None)
        for cfg in combos:
            rm = float(np.mean([_rmse_pooled([(np.clip(fn(c, cfg), 0, 1), c[5]) for c in cache])
                                for cache in caches]))
            grid.append(dict(kind=kind, **cfg, rmse_pct=100 * rm))
            if rm < best[kind][0]:
                best[kind] = (rm, cfg)

    combos = [dict(kappa=k, q_b=q) for k in KAPPAS for q in QBS]
    search('conformal', combos,
           lambda c, g: hybrid_ekf(c[0], c[1], c[2], table, params, c[3], g['kappa'] * c[4], c[6], g['q_b'])[0])
    search('constant', combos,
           lambda c, g: hybrid_ekf(c[0], c[1], c[2], table, params, c[3],
                                   np.full(len(c[3]), g['kappa'] * rmse_oof), c[6], g['q_b'])[0])
    search('ekf', [dict(rv_scale=a, q_s=b) for a in EKF_RV_SCALES for b in EKF_QS],
           lambda c, g: ekf_plain(c[0], c[1], c[2], table, params, c[6], g['rv_scale'], g['q_s'])[0])
    search('ekf_b', [dict(rv_scale=a, q_s=b, q_b=d) for a in EKF_RV_SCALES for b in EKF_QS for d in EKF_QB],
           lambda c, g: ekf_plain(c[0], c[1], c[2], table, params, c[6], g['rv_scale'], g['q_s'], g['q_b'])[0])
    return best, pd.DataFrame(grid)


def regions_of(r):
    I = r['I']
    filled = r.get('filled', np.zeros(len(I), bool))
    reg = np.full(len(I), 'discharge', dtype=object)
    reg[I > 0.05] = 'charge (regen)'
    reg[np.abs(I) <= 0.05] = 'rest, measured'
    reg[filled] = 'rest, interpolated'
    return reg


SWITCH_THETAS = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0, np.inf)


def gated(ha, cc, a_v, theta):
    """Inflation-gated estimator: the adaptive hybrid, replaced by CC + learned SoC whenever the
    running voltage-channel inflation factor (label-free) exceeds theta."""
    return np.where(a_v > theta, cc, ha)


def select_switch(train, oof, conf, sel, temps, params, kc, mask=None):
    """Nested, label-using on TRAINING recordings only: for each training temperature t, the ECM
    table is rebuilt without t, so that the adaptive hybrid on recordings at t sees an
    interpolated (interior t) or extrapolated (edge t) table, as a test recording would. theta
    minimises the pooled RMSE of the gated estimator over these inner runs (train scenarios)."""
    store = []
    for t in temps:
        pin = [p for tt, p in zip(temps, params) if tt != t]
        if len(pin) < 2:
            continue
        tab = E.ECMTable(pin)
        for sc in TRAIN_SCS:
            for r in train:
                if r['temp'] != t:
                    continue
                Vc, Ic = corrupt(r, sc, 0)
                Xc = F.make_features(Vc, Ic, r['T'])
                h = conf.halfwidth(np.column_stack([Xc[k] for k in sel]))
                y = oof[r['id']]
                s0 = r['soc'][0] + sc['ds0']
                ha, _, a_v, _ = hybrid_adapt(Vc, Ic, r['T'], tab, pin, y, kc['kappa'] * h, s0, kc['q_b'])
                cc = E.kf_fusion(Ic, y, kc['kappa'] * h, s0, QS, kc['q_b'], P0['p0s'], P0['p0b'], True)[0]
                store.append((ha, cc, a_v, r['soc']))
    res = {}
    for th in SWITCH_THETAS:
        res[th] = _rmse_pooled([(np.clip(gated(a, c, v, th), 0, 1), s) for a, c, v, s in store])
    best = min(res, key=res.get)
    return best, res


def run_protocol(name, train, test, sel, group_key, model='MLP', seed=0, log=print,
                 scenarios=SCENARIOS, with_mhe=True, keep_traces=True, mask=None, ecm_full=False,
                 tuning=None, switch=False, ecm_params=None):
    t0 = time.time()
    Xtr = np.vstack([X_of(r, sel)[_rows(r, mask)[::STRIDE]] for r in train])
    ytr = np.concatenate([r['soc'][_rows(r, mask)[::STRIDE]] for r in train])
    reg = M.make_model(model, seed).fit(Xtr, ytr)
    oof = oof_predictions(train, sel, group_key, model, seed, mask)
    res_oof = np.concatenate([(oof[r['id']] - r['soc'])[_rows(r, mask)] for r in train])
    gcal = np.concatenate([np.full(len(_rows(r, mask)), r['id']) for r in train])
    Xcal = np.vstack([X_of(r, sel)[_rows(r, mask)] for r in train])
    conf = M.NormalisedConformal(alpha=0.1).fit(Xcal[::3], res_oof[::3], gcal[::3])
    rmse_oof = np.sqrt(np.mean(res_oof ** 2))
    temps = sorted(set(r['temp'] for r in train))
    params = ecm_params(train, temps) if ecm_params is not None else \
        [E.identify_ecm([r for r in train if r['temp'] == t], mask=None if ecm_full else mask) for t in temps]
    table = E.ECMTable(params)
    ecm_info = pd.DataFrame([dict(temp=t, Tm=p['Tm'], tau=p['tau'], R0=p['R0'], R1=p['R1'],
                                  fit_rmse_mV=1000 * p['rmse']) for t, p in zip(temps, params)])
    log(f'[{name} s{seed}] {model} trained; OOF RMSE {100 * rmse_oof:.2f}%  q={conf.q:.3f}  ({time.time() - t0:.0f}s)')
    if tuning is None:
        tun, grid = tune(train, oof, conf, sel, rmse_oof, table, params)
    else:
        tun, grid = {k: (np.nan, v) for k, v in tuning.items()}, pd.DataFrame()
    log(f'[{name} s{seed}] tuning: { {k: v[1] for k, v in tun.items()} }  ({time.time() - t0:.0f}s)')
    kc, kk, ke, kb = (tun[k][1] for k in ('conformal', 'constant', 'ekf', 'ekf_b'))
    theta, theta_grid = (None, {})
    if switch:
        theta, theta_grid = select_switch(train, oof, conf, sel, temps, params, kc, mask)
        log(f'[{name} s{seed}] switch theta={theta} grid={ {k: round(100 * v, 2) for k, v in theta_grid.items()} }')
    rows, traces, cover, timing, rrows = [], {}, [], [], []
    for sname, sc in scenarios.items():
        for r in test:
            Vc, Ic = corrupt(r, sc, 1000 + r['id'])
            tf = time.time()
            Tc = r['T'] + sc.get('bT', 0.0)
            Xc = F.make_features(Vc, Ic, Tc)
            Xs = np.column_stack([Xc[k] for k in sel])
            t_feat = time.time() - tf
            tp = time.time()
            y = reg.predict(Xs)
            h = conf.halfwidth(Xs)
            t_pred = time.time() - tp
            s = r['soc']
            s0 = s[0] + sc['ds0']
            est = {
                'ML only': y,
                'Coulomb counting': E.coulomb(Ic, s0),
                'ECM-EKF': ekf_plain(Vc, Ic, Tc, table, params, s0, ke['rv_scale'], ke['q_s'])[0],
                'ECM-EKF + bias state': ekf_plain(Vc, Ic, Tc, table, params, s0, kb['rv_scale'],
                                                  kb['q_s'], kb['q_b'])[0],
                'CC+ML KF (conformal)': E.kf_fusion(Ic, y, kc['kappa'] * h, s0, QS, kc['q_b'],
                                                    P0['p0s'], P0['p0b'], True)[0],
                'Hybrid EKF, constant weight': hybrid_ekf(Vc, Ic, Tc, table, params, y,
                                                          np.full(len(y), kk['kappa'] * rmse_oof), s0, kk['q_b'])[0],
            }
            th = time.time()
            he, hb = hybrid_ekf(Vc, Ic, Tc, table, params, y, kc['kappa'] * h, s0, kc['q_b'])
            t_hekf = time.time() - th
            est['Hybrid EKF, conformal weight'] = he
            ta = time.time()
            ha, hab, a_v, a_y = hybrid_adapt(Vc, Ic, Tc, table, params, y, kc['kappa'] * h, s0, kc['q_b'])
            t_adapt = time.time() - ta
            est['Hybrid EKF, adaptive conformal'] = ha
            if switch:
                est['Inflation-gated switch'] = gated(ha, est['CC+ML KF (conformal)'], a_v, theta)
            t_mhe, mb = np.nan, None
            if with_mhe:
                tm = time.time()
                mh, mb = cp_mhe(Vc, Ic, Tc, table, params, y, kc['kappa'] * h, s0, kc['q_b'])
                t_mhe = time.time() - tm
                est['CP-MHE'] = mh
            for en, e in est.items():
                err = np.abs(np.clip(e, 0, 1.0) - s)
                mtr = M.metrics(s, np.clip(e, 0, 1.0))
                rows.append(dict(protocol=name, seed=seed, scenario=sname, temp=r['temp'], prof=r['prof'],
                                 estimator=en, n=len(s), P95=100 * np.percentile(err, 95), SSE=np.sum(err ** 2),
                                 **mtr))
            rgn = regions_of(r)
            for en, e in est.items():
                err = np.clip(e, 0, 1.0) - s
                for g in ('discharge', 'charge (regen)', 'rest, measured', 'rest, interpolated'):
                    m = rgn == g
                    if m.any():
                        rrows.append(dict(protocol=name, seed=seed, scenario=sname, temp=r['temp'], prof=r['prof'],
                                          estimator=en, region=g, n=int(m.sum()), SSE=float(np.sum(err[m] ** 2)),
                                          MaxAE=float(100 * np.abs(err[m]).max())))
            cover.append(dict(protocol=name, seed=seed, scenario=sname, temp=r['temp'], prof=r['prof'],
                              coverage=np.mean(np.abs(y - s) <= h), mean_halfwidth=100 * np.mean(h), n=len(s),
                              final_bias_hekf=hb[-1], final_bias_adapt=hab[-1],
                              mean_av=np.mean(a_v), mean_ay=np.mean(a_y)))
            timing.append(dict(protocol=name, seed=seed, scenario=sname, temp=r['temp'], prof=r['prof'], n=len(s),
                               feat_us=1e6 * t_feat / len(s), pred_us=1e6 * t_pred / len(s),
                               hekf_us=1e6 * t_hekf / len(s), adapt_us=1e6 * t_adapt / len(s),
                               mhe_us=1e6 * t_mhe / len(s)))
            if keep_traces:
                traces[(sname, r['temp'], r['prof'])] = dict(
                    t=r['t'], soc=s, ml=y, h=h, bias_hekf=hb, bias_adapt=hab, a_v=a_v, a_y=a_y,
                    **{k: v.astype(np.float32) for k, v in est.items()})
        log(f'[{name} s{seed}] {sname} done ({time.time() - t0:.0f}s)')
    return dict(rows=pd.DataFrame(rows), cover=pd.DataFrame(cover), traces=traces, regions=pd.DataFrame(rrows),
                tuning={k: v[1] for k, v in tun.items()}, tuning_obj={k: v[0] for k, v in tun.items()},
                theta=theta, theta_grid=theta_grid,
                grid=grid, ecm=ecm_info, rmse_oof=rmse_oof, timing=pd.DataFrame(timing))
