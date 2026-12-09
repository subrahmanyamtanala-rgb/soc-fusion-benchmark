"""Reviewer item 5: a physics baseline parameterised the standard way, from the HPPC tests.
The same 1RC model form (B-spline OCV, R0, R1, tau) is fitted at each temperature on the
five-pulse HPPC files (pulses plus the rests around them; SoC from the tester's Ah counter),
not on drive cycles.  The two voltage-only EKFs are then tuned on the Protocol-A training
recordings with the same grid and objective as in the main study and run on the test set.
Writes .cache/rev/side_hppc.pkl."""
import os, glob, re, pickle, time
import numpy as np, pandas as pd
import common as C
import estimators as E
import experiment as X

W = os.environ['CS_WORKDIR']
OUT = f"{W}/.cache/rev/side_hppc.pkl"


def hppc_segments(f, min_len=20):
    h = C.load_mat(f, uniform=False)
    br = np.where(np.diff(h['t']) > 1.5)[0] + 1
    segs = []
    for a, b in zip(np.r_[0, br], np.r_[br, len(h['t'])]):
        if b - a >= min_len:
            segs.append(dict(V=h['V'][a:b], I=h['I'][a:b], T=h['T'][a:b], soc=1 + h['Ah'][a:b] / C.Q))
    return segs


def run():
    t0 = time.time()
    params = []
    for f in sorted(glob.glob(f"{C.D}/**/*[Pp]ulse_HPPC*.mat", recursive=True)):
        temp = int(re.search(r'(n?\d+)degC', os.path.basename(f)).group(1).replace('n', '-'))
        segs = hppc_segments(f)
        p = E.identify_ecm(segs)
        p['temp'] = temp
        p['n_seg'] = len(segs)
        params.append(p)
    hppc_table = E.ECMTable(params)
    recs = C.load_standard()
    train = [r for r in recs if r['prof'] in C.TRAIN_P]
    test = [r for r in recs if r['prof'] not in C.TRAIN_P]
    temps = sorted(set(r['temp'] for r in train))
    drive_params = [E.identify_ecm([r for r in train if r['temp'] == t]) for t in temps]
    drive_table = E.ECMTable(drive_params)

    # voltage-model error on the test recordings with the reference SoC (nominal sensors)
    vfit = []
    for name, tab in (('HPPC', hppc_table), ('drive cycles', drive_table)):
        for r in test:
            Cc, R0, R1, TAU = tab.series(r['T'])
            v1 = np.zeros(len(r['I']))
            for k in range(1, len(v1)):
                a = np.exp(-1.0 / TAU[k - 1])
                v1[k] = a * v1[k - 1] + R1[k - 1] * (1 - a) * r['I'][k - 1]
            ocv = np.einsum('ij,ij->i', E.ocv_basis(np.clip(r['soc'], 0, 1)), Cc)
            e = r['V'] - (ocv + R0 * r['I'] + v1)
            vfit.append(dict(table=name, temp=r['temp'], prof=r['prof'], rmse_mV=1000 * np.sqrt(np.mean(e ** 2)),
                             n=len(e)))
    vfit = pd.DataFrame(vfit)

    # tune both EKFs per table on the training recordings (same grid and objective as tune())
    tuned = {}
    for name, tab, prm in (('HPPC', hppc_table, params), ('drive cycles', drive_table, drive_params)):
        caches = []
        for sc in X.TRAIN_SCS:
            caches.append([(*X.corrupt(r, sc, 0), r['T'], r['soc'], r['soc'][0] + sc['ds0']) for r in train])
        for kind, combos in (('ekf', [dict(rv_scale=a, q_s=b) for a in X.EKF_RV_SCALES for b in X.EKF_QS]),
                             ('ekf_b', [dict(rv_scale=a, q_s=b, q_b=d) for a in X.EKF_RV_SCALES
                                        for b in X.EKF_QS for d in X.EKF_QB])):
            best = (np.inf, None)
            for g in combos:
                rm = np.mean([X._rmse_pooled([(np.clip(X.ekf_plain(c[0], c[1], c[2], tab, prm, c[4], g['rv_scale'],
                                                                   g['q_s'], g.get('q_b'))[0], 0, 1), c[3])
                                              for c in cache]) for cache in caches])
                if rm < best[0]:
                    best = (rm, g)
            tuned[(name, kind)] = best[1]
        print(name, tuned[(name, 'ekf')], tuned[(name, 'ekf_b')], f'{time.time() - t0:.0f}s', flush=True)

    rows = []
    for sname, sc in X.SCENARIOS.items():
        for r in test:
            Vc, Ic = X.corrupt(r, sc, 1000 + r['id'])
            s0 = r['soc'][0] + sc['ds0']
            for name, tab, prm in (('HPPC', hppc_table, params), ('drive cycles', drive_table, drive_params)):
                for kind, lab in (('ekf', 'ECM-EKF'), ('ekf_b', 'ECM-EKF + bias state')):
                    g = tuned[(name, kind)]
                    e = np.clip(X.ekf_plain(Vc, Ic, r['T'], tab, prm, s0, g['rv_scale'], g['q_s'], g.get('q_b'))[0], 0, 1)
                    err = np.abs(e - r['soc'])
                    rows.append(dict(table=name, estimator=lab, scenario=sname, temp=r['temp'], prof=r['prof'],
                                     n=len(err), SSE=np.sum(err ** 2), MaxAE=100 * err.max()))
    ecm = pd.DataFrame([dict(temp=p['temp'], Tm=p['Tm'], tau=p['tau'], R0=p['R0'], R1=p['R1'],
                             fit_rmse_mV=1000 * p['rmse'], n_seg=p['n_seg']) for p in params])
    res = dict(rows=pd.DataFrame(rows), vfit=vfit, tuned=tuned, ecm=ecm)
    pickle.dump(res, open(OUT, 'wb'))
    print('hppc done', f'{time.time() - t0:.0f}s', flush=True)
    return res


if __name__ == '__main__' or not os.path.exists(OUT):
    res = run()
