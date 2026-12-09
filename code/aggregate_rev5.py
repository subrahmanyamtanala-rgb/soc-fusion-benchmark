"""Tables for the fifth round (run from results/). Writes revision/rev5_*.csv."""
import os, glob, pickle
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

W = os.environ['CS_WORKDIR']
R5, R3, LG = f"{W}/.cache/rev5", f"{W}/.cache/rev3", f"{W}/.cache/lg"
OUTD = 'revision'
P = lambda d: 100 * np.sqrt(d.SSE.sum() / d.n.sum())
SC2 = ['S0 nominal', 'S3 combined + noise']
E = ['Coulomb counting', 'ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'CC+ML KF (conformal)',
     'Hybrid EKF, constant weight', 'Hybrid EKF, conformal weight', 'Hybrid EKF, adaptive conformal',
     'Inflation-gated switch']
ld = lambda f: pickle.load(open(f, 'rb'))
grp = lambda p: 'B (LOTO)' if p.startswith('LOTO') else ('LG-B' if p.startswith('LG-B') and 'C20' not in p else p)


def holm(p):
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return adj


# ---- 1. reproduction check: earlier estimators identical to earlier runs
chk = []
for f in sorted(glob.glob(f"{R5}/res_*_s*.pkl")):
    b = os.path.basename(f)
    old = f"{R3}/{b}" if os.path.exists(f"{R3}/{b}") else f"{LG}/{b}"
    if not os.path.exists(old) or 'C20' in b:
        continue
    a, o = ld(f)['rows'], ld(old)['rows']
    ta = a.groupby(['scenario', 'estimator']).apply(P, include_groups=False)
    to = o.groupby(['scenario', 'estimator']).apply(P, include_groups=False)
    chk.append(dict(run=b, max_abs_diff_pp=float((ta.loc[to.index] - to).abs().max())))
chk = pd.DataFrame(chk)
chk.to_csv(f'{OUTD}/rev5_reproduction_check.csv', index=False)
print('reproduction: max diff', chk.max_abs_diff_pp.max(), 'over', len(chk), 'runs')

# ---- 2. all rev5 runs
res = {os.path.basename(f)[4:-4]: ld(f) for f in sorted(glob.glob(f"{R5}/res_*_s*.pkl"))}
rows = pd.concat([v['rows'] for v in res.values()], ignore_index=True)
rows = rows[(rows.seed == 0) | (rows.protocol == 'LOCO-strictE')]   # switch: seed 0; A* full-ECM: 3 seeds
rows['group'] = rows.protocol.map(grp)
rows['rmse_rec'] = 100 * np.sqrt(rows.SSE / rows.n)
th = pd.DataFrame([dict(run=k, theta=v['theta'], **{f'inner_rmse_{t}': 100 * x for t, x in v['theta_grid'].items()})
                   for k, v in res.items()])
th.to_csv(f'{OUTD}/rev5_switch_theta.csv', index=False)

sw = rows.groupby(['group', 'scenario', 'estimator', 'seed']).apply(P, include_groups=False) \
    .groupby(['group', 'scenario', 'estimator']).agg(['mean', 'std', 'count']).reset_index()
sw.to_csv(f'{OUTD}/rev5_rmse.csv', index=False)
mx = rows.groupby(['group', 'scenario', 'estimator', 'seed']).MaxAE.max().groupby(['group', 'scenario', 'estimator']).mean()
mx.reset_index().to_csv(f'{OUTD}/rev5_maxae.csv', index=False)

# ---- 3. paired tests (per protocol group, Holm within group)
pairs = [('Inflation-gated switch', 'Hybrid EKF, adaptive conformal'), ('Inflation-gated switch', 'CC+ML KF (conformal)'),
         ('Inflation-gated switch', 'ECM-EKF + bias state'), ('Inflation-gated switch', 'ML only'),
         ('Hybrid EKF, adaptive conformal', 'ECM-EKF + bias state'), ('Hybrid EKF, adaptive conformal', 'ML only'),
         ('Hybrid EKF, adaptive conformal', 'CC+ML KF (conformal)')]
pr = rows.groupby(['group', 'scenario', 'estimator', 'temp', 'prof']).rmse_rec.mean().reset_index()
tests = []
for (g, scn), d in pr.groupby(['group', 'scenario']):
    m = d.pivot_table(index=['temp', 'prof'], columns='estimator', values='rmse_rec')
    for a, b in pairs:
        if a not in m or b not in m:
            continue
        x = m[a] - m[b]
        p = wilcoxon(m[a], m[b]).pvalue if np.any(x != 0) else 1.0
        tests.append(dict(group=g, scenario=scn, A=a, B=b, n=len(x), A_better=int((x < 0).sum()),
                          median_diff_pp=x.median(), p=p))
t = pd.DataFrame(tests)
t['p_holm'] = np.nan
for g, d in t.groupby('group'):
    t.loc[d.index, 'p_holm'] = holm(d.p.values)
t.to_csv(f'{OUTD}/rev5_wilcoxon_holm.csv', index=False)

# ---- 4. LG group-held-out conformal
fc = f"{R5}/lg_side_conformal.pkl"
if os.path.exists(fc):
    c = ld(fc)
    cg = c.groupby(['group', 'scenario']).apply(lambda g: pd.Series(dict(
        coverage=g.covered.sum() / g.n.sum(), rec_median=(g.covered / g.n).median(),
        rec_below80=((g.covered / g.n) < 0.8).mean(), halfwidth=100 * g.halfwidth_sum.sum() / g.n.sum(),
        rmse=100 * np.sqrt(g.SSE.sum() / g.n.sum()))), include_groups=False).reset_index()
    cg.to_csv(f'{OUTD}/rev5_lg_split_conformal.csv', index=False)
    print(cg.round(3).to_string())

# ---- 5. LG-B with C/20 OCV (seed 0) vs drive-cycle OCV (seed 0)
c20 = [ld(f)['rows'] for f in sorted(glob.glob(f"{R5}/res_LG-B*-C20_s0.pkl"))]
if c20:
    a = pd.concat(c20)
    b = rows[(rows.group == 'LG-B') & (rows.seed == 0)]
    tc = pd.concat([a.assign(ocv='C/20'), b.assign(ocv='drive cycles')])
    tt = tc[tc.scenario.isin(SC2)].groupby(['ocv', 'scenario', 'estimator']).apply(P, include_groups=False).unstack([0, 1])
    tt.to_csv(f'{OUTD}/rev5_lg_c20_ocv.csv')
    print(tt.reindex(E).round(2).to_string())
    tt2 = tc[tc.scenario == 'S3 combined + noise'].groupby(['ocv', 'temp', 'estimator']).apply(P, include_groups=False).unstack([0])
    tt2.to_csv(f'{OUTD}/rev5_lg_c20_ocv_by_temp.csv')

# ---- 6. cluster-bootstrap CIs for the LG table (round-4 runs, 3 seeds)
lg = pd.concat([ld(f)['rows'] for f in sorted(glob.glob(f"{LG}/res_LG-*_s*.pkl"))])
lg['group'] = lg.protocol.map(lambda p: 'LG-B' if p.startswith('LG-B') else p)
rng = np.random.default_rng(0)
ci = []
for (g, scn, e), d in lg[lg.scenario.isin(SC2)].groupby(['group', 'scenario', 'estimator']):
    pr_ = d.groupby(['temp', 'prof']).agg(SSE=('SSE', 'mean'), n=('n', 'first'))
    S, N = pr_.SSE.values, pr_.n.values
    bs = [100 * np.sqrt(S[i].sum() / N[i].sum()) for i in (rng.integers(0, len(S), len(S)) for _ in range(2000))]
    ci.append(dict(group=g, scenario=scn, estimator=e, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
ci = pd.DataFrame(ci)
ci.to_csv(f'{OUTD}/rev5_lg_bootstrap_ci.csv', index=False)

pd.set_option('display.width', 250)
print(th.to_string())
print(sw[sw.scenario.isin(SC2)].pivot_table(index='estimator', columns=['group', 'scenario'], values='mean').reindex(E).round(2).to_string())
print(mx.reset_index().query('scenario in @SC2').pivot_table(index='estimator', columns=['group', 'scenario'], values='MaxAE').reindex(E).round(1).to_string())
print(t[t.scenario.isin(SC2)].round(4).to_string())
print(ci.pivot_table(index='estimator', columns=['group', 'scenario'], values=['lo', 'hi']).round(2).to_string())
