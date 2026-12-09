"""Tables for the LG HG2 replication (run from results/)."""
import os, glob, pickle
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

W = os.environ['CS_WORKDIR']
D = f"{W}/.cache/lg"
OUTD = 'revision'
P = lambda d: 100 * np.sqrt(d.SSE.sum() / d.n.sum())
grp = lambda s: 'LG-B' if s.startswith('LG-B') else s
res = {os.path.basename(f)[4:-4]: pickle.load(open(f, 'rb')) for f in sorted(glob.glob(f"{D}/res_*_s*.pkl"))}
rows = pd.concat([v['rows'] for v in res.values()], ignore_index=True)
rows['group'] = rows.protocol.map(grp)
reg = pd.concat([v['regions'] for v in res.values()], ignore_index=True)
reg['group'] = reg.protocol.map(grp)
cov = pd.concat([v['cover'] for v in res.values()], ignore_index=True)
cov['group'] = cov.protocol.map(grp)

sw = rows.groupby(['group', 'scenario', 'estimator', 'seed']).apply(P, include_groups=False) \
    .groupby(['group', 'scenario', 'estimator']).agg(['mean', 'std', 'count']).reset_index()
sw.to_csv(f'{OUTD}/lg_sample_weighted_rmse.csv', index=False)
dis = reg[reg.region == 'discharge'].groupby(['group', 'scenario', 'estimator', 'seed']).apply(P, include_groups=False) \
    .groupby(['group', 'scenario', 'estimator']).agg(['mean', 'std']).reset_index()
dis.to_csv(f'{OUTD}/lg_discharge_rmse.csv', index=False)
rows['rmse_rec'] = 100 * np.sqrt(rows.SSE / rows.n)
rw = rows.groupby(['group', 'scenario', 'estimator', 'seed']).rmse_rec.mean().groupby(['group', 'scenario', 'estimator']).mean()
rw.reset_index().to_csv(f'{OUTD}/lg_recording_weighted_rmse.csv', index=False)
mx = rows.groupby(['group', 'scenario', 'estimator', 'seed']).MaxAE.max().groupby(['group', 'scenario', 'estimator']).mean()
mx.reset_index().to_csv(f'{OUTD}/lg_maxae.csv', index=False)

pr = rows.groupby(['group', 'scenario', 'estimator', 'temp', 'prof']).rmse_rec.mean().reset_index()
pairs = [('Hybrid EKF, adaptive conformal', 'ECM-EKF'), ('Hybrid EKF, adaptive conformal', 'ECM-EKF + bias state'),
         ('Hybrid EKF, adaptive conformal', 'ML only'), ('Hybrid EKF, adaptive conformal', 'Hybrid EKF, conformal weight'),
         ('Hybrid EKF, conformal weight', 'Hybrid EKF, constant weight'), ('CC+ML KF (conformal)', 'ML only'),
         ('Hybrid EKF, adaptive conformal', 'CC+ML KF (conformal)')]
tests = []
for (g, sc), d in pr.groupby(['group', 'scenario']):
    m = d.pivot_table(index=['temp', 'prof'], columns='estimator', values='rmse_rec')
    for a, b in pairs:
        x = m[a] - m[b]
        p = wilcoxon(m[a], m[b]).pvalue if np.any(x != 0) else 1.0
        tests.append(dict(group=g, scenario=sc, A=a, B=b, n=len(x), A_better=int((x < 0).sum()), median_diff_pp=x.median(), p=p))
t = pd.DataFrame(tests)
t['p_holm'] = np.nan
for g, d in t.groupby('group'):
    o = d.p.sort_values()
    m = len(o)
    t.loc[o.index, 'p_holm'] = np.maximum.accumulate([min(1.0, (m - i) * pv) for i, pv in enumerate(o.values)])
t.to_csv(f'{OUTD}/lg_wilcoxon_holm.csv', index=False)

c = cov.groupby(['group', 'scenario']).apply(lambda g: pd.Series(dict(
    coverage=np.average(g.coverage, weights=g.n), rec_median=g.coverage.median(), rec_below80=(g.coverage < 0.8).mean(),
    halfwidth=np.average(g.mean_halfwidth, weights=g.n), av=np.average(g.mean_av, weights=g.n),
    ay=np.average(g.mean_ay, weights=g.n))), include_groups=False).reset_index()
c.to_csv(f'{OUTD}/lg_coverage_inflation.csv', index=False)
cf = cov.groupby(['protocol', 'seed', 'scenario']).apply(lambda g: pd.Series(dict(
    av=np.average(g.mean_av, weights=g.n), ay=np.average(g.mean_ay, weights=g.n))), include_groups=False).reset_index()
cf.to_csv(f'{OUTD}/lg_inflation_by_run.csv', index=False)
tun = pd.DataFrame([dict(run=k, kind=kk, **cfg) for k, v in res.items() for kk, cfg in v['tuning'].items()])
tun.to_csv(f'{OUTD}/lg_tuning.csv', index=False)

E7 = ['Coulomb counting', 'ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'CC+ML KF (conformal)',
      'Hybrid EKF, constant weight', 'Hybrid EKF, conformal weight', 'Hybrid EKF, adaptive conformal']
pd.set_option('display.width', 250)
for nm, tb in (('sample-weighted', sw), ('discharge', dis)):
    print(nm)
    print(tb.pivot_table(index='estimator', columns=['group', 'scenario'], values='mean').reindex(E7).round(2).to_string())
print(sw.pivot_table(index='estimator', columns=['group', 'scenario'], values='std').reindex(E7).round(2).to_string())
print(rw.reset_index().pivot_table(index='estimator', columns=['group', 'scenario'], values='rmse_rec').reindex(E7).round(2).to_string())
print(mx.reset_index().pivot_table(index='estimator', columns=['group', 'scenario'], values='MaxAE').reindex(E7).round(1).to_string())
print(c.round(3).to_string())
print(cf[cf.scenario.isin(['S0 nominal', 'S3 combined + noise'])].round(2).to_string())
print(t[t.scenario.isin(['S0 nominal', 'S3 combined + noise'])].round(4).to_string())
print(tun.to_string())
s3t = rows[rows.scenario == 'S3 combined + noise'].groupby(['group', 'temp', 'estimator']).apply(P, include_groups=False).unstack(2)
s3t.to_csv(f'{OUTD}/lg_S3_by_temperature.csv')
print(s3t[[e for e in E7 if e in s3t.columns]].round(2).to_string())
