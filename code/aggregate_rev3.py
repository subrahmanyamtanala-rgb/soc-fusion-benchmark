"""Tables for the third review round (run from results/): region-resolved RMSE over three seeds,
recording-weighted RMSE, Protocol A* summary, additional sensor faults, Holm-adjusted p-values."""
import os, glob, pickle
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

W = os.environ['CS_WORKDIR']
D = f"{W}/.cache/rev3"
OUTD = 'revision'
P = lambda d: 100 * np.sqrt(d.SSE.sum() / d.n.sum())
grp = lambda s: 'LOTO' if s.startswith('LOTO') else ('LOCO*' if s == 'LOCO-strict' else s)

res = {os.path.basename(f)[4:-4]: pickle.load(open(f, 'rb')) for f in sorted(glob.glob(f"{D}/res_*_s*.pkl"))}
reg = pd.concat([v['regions'] for k, v in res.items() if 'faults' not in k], ignore_index=True)
reg['group'] = reg.protocol.map(grp)
rows = pd.concat([v['rows'] for k, v in res.items() if 'faults' not in k], ignore_index=True)
rows['group'] = rows.protocol.map(grp)

# region RMSE: per seed, then mean and s.d. over seeds
r = reg.groupby(['group', 'scenario', 'estimator', 'region', 'seed']).apply(P, include_groups=False)
rt = r.groupby(['group', 'scenario', 'estimator', 'region']).agg(['mean', 'std']).reset_index()
rt.to_csv(f'{OUTD}/rev3_region_rmse.csv', index=False)
ex = reg[reg.region != 'rest, interpolated'].groupby(['group', 'scenario', 'estimator', 'seed']).apply(P, include_groups=False)
ex.groupby(['group', 'scenario', 'estimator']).agg(['mean', 'std']).reset_index().to_csv(f'{OUTD}/rev3_measured_only_rmse.csv', index=False)

# recording-weighted RMSE (mean over recordings of per-recording RMSE, averaged over seeds)
rows['rmse_rec'] = 100 * np.sqrt(rows.SSE / rows.n)
rw = rows.groupby(['group', 'scenario', 'estimator', 'seed']).rmse_rec.mean().groupby(['group', 'scenario', 'estimator']).agg(['mean', 'std'])
rw.reset_index().to_csv(f'{OUTD}/rev3_recording_weighted_rmse.csv', index=False)
sw = rows.groupby(['group', 'scenario', 'estimator', 'seed']).apply(P, include_groups=False).groupby(['group', 'scenario', 'estimator']).agg(['mean', 'std'])
sw.reset_index().to_csv(f'{OUTD}/rev3_sample_weighted_rmse.csv', index=False)

# paired tests on per-recording RMSE (mean over seeds), Holm-adjusted within each protocol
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
    adj = np.maximum.accumulate([min(1.0, (m - i) * pv) for i, pv in enumerate(o.values)])
    t.loc[o.index, 'p_holm'] = adj
t.to_csv(f'{OUTD}/rev3_wilcoxon_holm.csv', index=False)

# additional sensor faults (Protocol A, seed 0)
if 'LOCO-faults_s0' in res:
    f = res['LOCO-faults_s0']['rows'].groupby(['scenario', 'estimator']).apply(P, include_groups=False).unstack(0)
    f.to_csv(f'{OUTD}/rev3_extra_faults.csv')
    print(f.round(2).to_string())

E5 = ['ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'CC+ML KF (conformal)', 'Hybrid EKF, constant weight',
      'Hybrid EKF, conformal weight', 'Hybrid EKF, adaptive conformal']
d = rt[(rt.region == 'discharge') & rt.estimator.isin(E5) & rt.scenario.isin(['S0 nominal', 'S3 combined + noise'])]
print(d.pivot_table(index='estimator', columns=['group', 'scenario'], values='mean').round(2).to_string())
print(d.pivot_table(index='estimator', columns=['group', 'scenario'], values='std').round(2).to_string())
for reg_ in ('rest, measured', 'charge (regen)'):
    d = rt[(rt.region == reg_) & rt.estimator.isin(E5) & (rt.scenario == 'S3 combined + noise')]
    print(reg_); print(d.pivot_table(index='estimator', columns='group', values='mean').round(2).to_string())
print(rw.reset_index().pivot_table(index='estimator', columns=['group', 'scenario'], values='mean').loc[E5].round(2).to_string())
print(t[t.scenario.isin(['S0 nominal', 'S3 combined + noise'])].round(4).to_string())
