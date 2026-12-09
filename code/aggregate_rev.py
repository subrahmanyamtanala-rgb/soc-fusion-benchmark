"""Aggregate the revision runs: seed means, cluster-bootstrap CIs over recordings, paired
Wilcoxon tests, coverage, selection, tuning, offset estimates, timing (run from results/)."""
import os, glob, pickle
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

W = os.environ['CS_WORKDIR']
D = f"{W}/.cache/rev"
OUTD = 'revision'
os.makedirs(OUTD, exist_ok=True)
grp = lambda s: s.str.replace(r'(LOTO).*', r'\1', regex=True)
res = {os.path.basename(f)[4:-4]: pickle.load(open(f, 'rb')) for f in sorted(glob.glob(f"{D}/res_*.pkl"))}
rows = pd.concat([v['rows'] for v in res.values()], ignore_index=True)
rows['group'] = grp(rows.protocol)
rows.drop(columns=[c for c in rows.columns if c == 'window'], errors='ignore').to_csv(f'{OUTD}/all_records.csv', index=False)
cover = pd.concat([v['cover'] for v in res.values()], ignore_index=True)
cover['group'] = grp(cover.protocol)
cover.to_csv(f'{OUTD}/coverage_records.csv', index=False)
rng = np.random.default_rng(0)
B = 2000

# per-recording, seed-averaged squared error
key = ['group', 'protocol', 'scenario', 'estimator', 'temp', 'prof']
rec = rows.groupby(key).agg(SSE=('SSE', 'mean'), n=('n', 'first'), MAE=('MAE', 'mean'), P95=('P95', 'mean'),
                            MaxAE=('MaxAE', 'mean'), nseeds=('seed', 'nunique')).reset_index()
rec['rRMSE'] = 100 * np.sqrt(rec.SSE / rec.n)
rec.to_csv(f'{OUTD}/per_recording.csv', index=False)


def boot(g):
    sse, n = g.SSE.values, g.n.values
    idx = rng.integers(0, len(sse), size=(B, len(sse)))
    bs = 100 * np.sqrt(sse[idx].sum(1) / n[idx].sum(1))
    return np.percentile(bs, [2.5, 97.5])


seedp = rows.groupby(['group', 'scenario', 'estimator', 'seed']).apply(
    lambda g: 100 * np.sqrt(g.SSE.sum() / g.n.sum()), include_groups=False).rename('RMSE').reset_index()
summ = []
for (gname, sc, est), g in rec.groupby(['group', 'scenario', 'estimator']):
    sp = seedp[(seedp.group == gname) & (seedp.scenario == sc) & (seedp.estimator == est)].RMSE
    lo, hi = boot(g)
    w = g.n / g.n.sum()
    summ.append(dict(group=gname, scenario=sc, estimator=est, RMSE=sp.mean(), RMSE_sd=sp.std(ddof=1) if len(sp) > 1 else np.nan,
                     CI_lo=lo, CI_hi=hi, MAE=(g.MAE * w).sum(), P95=(g.P95 * w).sum(), MaxAE=g.MaxAE.max(),
                     n_seeds=int(g.nseeds.max()), n_rec=len(g)))
summ = pd.DataFrame(summ)
summ.to_csv(f'{OUTD}/summary_rmse.csv', index=False)

PAIRS = [('Hybrid EKF, conformal weight', 'Hybrid EKF, constant weight'),
         ('Hybrid EKF, adaptive conformal', 'Hybrid EKF, conformal weight'),
         ('Hybrid EKF, adaptive conformal', 'ML only'),
         ('Hybrid EKF, adaptive conformal', 'ECM-EKF'),
         ('Hybrid EKF, adaptive conformal', 'ECM-EKF + bias state'),
         ('Hybrid EKF, conformal weight', 'ML only'),
         ('Hybrid EKF, conformal weight', 'ECM-EKF + bias state'),
         ('CC+ML KF (conformal)', 'ML only'),
         ('CP-MHE', 'Hybrid EKF, conformal weight')]
tests = []
for (gname, sc), g in rec.groupby(['group', 'scenario']):
    for a, b in PAIRS:
        A = g[g.estimator == a].set_index(['protocol', 'temp', 'prof']).rRMSE
        Bv = g[g.estimator == b].set_index(['protocol', 'temp', 'prof']).rRMSE
        j = A.index.intersection(Bv.index)
        if len(j) < 5:
            continue
        d = A[j] - Bv[j]
        p = wilcoxon(A[j], Bv[j]).pvalue if np.any(d != 0) else 1.0
        tests.append(dict(group=gname, scenario=sc, A=a, B=b, n_rec=len(j), median_diff_pp=np.median(d),
                          A_better=int((d < 0).sum()), p_wilcoxon=p))
pd.DataFrame(tests).to_csv(f'{OUTD}/wilcoxon.csv', index=False)

c0 = cover[cover.scenario == 'S0 nominal']
cov = c0.groupby(['group', 'temp']).apply(lambda g: pd.Series(dict(
    coverage=np.average(g.coverage, weights=g.n), halfwidth=np.average(g.mean_halfwidth, weights=g.n),
    cov_sd_seeds=g.groupby('seed').apply(lambda x: np.average(x.coverage, weights=x.n)).std(ddof=1))),
    include_groups=False).reset_index()
cov.to_csv(f'{OUTD}/coverage.csv', index=False)
covg = c0.groupby('group').apply(lambda g: np.average(g.coverage, weights=g.n), include_groups=False)
covg.rename('coverage').to_csv(f'{OUTD}/coverage_pooled.csv')
infl = cover.groupby(['group', 'scenario']).apply(lambda g: pd.Series(dict(
    mean_av=np.average(g.mean_av, weights=g.n), mean_ay=np.average(g.mean_ay, weights=g.n))), include_groups=False)
infl.to_csv(f'{OUTD}/adaptive_inflation.csv')
bias = cover[cover.scenario.str.startswith(('S2', 'S3'))].groupby(['group', 'scenario'])[
    ['final_bias_hekf', 'final_bias_adapt']].describe(percentiles=[.25, .5, .75])
bias.to_csv(f'{OUTD}/bias_estimates.csv')

s3 = rec[rec.scenario == 'S3 combined + noise'].groupby(['group', 'temp', 'estimator']).apply(
    lambda g: 100 * np.sqrt(g.SSE.sum() / g.n.sum()), include_groups=False).unstack(2)
s3.to_csv(f'{OUTD}/S3_by_temperature.csv')

sel = []
for f in sorted(glob.glob(f"{D}/sel_*.pkl")):
    sp = pickle.load(open(f, 'rb'))
    t = sp['table'].assign(fold=os.path.basename(f)[4:-4], selected=lambda x: (x.model == sp['model']) & (x.k == sp['k']))
    sel.append(t)
    sp['ranking'].assign(fold=os.path.basename(f)[4:-4]).to_csv(f"{OUTD}/ranking_{os.path.basename(f)[4:-4]}.csv")
pd.concat(sel).to_csv(f'{OUTD}/selection.csv', index=False)
pd.DataFrame([dict(run=k, kind=kk, **cfg, train_obj_pct=100 * v['tuning_obj'][kk], oof_rmse_pct=100 * v['rmse_oof'])
              for k, v in res.items() for kk, cfg in v['tuning'].items()]).to_csv(f'{OUTD}/tuning.csv', index=False)
pd.concat([v['ecm'].assign(run=k) for k, v in res.items() if k.endswith('s0')]).to_csv(f'{OUTD}/ecm_parameters.csv', index=False)
tim = pd.concat([v['timing'] for v in res.values()], ignore_index=True)
tim.to_csv(f'{OUTD}/timing.csv', index=False)
print(summ.pivot_table(index=['group', 'estimator'], columns='scenario', values='RMSE').round(2).to_string())
