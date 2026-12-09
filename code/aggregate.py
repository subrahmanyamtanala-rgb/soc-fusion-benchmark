"""Collect the per-protocol result files into the CSV tables used by the paper (run from results/)."""
import os, glob, pickle
import numpy as np, pandas as pd
W = os.environ['CS_WORKDIR']
R = {os.path.basename(f)[7:-4]: pickle.load(open(f, 'rb'))
     for f in sorted(glob.glob(f"{W}/.cache/final2_*.pkl"))}
grp = lambda s: s.str.replace(r'(LOTO).*', r'\1', regex=True)
rows = pd.concat([v['rows'] for v in R.values()], ignore_index=True)
rows['protocol_group'] = grp(rows.protocol)
rows.to_csv('fusion_results_all_records.csv', index=False)
cover = pd.concat([v['cover'] for v in R.values()], ignore_index=True)
cover.to_csv('conformal_coverage.csv', index=False)
pd.concat([v['timing'] for v in R.values()], ignore_index=True).to_csv('timing.csv', index=False)
pd.DataFrame([dict(protocol=k, kind=kk, kappa=v['tuning'][kk][1]['kappa'], q_b=v['tuning'][kk][1]['q_b'],
                   train_obj_pct=100 * v['tuning'][kk][0], oof_rmse_pct=100 * v['rmse_oof'])
              for k, v in R.items() for kk in ('conformal', 'constant')]).to_csv('tuning_selected.csv', index=False)
pd.concat([v['ecm'].assign(protocol=k) for k, v in R.items()]).to_csv('ecm_parameters.csv', index=False)
pd.concat([v['grid'].assign(protocol=k) for k, v in R.items()]).to_csv('tuning_grid.csv', index=False)


def pooled(d):
    return np.sqrt(np.average(d.RMSE ** 2, weights=d.n))


a = rows[rows.window == 'all']
for met, fn in (('rmse', pooled), ('mae', lambda d: np.average(d.MAE, weights=d.n)),
                ('maxae', lambda d: d.MaxAE.max())):
    a.groupby(['protocol_group', 'scenario', 'estimator']).apply(fn, include_groups=False) \
        .unstack(1).round(3).to_csv(f'table_pooled_{met}.csv')
b = rows[rows.window == 't>600s']
b.groupby(['protocol_group', 'scenario', 'estimator']).apply(pooled, include_groups=False) \
    .unstack(1).round(3).to_csv('table_pooled_rmse_after600s.csv')
a[a.scenario == 'S3 combined + noise'].groupby(['protocol_group', 'temp', 'estimator']) \
    .apply(pooled, include_groups=False).unstack(2).round(3).to_csv('table_S3_by_temperature.csv')
cv = cover.copy()
cv['grp'] = grp(cv.protocol)
cv.groupby(['grp', 'temp']).apply(lambda g: pd.Series(dict(
    coverage=np.average(g.coverage, weights=g.n), mean_halfwidth=np.average(g.mean_halfwidth, weights=g.n),
    n=g.n.sum())), include_groups=False).round(4).to_csv('table_coverage.csv')
bias = []
for k, v in R.items():
    for key, tr in v['traces'].items():
        if key[0] in ('S2 current offset +0.1 A', 'S3 combined + noise'):
            n = len(tr['bias_hekf'])
            bias.append(dict(protocol=k, scenario=key[0], temp=key[1], prof=key[2],
                             hekf_final=tr['bias_hekf'][-1], mhe_final=tr['bias_mhe'][-1],
                             hekf_mean_last_half=np.mean(tr['bias_hekf'][n // 2:])))
pd.DataFrame(bias).to_csv('bias_estimates.csv', index=False)
print(pd.read_csv('table_pooled_rmse.csv').to_string())
