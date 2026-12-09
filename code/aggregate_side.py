"""Side analyses for the revision (run from results/): fault-size sweep, HPPC-parameterised
ECM baselines, GRU baseline, worst-case errors and aged-cell label sensitivity.
Writes revision/side_*.csv."""
import os, pickle
import numpy as np, pandas as pd

W = os.environ['CS_WORKDIR']
D = f"{W}/.cache/rev"
OUTD = 'revision'
pooled = lambda g: 100 * np.sqrt(g.SSE.sum() / g.n.sum())

# fault-size sweep (Protocol A, seed 0)
if os.path.exists(f"{D}/side_sweep.pkl"):
    sw = pickle.load(open(f"{D}/side_sweep.pkl", 'rb'))
    meta = pd.DataFrame([dict(scenario=k, kind=v['kind'], val=v['val']) for k, v in sw['sweep'].items()])
    d = sw['rows'].merge(meta, on='scenario')
    t = d.groupby(['kind', 'val', 'estimator']).apply(lambda g: pd.Series(dict(
        RMSE=pooled(g), MaxAE=g.MaxAE.max())), include_groups=False).reset_index()
    t.to_csv(f'{OUTD}/side_sweep.csv', index=False)
    print(t.pivot_table(index=['kind', 'val'], columns='estimator', values='RMSE').round(2).to_string())

# HPPC-parameterised ECM-EKF
if os.path.exists(f"{D}/side_hppc.pkl"):
    h = pickle.load(open(f"{D}/side_hppc.pkl", 'rb'))
    t = h['rows'].groupby(['table', 'estimator', 'scenario']).apply(lambda g: pd.Series(dict(
        RMSE=pooled(g), MaxAE=g.MaxAE.max())), include_groups=False).reset_index()
    t.to_csv(f'{OUTD}/side_hppc.csv', index=False)
    h['ecm'].to_csv(f'{OUTD}/side_hppc_ecm.csv', index=False)
    vf = h['vfit'].groupby('table').apply(lambda g: np.sqrt((g.rmse_mV ** 2 * g.n).sum() / g.n.sum()),
                                          include_groups=False)
    vf.rename('test_voltage_rmse_mV').to_csv(f'{OUTD}/side_hppc_vfit.csv')
    print(t.pivot_table(index=['table', 'estimator'], columns='scenario', values='RMSE').round(2).to_string())
    print(vf.round(1))

# GRU baseline
if os.path.exists(f"{D}/side_gru.csv"):
    g = pd.read_csv(f"{D}/side_gru.csv")
    per = g.groupby(['scenario', 'seed']).apply(pooled, include_groups=False)
    t = per.groupby('scenario').agg(['mean', 'std']).join(
        g.groupby('scenario').MaxAE.max().rename('MaxAE_any_seed'))
    t.to_csv(f'{OUTD}/side_gru.csv')
    print(t.round(2))

# worst-case errors of the main runs (mean over seeds of the per-protocol maximum)
rec = pd.read_csv(f'{OUTD}/all_records.csv')
wc = rec.groupby(['group', 'scenario', 'estimator', 'seed']).agg(MaxAE=('MaxAE', 'max')).groupby(
    ['group', 'scenario', 'estimator']).MaxAE.agg(['mean', 'max']).reset_index()
wc.to_csv(f'{OUTD}/worst_case.csv', index=False)

# aged-cell label sensitivity: rescore seed-0 Trise traces with labels normalised by the
# 1C capacity measured at the end of the campaign instead of the rated 2.9 Ah
Q_END = float(os.environ.get('Q_END', '2.407'))
r0 = pickle.load(open(f"{D}/res_TRISE_s0.pkl", 'rb'))
rows = []
for (sc, temp, prof), tr in r0['traces'].items():
    s = tr['soc']
    s_alt = 1 + (s - 1) * 2.9 / Q_END
    for e in ('Coulomb counting', 'ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'Hybrid EKF, constant weight',
              'Hybrid EKF, conformal weight', 'Hybrid EKF, adaptive conformal', 'CP-MHE'):
        if e not in tr:
            continue
        x = np.clip(tr[e].astype(float), 0, 1)
        for lab, ref in (('rated 2.9 Ah', s), (f'measured {Q_END:.2f} Ah', np.clip(s_alt, 0, 1))):
            rows.append(dict(scenario=sc, temp=temp, prof=prof, estimator=e, label=lab, n=len(s),
                             SSE=np.sum((x - ref) ** 2), dis_Ah=2.9 * (1 - s.min())))
lab = pd.DataFrame(rows)
t = lab.groupby(['label', 'scenario', 'estimator']).apply(pooled, include_groups=False).unstack(0)
t.to_csv(f'{OUTD}/side_trise_labels.csv')
print(t.round(2).to_string())
print('Trise discharged Ah:', lab.groupby(['temp', 'prof']).dis_Ah.first().round(3).to_dict())
