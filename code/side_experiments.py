"""Regressor comparison, feature-domain ablation and label-leakage demonstration (LOCO split)."""
import os, sys, time, json
import numpy as np, pandas as pd
W = os.environ['CS_WORKDIR']
sys.path.insert(0, f"{W}/results/code")
import features as F, ml as M, estimators as E

recs = list(np.load(f"{W}/.cache/recs_1hz.npy", allow_pickle=True))
for i, r in enumerate(recs):
    r['id'] = i
    r['X'] = F.make_features(r['V'], r['I'], r['T'])
    r['X'].update(F.leaky_features(r['t'], r['I']))
TRAIN_P = ['Cycle_1', 'Cycle_2', 'Cycle_3', 'Cycle_4', 'NN']
tr = [r for r in recs if r['prof'] in TRAIN_P]
te = [r for r in recs if r['prof'] not in TRAIN_P]
rank = pd.read_csv('feature_ranking_consensus.csv', index_col=0)
order = list(rank.index)
sel = order[:8]


def XY(rs, fl, stride=1):
    return (np.vstack([np.column_stack([r['X'][k] for k in fl])[::stride] for r in rs]),
            np.concatenate([r['soc'][::stride] for r in rs]))


def evaluate(make, fl, name, seed_list=(0,), stride=4):
    out = []
    Xtr, ytr = XY(tr, fl, stride)
    for sd in seed_list:
        m = make(sd) if make.__code__.co_argcount else make()
        t0 = time.time()
        m.fit(Xtr, ytr)
        tfit = time.time() - t0
        for r in te:
            Xs = np.column_stack([r['X'][k] for k in fl])
            t1 = time.time()
            y = m.predict(Xs)
            tp = (time.time() - t1) / len(y)
            out.append(dict(model=name, n_feat=len(fl), seed=sd, temp=r['temp'], prof=r['prof'],
                            n=len(y), fit_s=tfit, pred_us=1e6 * tp, **M.metrics(r['soc'], y)))
    return out


import warnings
warnings.filterwarnings('ignore')
if not os.path.exists('regressor_comparison_LOCO.csv'):
    rows = []
    for nm, mk in M.MODELS.items():
        seeds = (0,) if nm in ('Ridge', 'HGB (LSBoost-type)') else (0, 1, 2)
        rows += evaluate(mk, sel, nm, seeds)
        rows += evaluate(mk, F.ALL_FEATURES, nm + ' [all 31]', seeds)
    pd.DataFrame(rows).to_csv('regressor_comparison_LOCO.csv', index=False)

# feature-domain ablation (MLP, the regressor chosen by training CV)
G = F.FEATURE_GROUPS
abl = []
for nm, fl in [('time', G['time']), ('physics', G['physics']), ('frequency', G['frequency']),
               ('time+frequency', G['time'] + G['frequency']), ('time+physics', G['time'] + G['physics']),
               ('all domains (31)', F.ALL_FEATURES), ('consensus top-8', sel)]:
    abl += evaluate(M.mlp, fl, nm)
pd.DataFrame(abl).to_csv('domain_ablation_LOCO.csv', index=False)
print('ablation done', flush=True)

# leakage demonstration: elapsed time and Ah since test start
base = F.ALL_FEATURES
leak_fl = base + ['t_elapsed', 'Ah_cum']
Xtr, ytr = XY(tr, leak_fl, 4)
ml = M.mlp().fit(Xtr, ytr)
Xtr0, _ = XY(tr, base, 4)
m0 = M.mlp().fit(Xtr0, ytr)
lk = []
for bias in (0.0, 0.1):
    for r in te:
        Ic = r['I'] + bias
        Xc = F.make_features(r['V'], Ic, r['T'])
        Xc.update(F.leaky_features(r['t'], Ic))
        for nm, mdl, fl in (('with leaky features', ml, leak_fl), ('leakage-free (31 features)', m0, base)):
            y = mdl.predict(np.column_stack([Xc[k] for k in fl]))
            lk.append(dict(variant=nm, bias_A=bias, temp=r['temp'], prof=r['prof'], n=len(y),
                           **M.metrics(r['soc'], y)))
pd.DataFrame(lk).to_csv('leakage_demo_LOCO.csv', index=False)
print('leakage done', flush=True)
