"""Revision side studies on Protocol A (LOCO): regressor comparison, feature-domain ablation and
leakage test with three seeds and one training stride (every 4th sample); fault-size sweep."""
import os, sys, pickle, warnings
warnings.filterwarnings('ignore')
W = os.environ['CS_WORKDIR']
sys.path.insert(0, f"{W}/results/code")
import numpy as np, pandas as pd
import common as C, features as F, ml as M, experiment as X

OUT = f"{W}/.cache/rev"
STRIDE = 4
SEEDS = (0, 1, 2)
recs = C.load_standard()
for r in recs:
    r['X'].update(F.leaky_features(r['t'], r['I']))
tr = [r for r in recs if r['prof'] in C.TRAIN_P]
te = [r for r in recs if r['prof'] not in C.TRAIN_P]
sel = pickle.load(open(f"{OUT}/sel_LOCO.pkl", 'rb'))
order = sel['order']


def XY(rs, fl):
    return (np.vstack([np.column_stack([r['X'][k] for k in fl])[::STRIDE] for r in rs]),
            np.concatenate([r['soc'][::STRIDE] for r in rs]))


def evaluate(make, fl, name, seeds):
    out = []
    Xtr, ytr = XY(tr, fl)
    for sd in seeds:
        m = make(sd).fit(Xtr, ytr)
        for r in te:
            y = m.predict(np.column_stack([r['X'][k] for k in fl]))
            out.append(dict(model=name, n_feat=len(fl), seed=sd, temp=r['temp'], prof=r['prof'], n=len(y),
                            SSE=np.sum((y - r['soc']) ** 2), **M.metrics(r['soc'], y)))
    return out


f1 = f"{OUT}/side_regressors.csv"
if not os.path.exists(f1):
    rows = []
    for nm, mk, sds in [('Ridge', lambda s: M.ridge(), (0,)), ('Random forest', M.rf, SEEDS),
                        ('Gradient boosting', M.hgb, SEEDS), ('MLP', M.mlp, SEEDS)]:
        for k in (8, 15, 31):
            rows += evaluate(mk, order[:k], nm, sds)
        print(nm, flush=True)
    pd.DataFrame(rows).to_csv(f1, index=False)

f2 = f"{OUT}/side_ablation.csv"
if not os.path.exists(f2):
    G = F.FEATURE_GROUPS
    rows = []
    for nm, fl in [('time', G['time']), ('physics', G['physics']), ('frequency', G['frequency']),
                   ('time+frequency', G['time'] + G['frequency']), ('time+physics', G['time'] + G['physics']),
                   ('all domains (31)', F.ALL_FEATURES)]:
        rows += evaluate(M.mlp, fl, nm, SEEDS)
    pd.DataFrame(rows).to_csv(f2, index=False)
    print('ablation', flush=True)

f3 = f"{OUT}/side_leakage.csv"
if not os.path.exists(f3):
    rows = []
    for sd in SEEDS:
        for nm, fl in (('with leaky features', F.ALL_FEATURES + ['t_elapsed', 'Ah_cum']),
                       ('leakage-free (31 features)', F.ALL_FEATURES)):
            Xtr, ytr = XY(tr, fl)
            m = M.mlp(sd).fit(Xtr, ytr)
            for bias in (-0.1, 0.0, 0.1):
                for r in te:
                    Ic = r['I'] + bias
                    Xc = F.make_features(r['V'], Ic, r['T'])
                    Xc.update(F.leaky_features(r['t'], Ic))
                    y = m.predict(np.column_stack([Xc[k] for k in fl]))
                    rows.append(dict(variant=nm, seed=sd, bias_A=bias, temp=r['temp'], prof=r['prof'], n=len(y),
                                     SSE=np.sum((y - r['soc']) ** 2), **M.metrics(r['soc'], y)))
    pd.DataFrame(rows).to_csv(f3, index=False)
    print('leakage', flush=True)

f4 = f"{OUT}/side_sweep.pkl"
if not os.path.exists(f4):
    sw = {}
    for b in (-0.5, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.5):
        sw[f'I offset {b:+.2f} A'] = dict(ds0=0.0, bias=b, nV=0.0, nI=0.0, kind='I', val=b)
    for d in (-0.4, -0.3, -0.2, -0.1):
        sw[f'init error {100 * d:+.0f} pp'] = dict(ds0=d, bias=0.0, nV=0.0, nI=0.0, kind='s0', val=d)
    for v in (-0.02, -0.01, 0.01, 0.02):
        sw[f'V offset {1000 * v:+.0f} mV'] = dict(ds0=0.0, bias=0.0, nV=0.0, nI=0.0, bV=v, kind='V', val=v)
    res = X.run_protocol('LOCO-sweep', tr, te, sel['feats'], 'prof', model=sel['model'], seed=0,
                         scenarios=sw, with_mhe=False, keep_traces=False)
    res['sweep'] = sw
    pickle.dump(res, open(f4, 'wb'))
    print('sweep', flush=True)
print('SIDE DONE', flush=True)
