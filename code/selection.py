"""Nested (per-fold) consensus ranking and regressor/feature-subset selection, using the
fold's training recordings only."""
import numpy as np
import pandas as pd
import features as F
import ml as M

CONFIGS = [(m, k) for m in ('HGB', 'MLP') for k in (8, 15, 31)]


def select(train, group_key, stride_rank=5, stride_cv=8, seed=0, log=print):
    feats = F.ALL_FEATURES
    X = np.vstack([np.column_stack([r['X'][k] for k in feats])[::stride_rank] for r in train])
    y = np.concatenate([r['soc'][::stride_rank] for r in train])
    g = np.concatenate([np.full(len(r['soc'][::stride_rank]), r['id']) for r in train])
    _, R = M.consensus_ranking(X, y, g, feats, seed)
    order = list(R.index)
    Xc = np.vstack([np.column_stack([r['X'][k] for k in order])[::stride_cv] for r in train])
    yc = np.concatenate([r['soc'][::stride_cv] for r in train])
    keys = sorted(set(r[group_key] for r in train))
    gc = np.concatenate([np.full(len(r['soc'][::stride_cv]), keys.index(r[group_key])) for r in train])
    rows = []
    for m, k in CONFIGS:
        rm, _ = M.group_cv_rmse(lambda: M.make_model(m, seed), Xc[:, :k], yc, gc, nfold=len(keys))
        rows.append(dict(model=m, k=k, cv_rmse_pct=100 * rm))
        log(f'  select {m} k={k}: {100 * rm:.2f}%')
    tab = pd.DataFrame(rows)
    b = tab.loc[tab.cv_rmse_pct.idxmin()]
    return dict(model=b.model, k=int(b.k), feats=order[:int(b.k)], order=order, table=tab, ranking=R)
