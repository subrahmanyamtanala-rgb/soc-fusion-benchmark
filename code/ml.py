"""Consensus feature selection, SoC regressors and normalised split-conformal intervals."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LassoCV, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

SEED = 0


def hgb(seed=SEED):
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=40, l2_regularization=1.0,
                                         random_state=seed)


def rf(seed=SEED):
    return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_samples=0.3,
                                 max_features=0.5, n_jobs=-1, random_state=seed)


def mlp(seed=SEED):
    return make_pipeline(StandardScaler(),
                         MLPRegressor(hidden_layer_sizes=(64, 64, 32), alpha=1e-4,
                                      learning_rate_init=1e-3, max_iter=60,
                                      early_stopping=True, random_state=seed))


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def make_model(name, seed=SEED):
    return {'HGB': hgb, 'MLP': mlp, 'RF': rf}[name](seed)


MODELS = {'HGB (LSBoost-type)': hgb, 'RandomForest': rf, 'MLP (FNN)': mlp, 'Ridge': ridge}


def consensus_ranking(X, y, groups, feats, seed=SEED):
    """Borda (mean-rank) consensus of five rankers. Returns DataFrame of ranks (1 = best)."""
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(y), size=min(30000, len(y)), replace=False)
    Xs, ys = X[sub], y[sub]
    scores = {}
    scores['Spearman'] = np.abs([spearmanr(Xs[:, j], ys)[0] for j in range(X.shape[1])])
    scores['MutualInfo'] = mutual_info_regression(Xs, ys, random_state=seed)
    r = rf(seed).fit(Xs, ys)
    scores['RF-impurity'] = r.feature_importances_
    las = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=seed, alphas=30)).fit(Xs, ys)
    scores['LASSO'] = np.abs(las[-1].coef_)
    # permutation importance of HGB on a group-held-out split (no row leakage)
    ug = np.unique(groups)
    hold = rng.choice(ug, size=max(1, len(ug) // 5), replace=False)
    tr, va = ~np.isin(groups, hold), np.isin(groups, hold)
    m = hgb(seed).fit(X[tr][::3], y[tr][::3])
    vi = np.where(va)[0]
    vi = rng.choice(vi, size=min(15000, len(vi)), replace=False)
    pi = permutation_importance(m, X[vi], y[vi], n_repeats=3, random_state=seed,
                                scoring='neg_root_mean_squared_error')
    scores['Permutation-HGB'] = pi.importances_mean
    S = pd.DataFrame(scores, index=feats)
    R = S.rank(ascending=False, method='average')
    R['consensus'] = R.mean(axis=1)
    return S, R.sort_values('consensus')


def group_cv_rmse(make, X, y, groups, nfold=5, seed=SEED):
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ug)
    folds = np.array_split(perm, min(nfold, len(ug)))
    oof = np.full(len(y), np.nan)
    for f in folds:
        va = np.isin(groups, f)
        m = make().fit(X[~va], y[~va])
        oof[va] = m.predict(X[va])
    return np.sqrt(np.mean((oof - y) ** 2)), oof


class NormalisedConformal:
    """Split/CV-conformal with a learned difficulty model sigma(x).
    score s = |y - mu(x)| / sigma(x);  interval mu(x) +/- q_{1-alpha} sigma(x)."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha

    def fit(self, Xcal, resid_oof, groups):
        """Proper split by recording: the difficulty model is fitted on half of the
        recordings' out-of-fold residuals, the quantile on the other half."""
        a = np.abs(resid_oof)
        ug = np.unique(groups)
        A = np.isin(groups, ug[0::2])
        self.sig = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                                 min_samples_leaf=100, random_state=SEED)
        self.sig.fit(Xcal[A], np.log(a[A] + 1e-3))
        s = a[~A] / self.sigma(Xcal[~A])
        n = len(s)
        self.q = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n))
        return self

    def sigma(self, X):
        return np.exp(self.sig.predict(X)) + 1e-3

    def halfwidth(self, X):
        return self.q * self.sigma(X)


def metrics(y, yh, mask=None):
    if mask is not None:
        y, yh = y[mask], yh[mask]
    e = yh - y
    return dict(RMSE=100 * np.sqrt(np.mean(e ** 2)), MAE=100 * np.mean(np.abs(e)),
                MaxAE=100 * np.max(np.abs(e)),
                R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
