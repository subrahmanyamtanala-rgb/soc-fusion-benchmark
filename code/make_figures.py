"""Draw all result figures from the saved result files (run from the results/ folder)."""
import os, glob, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

W = os.environ['CS_WORKDIR']
OUT = 'manuscript/figures'
os.makedirs(OUT, exist_ok=True)
R = {os.path.basename(f)[7:-4]: pickle.load(open(f, 'rb'))
     for f in sorted(glob.glob(f"{W}/.cache/final2_*.pkl"))}
rows = pd.read_csv('fusion_results_all_records.csv')
cover = pd.read_csv('conformal_coverage.csv')
rank = pd.read_csv('feature_ranking_consensus.csv', index_col=0)
msel = pd.read_csv('model_selection_cv.csv')

EST_ORDER = ['Coulomb counting', 'ECM-EKF', 'ECM-EKF + bias state', 'ML only',
             'CC+ML KF (conformal)', 'Hybrid EKF, constant weight',
             'Hybrid EKF, conformal weight', 'CP-MHE (proposed)']
EST_LABEL = {'Coulomb counting': 'Coulomb counting', 'ECM-EKF': 'ECM-EKF',
             'ECM-EKF + bias state': 'ECM-EKF + offset state', 'ML only': 'MLP regressor only',
             'CC+ML KF (conformal)': 'CC + MLP KF (conformal)',
             'Hybrid EKF, constant weight': 'Hybrid EKF (constant weight)',
             'Hybrid EKF, conformal weight': 'Hybrid EKF (conformal weight)',
             'CP-MHE (proposed)': 'CP-MHE (conformal weight)'}
COL = {'Coulomb counting': '#9e9e9e', 'ECM-EKF': '#4c72b0', 'ECM-EKF + bias state': '#8172b2',
       'ML only': '#55a868', 'CC+ML KF (conformal)': '#64b5cd',
       'Hybrid EKF, constant weight': '#c49c94', 'Hybrid EKF, conformal weight': '#dd8452',
       'CP-MHE (proposed)': '#c44e52'}
DOM_COL = {'time': '#4c72b0', 'physics': '#dd8452', 'frequency': '#55a868'}
import features as F
DOM = {f: d for d, fl in F.FEATURE_GROUPS.items() for f in fl}
SCN = ['S0 nominal', 'S1 init. error -20%', 'S2 current offset +0.1 A', 'S3 combined + noise']
SCN_SHORT = ['S0', 'S1', 'S2', 'S3']


def pooled(d):
    return np.sqrt(np.average(d.RMSE ** 2, weights=d.n))


def finish(fig, name, final_w=7.2):
    path = f'{OUT}/{name}.pdf'
    fig.savefig(path)
    png = f"{W}/.cache/{name}.png"
    fig.savefig(png)
    found = render_check(fig, final_width_in=final_w, min_pt=7)
    print(name, {k: v for k, v in found.items() if v} or 'nothing found')
    plt.close(fig)


# --------------------------------------------------------------- Fig 2: feature ranking + selection
# Methods: fig_selection
# 1. Five rankers scored the 31 causal features on the 25 LOCO training recordings (every 5th sample).
# 2. Each ranker's ranks (1 = most relevant) are shown; features are ordered by the mean rank (Borda consensus).
# 3. Right: leave-profile-out cross-validation RMSE on the training recordings for two regressors and three nested subsets of the consensus order.
fig = plt.figure(figsize=(7.2, 4.9))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.55)
ax = fig.add_subplot(gs[0])
cols = ['Spearman', 'MutualInfo', 'RF-impurity', 'LASSO', 'Permutation-HGB', 'consensus']
M_ = rank[cols].values
im = ax.imshow(M_, aspect='auto', cmap='viridis_r', vmin=1, vmax=31)
ax.set_yticks(range(len(rank)))
ax.set_yticklabels(rank.index, fontsize=7)
for t, f in zip(ax.get_yticklabels(), rank.index):
    t.set_color(DOM_COL[DOM[f]])
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(['Spearman', 'MI', 'RF', 'LASSO', 'Perm.', 'Mean'], rotation=0)
ax.axhline(7.5, color='w', lw=1.2)
ax.text(-0.5, 7.5, 'top-8 ', color='k', va='center', ha='right', fontsize=7, clip_on=False, transform=ax.transData) if False else None
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
cb.set_label('Rank (1 = most relevant)')
cb.set_ticks([1, 10, 20, 31])
ax.set_title('Voltage and ECM features rank highest')
for d, c in DOM_COL.items():
    ax.plot([], [], 's', color=c, label=f'{d} domain')
ax.legend(loc='upper left', bbox_to_anchor=(-0.45, -0.07), ncol=3, frameon=False, fontsize=7,
          handletextpad=0.2, columnspacing=0.8)
panel_letter(ax, 'a', dx=-0.42)
ax2 = fig.add_subplot(gs[1])
subs = ['top-8', 'top-15', 'all-31']
xx = np.arange(3)
for i, (mn, c) in enumerate([('HGB', '#4c72b0'), ('MLP', '#55a868')]):
    v = [msel[(msel.model == mn) & (msel.features == s)].LPO_CV_RMSE_pct.values[0] for s in subs]
    ax2.bar(xx + (i - 0.5) * 0.36, v, 0.34, color=c, label='Gradient boosting' if mn == 'HGB' else 'MLP')
    for x_, v_ in zip(xx + (i - 0.5) * 0.36, v):
        ax2.text(x_, v_ + 0.08, f'{v_:.1f}', ha='center', fontsize=7)
ax2.set_xticks(xx)
ax2.set_xticklabels(['8', '15', '31'])
ax2.set_xlabel('Features kept (consensus order)')
ax2.set_ylabel('Leave-profile-out CV RMSE (%)')
ax2.set_title('Pruning hurts the MLP')
ax2.legend(frameon=False, loc='upper right', fontsize=7, bbox_to_anchor=(1.0, 0.93))
ax2.set_ylim(0, 7.6)
goodness_arrow(ax2, 'lower = better', loc='upper left')
panel_letter(ax2, 'b')
finish(fig, 'fig_selection')

# --------------------------------------------------------------- Fig: coverage
# Methods: fig_coverage
# 1. Normalised split-conformal intervals (target 90 %) from out-of-fold residuals of the training recordings.
# 2. Coverage = share of 1 Hz test samples whose reference SoC lies inside the interval, pooled per test temperature.
# 3. LOCO and LOTO: nominal sensors (S0); Trise: aged cell with drifting temperature, S0.
cv = cover.copy()
cv['grp'] = cv.protocol.str.replace(r'(LOTO).*', r'\1', regex=True)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.35))
mk = {'LOCO': ('o', '#4c72b0', 'Unseen drive cycles (LOCO)'), 'LOTO': ('s', '#dd8452', 'Unseen temperature (LOTO)'),
      'TRISE': ('^', '#c44e52', 'Aged cell, drifting T (Trise)')}
temps = [-20, -10, 0, 10, 25]
for g, (m, c, lab) in mk.items():
    d = cv[cv.grp == g].groupby('temp').apply(lambda x: pd.Series(dict(
        cov=np.average(x.coverage, weights=x.n), hw=np.average(x.mean_halfwidth, weights=x.n))),
        include_groups=False)
    axs[0].plot(d.index, 100 * d['cov'], m + '-', color=c, label=lab, ms=5, lw=1.2)
    axs[1].plot(d.index, d['hw'], m + '-', color=c, label=lab, ms=5, lw=1.2)
axs[0].axhline(90, color='0.4', ls='--', lw=0.8)
axs[0].text(26, 91.5, 'target 90 %', fontsize=7, color='0.3', ha='right')
axs[0].set_ylabel('Empirical coverage (%)')
axs[0].set_ylim(0, 105)
axs[0].set_title('Coverage holds for unseen cycles only')
axs[1].set_ylabel('Mean half-width (SoC %)')
axs[1].set_yscale('log')
axs[1].set_yticks([1, 2, 5, 10, 20])
axs[1].set_yticklabels(['1', '2', '5', '10', '20'])
axs[1].set_title('Intervals widen where data are sparse')
for a in axs:
    a.set_xlabel('Ambient temperature (°C)')
    a.set_xticks(temps)
    a.margins(x=0.06)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=7, loc='upper center', ncol=3, bbox_to_anchor=(0.5, -0.02))
panel_letter(axs[0], 'a')
panel_letter(axs[1], 'b')
finish(fig, 'fig_coverage')

# --------------------------------------------------------------- Fig: example traces (LOCO, S3)
# Methods: fig_traces
# 1. LOCO protocol, UDDS cycle at 0 degC ambient, scenario S3 (-20 % initial SoC error, +0.1 A current offset, noise).
# 2. Reference SoC is the laboratory Coulomb count from full charge; all estimators see the corrupted signals.
# 3. Band: MLP output +/- conformal half-width; bottom: current-offset estimates of the bias-augmented estimators.
key = ('S3 combined + noise', 0, 'UDDS')
tr_ = R['LOCO']['traces'][key]
s0 = R['LOCO']['traces'][('S0 nominal', 0, 'UDDS')]
t = tr_['t'] / 3600
fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.4), sharex=True,
                        gridspec_kw=dict(height_ratios=[2.2, 1.2, 0.9], hspace=0.12))
ax = axs[0]
ax.fill_between(t, 100 * (s0['ml'] - s0['h']), 100 * (s0['ml'] + s0['h']), color=COL['ML only'], alpha=0.18, lw=0,
                label='MLP ± conformal half-width (S0)')
ax.plot(t, 100 * tr_['soc'], color='k', lw=1.6, label='Reference')
for e in ['Coulomb counting', 'ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'Hybrid EKF, conformal weight']:
    ax.plot(t, 100 * np.clip(tr_[e], 0, 1.05), color=COL[e], lw=0.9 if e != 'Hybrid EKF, conformal weight' else 1.3,
            label=EST_LABEL[e], alpha=0.9 if e != 'ML only' else 0.6)
ax.set_ylabel('SoC (%)')
ax.set_title('UDDS at 0 \u00b0C, S3: initial error, current offset and noise')
ax.legend(frameon=False, fontsize=7, ncol=2, loc='lower left')
ax.set_ylim(-28, 106)
ax.set_yticks([0, 20, 40, 60, 80, 100])
panel_letter(ax, 'a', dx=-0.08)
ax = axs[1]
for e in ['Coulomb counting', 'ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'Hybrid EKF, conformal weight']:
    ax.plot(t, 100 * (np.clip(tr_[e], 0, 1.05) - tr_['soc']), color=COL[e], lw=0.9, alpha=0.9)
ax.axhline(0, color='0.5', lw=0.6)
ax.set_ylim(-12, 12)
ax.set_ylabel('Error (pp)')
ax.text(0.99, 0.04, 'Coulomb counting below axis (\u2212' + f"{abs(100*(tr_['Coulomb counting'][-1]-tr_['soc'][-1])):.0f}" + ' pp at end)', transform=ax.transAxes, ha='right', fontsize=7, color=COL['Coulomb counting'])
panel_letter(ax, 'b', dx=-0.08)
ax = axs[2]
ax.plot(t, tr_['bias_hekf'], color=COL['Hybrid EKF, conformal weight'], lw=1.2, label='Hybrid EKF (conformal)')
ax.axhline(0.1, color='k', ls='--', lw=0.8, label='True offset 0.1 A')
ax.set_ylabel('Offset (A)')
ax.set_xlabel('Time (h)')
ax.set_ylim(-0.12, 0.25)
ax.legend(frameon=False, fontsize=7, loc='upper right', ncol=2)
panel_letter(ax, 'c', dx=-0.08)
finish(fig, 'fig_traces')

# --------------------------------------------------------------- Fig: pooled RMSE heatmap
# Methods: fig_rmse_heatmap
# 1. RMSE pooled over all 1 Hz samples of each protocol's test recordings (sqrt of the sample-weighted mean square).
# 2. Columns: protocol x sensor scenario; rows: estimators. Values in SoC percentage points.
a = rows[rows.window == 'all']
P = a.groupby(['protocol_group', 'scenario', 'estimator']).apply(pooled, include_groups=False)
grp = ['LOCO', 'LOTO', 'TRISE']
glab = {'LOCO': 'Unseen cycles', 'LOTO': 'Unseen temperature', 'TRISE': 'Aged, drifting T'}
Mx = np.array([[P[(g, s, e)] for g in grp for s in SCN] for e in EST_ORDER])
fig, ax = plt.subplots(figsize=(6.3, 3.4))
im = ax.imshow(np.log10(Mx), cmap='magma_r', aspect='auto', vmin=np.log10(0.8), vmax=np.log10(25))
for i in range(Mx.shape[0]):
    for j in range(Mx.shape[1]):
        v = Mx[i, j]
        ax.text(j, i, f'{v:.2f}' if v < 1 else f'{v:.1f}', ha='center', va='center', fontsize=7.2,
                color='w' if np.log10(v) > 0.85 else 'k')
ax.set_yticks(range(len(EST_ORDER)))
ax.set_yticklabels([EST_LABEL[e] for e in EST_ORDER])
ax.set_xticks(range(12))
ax.set_xticklabels(SCN_SHORT * 3)
for k, g in enumerate(grp):
    ax.text(4 * k + 1.5, -1.0, glab[g], ha='center', va='bottom', fontsize=8)
    if k:
        ax.axvline(4 * k - 0.5, color='w', lw=2)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_ticks(np.log10([1, 2, 5, 10, 20]))
cb.set_ticklabels(['\u22641', '2', '5', '10', '20'])
cb.set_label('Pooled RMSE (SoC %)')
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
finish(fig, 'fig_rmse_heatmap')

# --------------------------------------------------------------- Fig: per-temperature S3
# Methods: fig_temp_s3
# 1. Scenario S3 (initial error, current offset, noise). RMSE pooled over the test recordings at each ambient temperature.
# 2. LOCO: drive-cycle types unseen in training; LOTO: the plotted temperature was absent from training; Trise: aged cell, drifting temperature.
sel_est = ['ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'CC+ML KF (conformal)', 'Hybrid EKF, conformal weight']
s3 = a[a.scenario == 'S3 combined + noise']
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.3, width_ratios=[5, 5, 2.4]))
for ax, g in zip(axs, grp):
    d = s3[s3.protocol_group == g]
    tt = sorted(d.temp.unique())
    xs = np.arange(len(tt))
    for j, e in enumerate(sel_est):
        v = [pooled(d[(d.temp == T_) & (d.estimator == e)]) for T_ in tt]
        ax.plot(xs, v, 'o-', color=COL[e], ms=3.5, lw=1.0, label=EST_LABEL[e])
    ax.set_xticks(xs)
    ax.set_xticklabels([str(T_) for T_ in tt])
    ax.set_yscale('log')
    ax.set_yticks([0.5, 1, 2, 5, 10])
    ax.set_yticklabels(['0.5', '1', '2', '5', '10'])
    ax.set_ylim(0.4, 20)
    ax.set_title(glab[g])
    ax.set_xlabel('Ambient (°C)')
    ax.margins(x=0.12)
axs[0].set_ylabel('RMSE under S3 (SoC %)')
for ax in axs[1:]:
    ax.set_yticklabels([])
axs[0].legend(frameon=False, fontsize=6.5, loc='upper right')
for ax, l in zip(axs, 'abc'):
    panel_letter(ax, l)
finish(fig, 'fig_temp_s3')

# --------------------------------------------------------------- Fig: leakage + domain ablation
# Methods: fig_leakage
# 1. LOCO split; MLP regressor trained on the 25 training recordings (every 4th sample), tested on the 20 standard-cycle recordings.
# 2. Left: the 31 leakage-free features versus the same set plus elapsed time and charge since test start; sensors nominal or with a +0.1 A current offset fed to all features.
# 3. Right: the same MLP trained on each feature domain or combination; RMSE pooled over all test samples (one seed).
lk = pd.read_csv('leakage_demo_LOCO.csv')
ab = pd.read_csv('domain_ablation_LOCO.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.55, width_ratios=[1, 1.35]))
ax = axs[0]
vv = {(v, b): pooled(g) for (v, b), g in lk.groupby(['variant', 'bias_A'])}
xx = np.arange(2)
for i, (v, c, lab) in enumerate([('leakage-free (31 features)', '#55a868', 'Leakage-free (31)'),
                                 ('with leaky features', '#c44e52', '+ elapsed time, Ah')]):
    vals = [vv[(v, 0.0)], vv[(v, 0.1)]]
    ax.bar(xx + (i - 0.5) * 0.36, vals, 0.34, color=c, label=lab)
    for x_, v_ in zip(xx + (i - 0.5) * 0.36, vals):
        ax.text(x_, v_ + 0.12, f'{v_:.1f}', ha='center', fontsize=7)
ax.set_xticks(xx)
ax.set_xticklabels(['Nominal', '+0.1 A offset'])
ax.set_ylabel('RMSE, unseen cycles (%)')
ax.set_ylim(0, 7.8)
ax.set_title('Leaky features hide drift')
ax.legend(frameon=False, fontsize=7, loc='upper left')
panel_letter(ax, 'a')
ax = axs[1]
order_ab = ['frequency', 'physics', 'consensus top-8', 'time', 'time+frequency', 'time+physics', 'all domains (31)']
lab_ab = {'frequency': 'Frequency (7)', 'physics': 'Physics (6)', 'consensus top-8': 'Consensus top-8',
          'time': 'Time (18)', 'time+frequency': 'Time + freq. (25)', 'time+physics': 'Time + physics (24)',
          'all domains (31)': 'All domains (31)'}
v = [pooled(ab[ab.model == m]) for m in order_ab]
ys = np.arange(len(order_ab))
ax.barh(ys, v, color=['#55a868' if m == 'all domains (31)' else '#9e9e9e' for m in order_ab], height=0.6)
for y_, v_ in zip(ys, v):
    ax.text(v_ * 1.08, y_, f'{v_:.2f}', va='center', fontsize=7)
ax.set_yticks(ys)
ax.set_yticklabels([lab_ab[m] for m in order_ab])
ax.set_xscale('log')
ax.set_xticks([1, 3, 10, 30])
ax.set_xticklabels(['1', '3', '10', '30'])
ax.set_xlim(0.8, 60)
ax.set_xlabel('RMSE, unseen cycles (%)')
ax.set_title('Time-domain features carry most of it')
panel_letter(ax, 'b', dx=-0.5)
finish(fig, 'fig_leakage')
