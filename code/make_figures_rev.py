"""Figures for the revised manuscript, drawn from the aggregated revision tables
(run from results/ after aggregate_rev.py and side_revision.py)."""
import glob as _glob, os, pathlib, sys
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
os.chdir(os.environ['CS_WORKDIR'] + '/results')
sys.path.insert(0, 'code')
apply_figure_style(sizes=(9, 8, 7))
import glob, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import features as F

W = os.environ['CS_WORKDIR']
D = f"{W}/.cache/rev"
OUT = 'manuscript/figures'
os.makedirs(OUT, exist_ok=True)
summ = pd.read_csv('revision/summary_rmse.csv')
cov = pd.read_csv('revision/coverage.csv')
s3t = pd.read_csv('revision/S3_by_temperature.csv')
sel = pd.read_csv('revision/selection.csv')
rank = pd.read_csv('revision/ranking_LOCO.csv', index_col=0)

EST_ORDER = ['Coulomb counting', 'ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'CC+ML KF (conformal)',
             'Hybrid EKF, constant weight', 'Hybrid EKF, conformal weight', 'Hybrid EKF, adaptive conformal',
             'CP-MHE']
EST_LABEL = {'Coulomb counting': 'Coulomb counting', 'ECM-EKF': 'ECM-EKF (tuned)',
             'ECM-EKF + bias state': 'ECM-EKF + offset state (tuned)', 'ML only': 'MLP regressor only',
             'CC+ML KF (conformal)': 'CC + MLP KF (conformal)',
             'Hybrid EKF, constant weight': 'Hybrid EKF, constant weight',
             'Hybrid EKF, conformal weight': 'Hybrid EKF, conformal weight',
             'Hybrid EKF, adaptive conformal': 'Hybrid EKF, adaptive (label-free)',
             'CP-MHE': 'CP-MHE (seed 0)'}
COL = {'Coulomb counting': '#9e9e9e', 'ECM-EKF': '#4c72b0', 'ECM-EKF + bias state': '#8172b2',
       'ML only': '#55a868', 'CC+ML KF (conformal)': '#64b5cd', 'Hybrid EKF, constant weight': '#c49c94',
       'Hybrid EKF, conformal weight': '#dd8452', 'Hybrid EKF, adaptive conformal': '#c44e52', 'CP-MHE': '#937860'}
SCN = ['S0 nominal', 'S1 init. error -20%', 'S2 current offset +0.1 A', 'S3 combined + noise']
GRP = ['LOCO', 'LOTO', 'TRISE']
GLAB = {'LOCO': 'Unseen cycles', 'LOTO': 'Unseen temperature', 'TRISE': 'Aged, drifting T'}
DOM = {f: d for d, fl in F.FEATURE_GROUPS.items() for f in fl}
DOM_COL = {'time': '#4c72b0', 'physics': '#dd8452', 'frequency': '#55a868'}
READ = {'V': 'V', 'I': 'I', 'T': 'T', 'V_m10': 'V mean 10 s', 'I_m10': 'I mean 10 s', 'V_m60': 'V mean 60 s',
        'I_m60': 'I mean 60 s', 'V_m300': 'V mean 300 s', 'I_m300': 'I mean 300 s', 'V_s30': 'V std 30 s',
        'I_s30': 'I std 30 s', 'V_s120': 'V std 120 s', 'I_s120': 'I std 120 s', 'P_m60': 'power mean 60 s',
        'dV': 'ΔV', 'dI': 'ΔI', 'dT60': 'T rise 60 s', 'V_min300': 'V min 300 s', 'ecm_R0': 'RLS R0',
        'ecm_R1': 'RLS R1', 'ecm_tau': 'RLS τ', 'ecm_ocv': 'RLS OCV', 'v_ir': 'V − R0·I', 'v_pol': 'V − OCV',
        'V_pw_lo': 'V power <0.05 Hz', 'V_pw_mid': 'V power 0.05–0.2 Hz', 'V_pw_hi': 'V power >0.2 Hz',
        'I_pw_lo': 'I power <0.05 Hz', 'I_pw_mid': 'I power 0.05–0.2 Hz', 'I_pw_hi': 'I power >0.2 Hz',
        'Zmid': '|Z| 0.05–0.2 Hz'}


def pooled(g):
    return 100 * np.sqrt(g.SSE.sum() / g.n.sum())


def finish(fig, name, final_w=7.2):
    fig.savefig(f'{OUT}/{name}.pdf')
    fig.savefig(f"{W}/.cache/{name}.png")
    found = render_check(fig, final_width_in=final_w, min_pt=7)
    print(name, {k: v for k, v in found.items() if v} or 'nothing found')
    plt.close(fig)


def R(g, sc, e):
    r = summ[(summ.group == g) & (summ.scenario == sc) & (summ.estimator == e)]
    return r.iloc[0] if len(r) else None


# ------------------------------------------------------------------ selection (Protocol A fold)
# Methods: fig_selection
# 1. Five rankers scored the 31 causal features on the 25 Protocol-A training recordings (every 5th sample); features ordered by the mean of the five ranks.
# 2. Right: group-wise CV RMSE on those training recordings (leave one training profile out, every 8th sample, seed 0) for two regressors on nested subsets of that order.
fig = plt.figure(figsize=(7.2, 5.0))
gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.75)
ax = fig.add_subplot(gs[0])
cols = ['Spearman', 'MutualInfo', 'RF-impurity', 'LASSO', 'Permutation-HGB', 'consensus']
im = ax.imshow(rank[cols].values, aspect='auto', cmap='viridis_r', vmin=1, vmax=31)
ax.set_yticks(range(len(rank)))
ax.set_yticklabels([READ[f] for f in rank.index], fontsize=7)
for t, f in zip(ax.get_yticklabels(), rank.index):
    t.set_color(DOM_COL[DOM[f]])
ax.set_xticks(range(6))
ax.set_xticklabels(['Spear.', 'MI', 'RF', 'LASSO', 'Perm.', 'Mean'])
for k in (7.5, 14.5):
    ax.axhline(k, color='w', lw=1.2)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
cb.set_label('Rank (1 = most relevant)')
cb.set_ticks([1, 10, 20, 31])
ax.set_title('Consensus ranking (Protocol A fold)')
for d, c in DOM_COL.items():
    ax.plot([], [], 's', color=c, label=f'{d}')
ax.legend(loc='upper left', bbox_to_anchor=(-0.6, -0.04), ncol=3, frameon=False, fontsize=7, handletextpad=0.2)
panel_letter(ax, 'a', dx=-0.62)
ax2 = fig.add_subplot(gs[1])
s = sel[sel.fold == 'LOCO']
xx = np.arange(3)
for i, (mn, c, lab) in enumerate([('HGB', '#4c72b0', 'Gradient boosting'), ('MLP', '#55a868', 'MLP')]):
    v = [s[(s.model == mn) & (s.k == k)].cv_rmse_pct.values[0] for k in (8, 15, 31)]
    ax2.bar(xx + (i - 0.5) * 0.36, v, 0.34, color=c, label=lab)
    for x_, v_ in zip(xx + (i - 0.5) * 0.36, v):
        ax2.text(x_, v_ + 0.1, f'{v_:.1f}', ha='center', fontsize=7)
ax2.set_xticks(xx)
ax2.set_xticklabels(['8', '15', '31'])
ax2.set_xlabel('Features kept (consensus order)')
ax2.set_ylabel('Group-wise CV RMSE on training (%)')
ax2.set_title('Pruning hurts the MLP')
ax2.set_ylim(0, 1.25 * s.cv_rmse_pct.max())
ax2.legend(frameon=False, fontsize=7, loc='upper right', bbox_to_anchor=(1, 0.93))
goodness_arrow(ax2, 'lower = better', loc='upper left')
panel_letter(ax2, 'b')
finish(fig, 'fig_selection')

# ------------------------------------------------------------------ leakage + ablation (3 seeds)
# Methods: fig_leakage
# 1. Protocol A; MLP trained on the 25 training recordings (every 4th sample), three seeds; RMSE pooled over the 20 test recordings, bars = mean, ticks = the three seeds.
# 2. Left: 31 leakage-free features vs the same plus elapsed time and Ah since test start; current offset 0 or +/-0.1 A added to the measured current fed to all features.
# 3. Right: the same MLP trained on each feature domain or combination.
lk = pd.read_csv(f"{D}/side_leakage.csv")
ab = pd.read_csv(f"{D}/side_ablation.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.6, width_ratios=[1.1, 1.3]))
ax = axs[0]
biases = [-0.1, 0.0, 0.1]
for i, (v, c, lab) in enumerate([('leakage-free (31 features)', '#55a868', 'Leakage-free (31)'),
                                 ('with leaky features', '#c44e52', '+ elapsed time, Ah')]):
    for j, b in enumerate(biases):
        per = lk[(lk.variant == v) & (lk.bias_A == b)].groupby('seed').apply(pooled, include_groups=False).values
        x = j + (i - 0.5) * 0.36
        ax.bar(x, per.mean(), 0.34, color=c, label=lab if j == 0 else None)
        ax.plot([x] * len(per), per, '_', color='k', ms=6, mew=1)
        ax.text(x, per.max() + 0.25, f'{per.mean():.1f}', ha='center', fontsize=7)
ax.set_xticks(range(3))
ax.set_xticklabels(['−0.1 A', '0', '+0.1 A'])
ax.set_xlabel('Current-sensor offset')
ax.set_ylabel('RMSE, unseen cycles (%)')
ax.set_ylim(0, 9)
ax.set_title('Leaky features hide drift')
ax.legend(frameon=False, fontsize=7, loc='upper center', ncol=1)
panel_letter(ax, 'a')
ax = axs[1]
order_ab = ['frequency', 'physics', 'time+physics', 'all domains (31)', 'time', 'time+frequency']
lab_ab = {'frequency': 'Frequency (7)', 'physics': 'Physics (6)', 'time': 'Time (18)',
          'time+frequency': 'Time + freq. (25)', 'time+physics': 'Time + physics (24)', 'all domains (31)': 'All (31)'}
ys = np.arange(len(order_ab))
for y_, m in zip(ys, order_ab):
    per = ab[ab.model == m].groupby('seed').apply(pooled, include_groups=False).values
    ax.barh(y_, per.mean(), height=0.6, color='#55a868' if m == 'all domains (31)' else '#9e9e9e')
    ax.plot(per, [y_] * len(per), '|', color='k', ms=7, mew=1)
    ax.text(per.max() * 1.12, y_, f'{per.mean():.2f}', va='center', fontsize=7)
ax.set_yticks(ys)
ax.set_yticklabels([lab_ab[m] for m in order_ab])
ax.set_xscale('log')
ax.set_xticks([1, 3, 10, 30])
ax.set_xticklabels(['1', '3', '10', '30'])
ax.set_xlim(0.7, 60)
ax.set_xlabel('RMSE, unseen cycles (%)')
ax.set_title('Feature domains (MLP, 3 seeds)')
panel_letter(ax, 'b', dx=-0.55)
finish(fig, 'fig_leakage')

# ------------------------------------------------------------------ coverage
# Methods: fig_coverage
# 1. Normalised split-conformal intervals (target 90 %), refitted in each fold and seed from out-of-fold residuals of the training recordings.
# 2. Coverage = share of 1 Hz test samples inside the interval under nominal sensors, pooled per test temperature and averaged over 3 seeds; error bars = SD over seeds.
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.35))
mk = {'LOCO': ('o', '#4c72b0', 'Unseen cycles (A)'), 'LOTO': ('s', '#dd8452', 'Unseen temperature (B)'),
      'TRISE': ('^', '#c44e52', 'Aged cell, drifting T (C)')}
for g, (m, c, lab) in mk.items():
    d = cov[cov.group == g].sort_values('temp')
    axs[0].errorbar(d.temp, 100 * d.coverage, yerr=100 * d.cov_sd_seeds.fillna(0), fmt=m + '-', color=c,
                    label=lab, ms=5, lw=1.2, capsize=2)
    axs[1].plot(d.temp, d.halfwidth, m + '-', color=c, ms=5, lw=1.2)
axs[0].axhline(90, color='0.4', ls='--', lw=0.8)
axs[0].text(-21, 72, 'target 90 %', fontsize=7, color='0.3', ha='left')
axs[0].set_ylabel('Empirical coverage (%)')
axs[0].set_ylim(0, 105)
axs[0].set_title('Coverage collapses on the aged cell')
axs[1].set_ylabel('Mean half-width (SoC pp)')
axs[1].set_yscale('log')
axs[1].set_yticks([1, 2, 5, 10, 20])
axs[1].set_yticklabels(['1', '2', '5', '10', '20'])
axs[1].set_title('Half-width per temperature')
for a in axs:
    a.set_xlabel('Ambient temperature (°C)')
    a.set_xticks([-20, -10, 0, 10, 25])
    a.margins(x=0.06)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=7, loc='upper center', ncol=3, bbox_to_anchor=(0.5, -0.02))
panel_letter(axs[0], 'a')
panel_letter(axs[1], 'b')
finish(fig, 'fig_coverage')

# ------------------------------------------------------------------ traces (Protocol A, seed 0, S3)
# Methods: fig_traces
# 1. Protocol A, seed 0; UDDS at -10 degC ambient (recording starts with a 2 h rest at full charge); scenario S3 (-20 pp initial error, +0.1 A offset, noise).
# 2. Reference SoC = laboratory Coulomb count from full charge; every estimator sees the corrupted signals.
# 3. Band: MLP output +/- conformal half-width under nominal sensors; bottom: offset estimates of the two hybrid EKFs.
res0 = pickle.load(open(f"{D}/res_LOCO_s0.pkl", 'rb'))
key = ('S3 combined + noise', -10, 'UDDS')
tr_ = res0['traces'][key]
n0 = res0['traces'][('S0 nominal', -10, 'UDDS')]
t = (tr_['t'] - tr_['t'][0]) / 3600
fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.2, 0.9], hspace=0.12))
ax = axs[0]
ax.fill_between(t, 100 * (n0['ml'] - n0['h']), 100 * (n0['ml'] + n0['h']), color=COL['ML only'], alpha=0.18, lw=0,
                label='MLP ± conformal half-width (S0)')
ax.plot(t, 100 * tr_['soc'], color='k', lw=1.6, label='Reference')
show = ['Coulomb counting', 'ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'Hybrid EKF, conformal weight',
        'Hybrid EKF, adaptive conformal']
for e in show:
    ax.plot(t, 100 * np.clip(tr_[e], 0, 1), color=COL[e], lw=1.2 if e.startswith('Hybrid') else 0.9,
            label=EST_LABEL[e], alpha=0.6 if e == 'ML only' else 0.95)
ax.set_ylabel('SoC (%)')
ax.set_ylim(-30, 106)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_title('UDDS at −10 °C, S3: initial error, current offset and noise')
ax.legend(frameon=False, fontsize=7, ncol=2, loc='lower left')
panel_letter(ax, 'a', dx=-0.08)
ax = axs[1]
for e in show:
    ax.plot(t, 100 * (np.clip(tr_[e], 0, 1) - tr_['soc']), color=COL[e], lw=0.9)
ax.axhline(0, color='0.5', lw=0.6)
ax.set_ylim(-22, 12)
ax.set_ylabel('Error (pp)')
cc_end = 100 * (np.clip(tr_['Coulomb counting'][-1], 0, 1) - tr_['soc'][-1])
panel_letter(ax, 'b', dx=-0.08)
ax = axs[2]
ax.plot(t, tr_['bias_hekf'], color=COL['Hybrid EKF, conformal weight'], lw=1.2, label='Hybrid EKF, conformal')
ax.plot(t, tr_['bias_adapt'], color=COL['Hybrid EKF, adaptive conformal'], lw=1.2, label='Hybrid EKF, adaptive')
ax.axhline(0.1, color='k', ls='--', lw=0.8, label='True offset 0.1 A')
ax.set_ylabel('Offset (A)')
ax.set_xlabel('Time (h)')
ax.set_ylim(-0.7, 0.8)
ax.legend(frameon=False, fontsize=7, loc='upper left', ncol=3)
panel_letter(ax, 'c', dx=-0.08)
finish(fig, 'fig_traces')

# ------------------------------------------------------------------ heatmap (seed means)
# Methods: fig_rmse_heatmap
# 1. RMSE pooled over all 1 Hz samples of each protocol's test recordings, mean of three seeds (CP-MHE: seed 0 only).
# 2. Columns: protocol x sensor scenario; rows: estimators.
EO = [e for e in EST_ORDER if e != 'CP-MHE']
Mx = np.array([[R(g, sc, e).RMSE for g in GRP for sc in SCN] for e in EO])
fig, ax = plt.subplots(figsize=(6.5, 3.5))
im = ax.imshow(np.log10(Mx), cmap='magma_r', aspect='auto', vmin=np.log10(0.5), vmax=np.log10(25))
for i in range(Mx.shape[0]):
    for j in range(Mx.shape[1]):
        v = Mx[i, j]
        ax.text(j, i, f'{v:.2f}' if v < 1 else f'{v:.1f}', ha='center', va='center', fontsize=7.2,
                color='w' if np.log10(v) > 0.8 else 'k')
ax.set_yticks(range(len(EO)))
ax.set_yticklabels([EST_LABEL[e] for e in EO])
ax.set_xticks(range(12))
ax.set_xticklabels(['S0', 'S1', 'S2', 'S3'] * 3)
for k, g in enumerate(GRP):
    ax.text(4 * k + 1.5, -1.0, GLAB[g], ha='center', va='bottom', fontsize=8)
    if k:
        ax.axvline(4 * k - 0.5, color='w', lw=2)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_ticks(np.log10([1, 2, 5, 10, 20]))
cb.set_ticklabels(['1', '2', '5', '10', '20'])
cb.set_label('Pooled RMSE (SoC pp)')
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
finish(fig, 'fig_rmse_heatmap')

# ------------------------------------------------------------------ S3 by temperature
# Methods: fig_temp_s3
# 1. Scenario S3. RMSE pooled over the test recordings at each ambient temperature, per-recording squared errors averaged over three seeds.
# 2. Protocol B: the plotted temperature was absent from training; Protocol C: starting chamber temperature of the Trise recordings.
sel_est = ['ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'Hybrid EKF, conformal weight', 'Hybrid EKF, adaptive conformal']
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.3, width_ratios=[5, 5, 2.4]))
for ax, g in zip(axs, GRP):
    d = s3t[s3t.group == g].sort_values('temp')
    xs = np.arange(len(d))
    for e in sel_est:
        ax.plot(xs, d[e].values, 'o-', color=COL[e], ms=3.5, lw=1.0, label=EST_LABEL[e])
    ax.set_xticks(xs)
    ax.set_xticklabels([str(v) for v in d.temp])
    ax.set_yscale('log')
    ax.set_yticks([0.5, 1, 2, 5, 10])
    ax.set_yticklabels(['0.5', '1', '2', '5', '10'])
    ax.set_ylim(0.3, 25)
    ax.set_title(GLAB[g])
    ax.set_xlabel('Ambient (°C)')
    ax.margins(x=0.12)
axs[0].set_ylabel('RMSE under S3 (SoC pp)')
for ax in axs[1:]:
    ax.set_yticklabels([])
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=7, loc='upper center', ncol=3, bbox_to_anchor=(0.5, -0.02))
for ax, l in zip(axs, 'abc'):
    panel_letter(ax, l)
finish(fig, 'fig_temp_s3')

# ------------------------------------------------------------------ fault-size sweep
f4 = f"{D}/side_sweep.pkl"
if os.path.exists(f4):
    # Methods: fig_sweep
    # 1. Protocol A, seed 0; each fault applied alone to all 20 test recordings: constant current offset, initial SoC error, or constant voltage offset.
    # 2. RMSE pooled over the 20 recordings; every estimator tuned on training data as in the main protocol.
    sw = pickle.load(open(f4, 'rb'))
    rows = sw['rows']
    meta = pd.DataFrame([dict(scenario=k, kind=v['kind'], val=v['val']) for k, v in sw['sweep'].items()])
    d = rows.merge(meta, on='scenario').groupby(['kind', 'val', 'estimator']).apply(pooled, include_groups=False).rename('RMSE').reset_index()
    base = rows[rows.scenario == 'S0 nominal'] if 'S0 nominal' in rows.scenario.values else None
    sel_e = ['Coulomb counting', 'ECM-EKF', 'ECM-EKF + bias state', 'ML only', 'CC+ML KF (conformal)',
             'Hybrid EKF, constant weight', 'Hybrid EKF, conformal weight', 'Hybrid EKF, adaptive conformal']
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.32))
    spec = [('I', 'Current offset (A)', 1, 'a'), ('s0', 'Initial SoC error (pp)', 100, 'b'), ('V', 'Voltage offset (mV)', 1000, 'c')]
    for ax, (kind, xl, sc, l) in zip(axs, spec):
        dd = d[d.kind == kind]
        for e in sel_e:
            q = dd[dd.estimator == e].sort_values('val')
            ax.plot(sc * q.val, q.RMSE, 'o-', color=COL[e], ms=3, lw=1.0, label=EST_LABEL[e])
        ax.set_yscale('log')
        ax.set_yticks([0.03, 0.1, 0.3, 1, 3, 10, 30])
        ax.set_yticklabels(['0.03', '0.1', '0.3', '1', '3', '10', '30'])
        ax.set_ylim(0.02, 60)
        ax.set_xlabel(xl)
        panel_letter(ax, l)
    axs[0].set_ylabel('RMSE, unseen cycles (SoC pp)')
    for ax in axs[1:]:
        ax.set_yticklabels([])
    axs[0].set_title('Current-sensor offset')
    axs[1].set_title('Initial SoC error')
    axs[2].set_title('Voltage-sensor offset')
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=7, loc='upper center', ncol=4, bbox_to_anchor=(0.5, -0.02))
    finish(fig, 'fig_sweep')
