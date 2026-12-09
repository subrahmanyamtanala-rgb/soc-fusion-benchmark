"""Error-distribution figure for the second review round (seed-0 traces, scenario S3)."""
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
import pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
W = os.environ['CS_WORKDIR']
os.chdir(f"{W}/results")
apply_figure_style(sizes=(9, 8, 7))
o = pickle.load(open(f"{W}/.cache/rev/side_review2.pkl", 'rb'))
E = pd.DataFrame(o['errs'])
EST = [('ECM-EKF', 'ECM-EKF (tuned)', '#4c72b0'), ('ECM-EKF + bias state', 'ECM-EKF + offset state', '#8172b2'),
       ('ML only', 'MLP regressor only', '#55a868'), ('CC+ML KF (conformal)', 'CC + MLP KF', '#64b5cd'),
       ('Hybrid EKF, constant weight', 'Hybrid EKF, constant weight', '#c49c94'),
       ('Hybrid EKF, adaptive conformal', 'Hybrid EKF, adaptive', '#c44e52')]
GL = {'LOCO': 'Unseen cycles (A)', 'LOTO': 'Unseen temperature (B)', 'TRISE': 'Aged, drifting T (C)'}
# Methods: fig_errdist
# 1. Seed 0 of every fold, scenario S3; absolute SoC error at every 1 Hz test sample, pooled per protocol (A: 20, B: 45, C: 9 recordings).
# 2. Curves: share of samples whose absolute error exceeds the value on the x-axis (complementary empirical CDF), log y-axis.
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True, gridspec_kw=dict(wspace=0.12))
for ax, g, l in zip(axs, ['LOCO', 'LOTO', 'TRISE'], 'abc'):
    for key, lab, c in EST:
        err = 100 * np.concatenate(list(E[(E.group == g) & (E.scenario == 'S3 combined + noise') & (E.estimator == key)].err))
        x = np.sort(err)
        y = 1 - np.arange(1, len(x) + 1) / len(x)
        keep = y > 1e-5
        ax.plot(x[keep], y[keep], color=c, lw=1.2, label=lab)
    ax.set_yscale('log')
    ax.set_ylim(1e-4, 1.2)
    ax.set_xlim(0, 55 if g == 'LOTO' else 22)
    ax.set_xlabel('Absolute SoC error (pp)')
    ax.set_title(GL[g])
    panel_letter(ax, l, dx=-0.12 if l != 'a' else -0.25)
axs[0].set_ylabel('Share of samples above')
h, lb = axs[0].get_legend_handles_labels()
fig.legend(h, lb, frameon=False, fontsize=7, loc='upper center', ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.savefig('manuscript/figures/fig_errdist.pdf')
fig.savefig(f"{W}/.cache/fig_errdist.png")
print(render_check(fig, final_width_in=7.2, min_pt=7))
plt.close(fig)
