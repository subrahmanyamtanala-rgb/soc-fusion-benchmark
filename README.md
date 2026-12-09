# soc-fusion-benchmark

Code and derived tables for *Leakage-free benchmarking of physics–machine learning fusion for lithium-ion battery state-of-charge estimation under sensor faults, temperature shift and ageing: evidence from two cells* (S. Tanala, submitted to *Journal of Energy Storage*).

Repository: https://github.com/subrahmanyamtanala-rgb/soc-fusion-benchmark · Archive: Zenodo, doi:10.5281/zenodo.XXXXXXX (assigned at release v1.0.0) · License: MIT (code). Cite via `CITATION.cff`.

Revision state: round 5 (two cells, inflation-gated switch).

Target journal: *Journal of Energy Storage* (Elsevier, CAS single-column template). This is the **revised** package, after the internal review. Results from the first version, and runs made before the state-bound fix, are superseded and not used anywhere in the manuscript.

## Contents
- `manuscript/` — `main.tex`, `sections/*.tex`, `refs.bib` (journal entries checked against Crossref), Elsevier `cas-sc` class files, `figures/*.pdf`, compiled `main.pdf`; `response_to_reviewers.tex/.pdf` (first review) and `response_round2.tex/.pdf` (second review), `response_round3.tex/.pdf` (third review), `response_round4.tex/.pdf` (addendum: external validation on the LG HG2 cell), `response_round5.tex/.pdf` (fifth review); `supplementary.tex/.pdf` (Tables S1–S6).
- `code/`
  - `common.py` — data loading; resamples every recording to a true 1 Hz grid (rests logged at ~1/60 Hz are interpolated)
  - `features.py` — the 31 causal features and the leaky features used only in the leakage test
  - `ml.py` — consensus ranking, regressors, normalised split-conformal intervals (calibration split by recording)
  - `estimators.py` — Coulomb counting, ECM identification, EKFs (with offset state), CC+ML KF, hybrid EKF, adaptive hybrid EKF (innovation-based, label-free), CP-MHE; internal SoC bound 1.05 with decorrelation
  - `selection.py` — nested per-fold ranking and regressor/subset selection
  - `experiment.py` — one fold end to end (fit, out-of-fold residuals, conformal, ECM, tuning of every estimator on training data, four sensor scenarios)
  - `run_revision.py` — all folds (LOCO, LOTO ×5, Trise) × 3 seeds, resumable
  - `side_revision.py` — regressor comparison, domain ablation, leakage test (3 seeds), fault-size sweep
  - `side_hppc.py` — HPPC-parameterised ECM baselines; `side_gru.py` — GRU baseline (needs PyTorch)
  - `side_review2.py` — second review: error correlation and correlated-noise filter, adaptive-weighting sensitivity, error by operating region, cycle-overlap removal; `fig_review2.py` — error-distribution figure
  - third review: `run_rev3.py` (Protocol A* without shared segments; all folds x 3 seeds with region-resolved errors; temperature-offset and gain faults), `side_conformal.py` (group-held-out split-conformal), `side_review3.py` (fixed-rho sweep, ECM-parameter sensitivity, MHE convergence, offset identifiability), `side_rnn.py` (GRU/LSTM), `aggregate_rev3.py`
  - second cell (LG HG2): `lg_data.py` (CSV loader, 1 Hz binning, features, `Q_LG = 3.0`), `run_lg.py` (LG-A, LG-A* with full-data ECM, LG-B; 3 seeds; select jobs with `LG_JOBS=A,Astar,B`), `aggregate_lg.py` (writes `revision/lg_*.csv`)
  - fifth review: `run_rev5.py` (every fold of both cells with the inflation-gated switch, seed 0; Panasonic A* with full-data ECM, 3 seeds; `CELL=PAN|LG`, optional `JOBS=`, `SEEDS=`), `side_lg5.py` (LG group-held-out conformal, C/20-OCV ECM on LG-B), `aggregate_rev5.py` (writes `revision/rev5_*.csv`); `experiment.py` gained `tuning=`, `switch=` and `ecm_params=` (defaults reproduce earlier runs exactly)
  - `aggregate_rev.py`, `aggregate_side.py` — all tables; `make_figures_rev.py` — all figures
  - first-version scripts (`run_all.py`, `side_experiments.py`, `aggregate.py`, `make_figures.py`) are kept for the record only
- `revision/*.csv` — every table behind the revised paper: `summary_rmse.csv` (mean over seeds, seed s.d., bootstrap CI, MAE, P95, MaxAE), `per_recording.csv`, `all_records.csv`, `wilcoxon.csv`, `coverage*.csv`, `adaptive_inflation.csv`, `bias_estimates.csv`, `S3_by_temperature.csv`, `selection.csv`, `ranking_*.csv`, `tuning.csv`, `ecm_parameters.csv`, `timing.csv`, `worst_case.csv`, `side_sweep.csv`, `side_hppc*.csv`, `side_gru.csv`, `side_trise_labels.csv`; second round: `overlap_cycles.csv`, `side_overlap_removed.csv`, `side_corr_fusion.csv`, `side_error_correlation.csv`, `side_adaptive_sensitivity.csv`, `adaptive_inflation_by_run.csv`, `side_regions.csv`, `side_rmse_no_interpolated.csv`, `side_recordingwise.csv`, `side_error_quantiles.csv`.

## Data
Panasonic 18650PF Li-ion Battery Data, P. Kollmeyer, Mendeley Data V1, doi:10.17632/wykht8y7tg.1 (CC BY 4.0). Place the unzipped folder at `$CS_WORKDIR/.cache/pan18650pf` (or edit `D` in `common.py`).

LG 18650HG2 Li-ion Battery Data, P. Kollmeyer, M. Naguib, M. Skells, Mendeley Data V2, doi:10.17632/b5mj79w5w9.2. Place the folder `Dataset_Li-ion` (temperature subfolders of cycler CSV files) at `$CS_WORKDIR/.cache/lg/Dataset_Li-ion`. Seven files are excluded automatically by `run_lg.py` (see Sec. 2.1).

## Reproduce (Python ≥ 3.10; numpy, scipy, pandas, scikit-learn, numba, matplotlib; torch for the GRU)
```
cd results/code
python -c "exec(open('run_revision.py').read())"   # ~1.5 h on 2 cores
python -c "exec(open('side_revision.py').read())"
python -c "exec(open('side_hppc.py').read())"
python -c "exec(open('side_gru.py').read())"
python -c "import side_review2"
cd ..
python -c "exec(open('code/aggregate_rev.py').read())"
python -c "exec(open('code/aggregate_side.py').read())"
python code/make_figures_rev.py
python code/fig_review2.py
# third review (set threadpool to 1 thread per process when running jobs in parallel)
python -c "exec(open('code/run_rev3.py').read())"
python -c "import sys; sys.path.insert(0,'code'); import side_conformal, side_review3"
python -c "exec(open('code/aggregate_rev3.py').read())"
# second cell (sets SOC_QAH=3.0 and its own numba cache itself; ~1.5 h)
python -c "exec(open('code/run_lg.py').read())"
python -c "exec(open('code/aggregate_lg.py').read())"
# fifth review (~2 h on 2 cores)
CELL=PAN python code/run_rev5.py; CELL=LG SEEDS=0 python code/run_rev5.py
python code/side_lg5.py
python -c "exec(open('code/aggregate_rev5.py').read())"
cd manuscript && pdflatex main && bibtex main && pdflatex main && pdflatex main && pdflatex supplementary
```
`make_figures_rev.py` loads four styling helpers from the plotting environment it was written in; elsewhere they fall back to no-ops automatically.

## Integrity notes
- All results come from measured public data; every sensor fault was injected in software.
- Three seeds per regressor-dependent result; CP-MHE was run for seed 0 only.
- The aged-cell (Trise) ranking depends on the capacity used to define SoC (Table 6).
- LG HG2: the pipeline was frozen as chosen on the Panasonic cell; three seeds for every LG protocol. A first LG-A* variant with the ECM fitted on the masked data failed (~34 % RMSE for all ECM-based estimators, seed 0); its summary is in `revision/lg_excluded_maskedECM_Astar_s0.csv` and it is not reported as a result. The reported LG-A* fits the ECM on all training samples.
- Inflation-gated switch: seed 0 in every fold; its threshold was the smallest grid value in 25 of 26 runs (`rev5_switch_theta.csv`).
- LG input files are listed with SHA-256 in `revision/lg_files_used_sha256.csv`.
- Funding: none. The battery data are not redistributed here; download them from Mendeley Data.
