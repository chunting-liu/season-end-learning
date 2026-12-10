# season-end-learning

Code and results for learning when demand for a seasonal item ends, across a network of stores that
see only censored sales. The season ends at one unobserved time shared by all stores; a store sees
demand only up to its stock, and a store without stock sees nothing. The code implements

* the exact filter for the pooled belief that the season is still live, in the base model (two-state
  absorbing season, Poisson demand, perishable stock) and in a general model with uncertain store
  rates and demand that may persist after the end;
* the exact finite-horizon dynamic program over stocked sets of stores, the myopic policies with
  pooled (PM) and isolated (IM) beliefs, optimal stopping for an isolated store, and a probing policy;
* a finite-horizon certificate, computed from store rates, cost ratio, hazard and horizon, under which
  pooled myopic stocking is optimal;
* replays of these policies and of forecast-based and calendar benchmarks on the Walmart M5 sales and
  on the FreshRetailNet-LT panel, with a temperature-marked forward holdout.

## Layout

| Folder | Contents |
|---|---|
| `code/` | all scripts; `m0.py` (base model), `netlearn.py` (filters and policies), `r1_exact_m0.py` (exact evaluation and certificate) are the core modules |
| `results/` | outputs of the recorded runs (CSV and JSON); intermediate arrays (`*.npz`) are not stored and are rebuilt by the preparation scripts |
| `tables/`, `figures/` | LaTeX tables and PDF figures written by the scripts |
| `datasets/` | not tracked; place the raw data here (see below) |

## Environment

Python 3.13 with NumPy 2.5, SciPy 1.18, pandas 3.0, matplotlib 3.11 and pyarrow 26
(`pip install -r requirements.txt`). Two CPU cores suffice; the daily M5 replays take one to two hours
each, the exact test bed and the FreshRetailNet-LT replays a few minutes. Wilcoxon signed-rank tests use
SciPy's default handling of zero differences.

## Data (place under `datasets/`)

| Dataset | Source and revision | Files and SHA-256 |
|---|---|---|
| M5 Forecasting Accuracy (Walmart) | Hugging Face mirror kashif/M5 (also Kaggle `m5-forecasting-accuracy`) | `datasets/m5/sales_train_evaluation.csv` 4b4a47c4…8aa0; `calendar.csv`, `sell_prices.csv` |
| FreshRetailNet-LT (Dingdong Inc., CC BY 4.0) | Hugging Face Dingdong-Inc/FreshRetailNet-LT, README commit 01c3bb3 | `datasets/frnlt/train.parquet` e744c537…f1e3 |

The raw data are not redistributed here; download them from the sources above.

## Commands (run from the repository root, in this order)

```
# M5 data
python3 code/m5_prepare.py datasets/m5 results/m5_episodes.npz results/m5_episodes_meta.json
python3 code/m5_prepare_daily.py datasets/m5 results/m5_episodes_meta.json results/m5_daily.npz results/m5_daily_meta.json

# Exact test bed
python3 code/e1_testbed.py results/e1_m0_testbed.csv results/e1_summary.json
python3 code/e1_addon.py results/e1_m0_testbed.csv results/e1_addon_cells.csv results/e1_addon_horizon.csv results/e1_addon_summary.json
python3 code/r1_exact_m0.py results/e1_addon_cells.csv results/r1/e1_exact_cells.csv results/r1/e1_exact_meta.json
python3 code/r1_exact_extra.py results/r1/e1_exact_cells.csv results/r1/e1_exact_extra.json
python3 code/r1_exact_factors.py results/r1/e1_exact_cells.csv results/e1_addon_horizon.csv results/r1/e1_exact_factors.json
python3 code/r1_worked_example.py results/r1/worked_example.json
python3 code/e1_isoopt.py results/e1_addon_cells.csv results/e1_isoopt_cells.csv results/e1_isoopt_summary.json
python3 code/r1_figure_e1.py results/r1/e1_exact_cells.csv figures/e1_gaps.pdf

# M5 chronology (date rule) and replays
python3 code/purge_audit.py results/m5_episodes_meta.json results/r1/purge_audit.json results/r1/affected_tests.txt
for s in base lowmargin highmargin nosalvage lead1 lead1aware; do
  PURGE=1 ONLY=results/r1/affected_tests.txt python3 code/m5_replay.py replay results/m5_episodes.npz results/m5_episodes_meta.json results/r1/e3v3_replay_${s}_aff.csv $s
  python3 code/r1_splice.py results/e3v3_replay_$s.csv results/r1/e3v3_replay_${s}_aff.csv results/r1/affected_tests.txt results/r1/e3v3_replay_${s}_purged.csv
  # censoring-aware TSB rows: same with POLICIES=TSB,TSBT TSB_CENSOR=1 into e9_replay_tsbc_${s}_aff.csv, spliced likewise
done
# daily, on the two halves results/r1/affected_half_00.txt and _01.txt (split of affected_tests.txt)
PURGE=1 ONLY=results/r1/affected_half_00.txt TSB_CENSOR=0 POLICIES=PM,IM,EI,TSB,TSBT,CAL,CALT python3 code/m5_daily.py replay results/m5_daily.npz results/m5_daily_meta.json results/r1/e5_daily_replay_aff_h00.csv
#   (and _h01; replay_perish likewise into e5_daily_replay_perish_aff_h00/_h01.csv)
PURGE=1 ONLY=results/r1/affected_tests.txt TSB_CENSOR=1 POLICIES=TSB,TSBT python3 code/m5_daily.py replay results/m5_daily.npz results/m5_daily_meta.json results/r1/e9_daily_replay_tsbc_aff.csv
python3 code/r1_splice.py results/e5_daily_replay.csv results/r1/e5_daily_replay_aff_h00.csv,results/r1/e5_daily_replay_aff_h01.csv results/r1/affected_tests.txt results/r1/e5_daily_replay_purged.csv
python3 code/certificate_m5.py results/m5_episodes.npz results/m5_episodes_meta.json results/r1/certificate_m5.json
python3 code/regime_diagnostic.py results/m5_episodes.npz results/m5_episodes_meta.json results/r1/regime_diagnostic.csv results/r1/regime_diagnostic.json
python3 code/r2_chronology_sensitivity.py results/m5_episodes_meta.json results/r1 results/r2/chronology_sensitivity.json
python3 code/r2_chronology_table.py results/r2/chronology_sensitivity.json tables/r2_chronology.tex

# Calibrated networks
python3 code/m5_daily.py perish results/m5_daily.npz results/m5_daily_meta.json results/e8_daily_perish.csv   # also perish_end, perish_disp
POLICIES=TSBM python3 code/m5_daily.py perish results/m5_daily.npz results/m5_daily_meta.json results/e10d_daily_perish_tsbm.csv   # also _end, _disp

# FreshRetailNet-LT
python3 code/frn_weather_prepare.py datasets/frnlt/train.parquet results/frn_weather.npz results/frn_weather_meta.json
python3 code/frn_weather_replay.py results/frn_weather.npz results/frn_weather_meta.json results/e11_frn_weather_replay.csv 1,2,4
python3 code/frn_weather_prepare_r1.py datasets/frnlt/train.parquet results/r1/frn_weather_r1.npz results/r1/frn_weather_r1_meta.json
FORWARD=1 MARKER=city POLICIES=PM,IM,EI,TSBT,TSBM,CALT,WX python3 code/frn_weather_replay_r1.py results/r1/frn_weather_r1.npz results/r1/frn_weather_r1_meta.json results/r1/e12_frn_forward.csv 1,2,4
python3 code/r2_frn_diagnostics.py datasets/frnlt/train.parquet results/r1/frn_weather_r1_meta.json results/r2/frn_diagnostics.json
python3 code/frn_exit_profile.py datasets/frnlt/train.parquet results/frn_exit_profile.json

# Summary and LaTeX tables: summarize.py writes the replay and network tables; r1_exact_summary.py writes the exact test-bed table
python3 code/summarize.py results/summary.json
python3 code/r1_exact_summary.py results/r1/e1_exact_cells.csv results/r1/e1_exact_summary.json tables/e1_by_N.tex
python3 code/make_figure3.py results/r1/regime_diagnostic.csv results/e5p_lambda_vs_diff.csv results/e5_lambda_vs_diff.csv results/e8_daily_perish.csv results/e8_daily_perish_disp.csv figures/regime_perishable.pdf

# Certificate in large networks, minimum detectable pooling effects and their figures
python3 code/r3_certificate_scale.py results/r3
python3 code/r3_pooling_mde.py results/r3/pooling_mde.json
python3 code/r3_figures.py results/r3/pooling_mde.json figures
```

## Frozen outputs

Some outputs were generated with earlier development versions of `m5_daily.py`, `netlearn.py` and
`m5_replay.py` than the ones released here. Later versions added policies, the switches `PURGE`,
`ONLY`, `POLICIES`, `TSB_CENSOR` and the date rule. These outputs have not been regenerated with the
released scripts; the generating versions are identified by the first 12 hex digits of their SHA-256:

| Outputs | Generating code |
|---|---|
| `e8_daily_perish*.csv` (calibrated study) | m5_daily 8d2cd1dd6159, netlearn 9975d75eae13, m5_replay 60c216460960 / b4fe6d992d0d |
| `e10d_daily_perish*_tsbm.csv` (TSB-M*) | m5_daily 757929ac17e0, netlearn 8d9363185b3d, m5_replay b4fe6d992d0d |
| rows of the spliced M5 replay files (`e3v3_*`, `e9_*`, `e5_*`) for seasons not in `results/r1/affected_tests.txt` | earlier versions of the same three scripts |
| `e11_frn_weather_replay.csv` (first weather replay) | an earlier version of `frn_weather_replay.py` |

The calibrated study draws all item-seasons from one random stream, so a subset cannot be checked
alone: reproducing it means a fresh full run (about two hours per block). All other outputs, including
the reruns of the affected M5 seasons, the forward FreshRetailNet-LT holdout, the exact test bed, the
certificate in large networks and the minimum detectable effects, were produced with the released scripts.

## Licence

Code: MIT (see `LICENSE`). Derived results from FreshRetailNet-LT follow its CC BY 4.0 licence.
