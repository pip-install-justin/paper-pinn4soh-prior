# Does the PINN4SOH degradation prior help? Code and results

- Code repository: https://github.com/pip-install-justin/paper-pinn4soh-prior
- Archived copy: https://doi.org/10.5281/zenodo.24610360 (all versions; resolves to the latest)
- Contact: Justin Jenish, jjenish.research@gmail.com

This study trains the PINN4SOH network (Wang et al., *Nature Communications*, 2024, https://doi.org/10.1038/s41467-024-48779-z) with and without its learned degradation prior under identical settings, and compares both with trivial baselines, within and across six public battery datasets: XJTU, MIT and HUST as sources, and TJU, SDU and MICH as unseen targets.

## Layout

Everything is in `study/`. Each stage has its scripts and one run folder holding the run settings (`results.jsonl`, one line per training run), the analysis outputs (`outputs/`) and, from the main test on, the processor and package versions (`environment.json`).

| Stage | Runs | Status | Scripts | Results |
|---|---|---|---|---|
| Data checks: dataset facts, noise floor, TJU raw-label check | none | | `foundations/` | `foundations/outputs/` |
| Pilot and prior controls | 90 + 210 | Exploratory | `pilot/` | `pilot/pilot_v1/`, `pilot/controls_v1/` |
| Main test on TJU | 1,860 | Planned (H1–H5) | `confirmatory/` | `confirmatory/confirmatory_v1/` |
| Closer look at the main test | none | Post hoc | `confirmatory/posthoc.py` | `confirmatory/confirmatory_v1/outputs/posthoc/` |
| Follow-ups on TJU: fine-tuning, normalised inputs, relative SOH, tuned regularisers | 1,020 | Exploratory (F1–F5) | `exploratory/` | `exploratory/explore_v1/` |
| Test on SDU, with MICH secondary | 300 | Planned (T1–T4) | `second_target/` | `second_target/second_v1/` |
| Within-dataset check, the supplement's weights, dropout off in fine-tuning | 220 | Exploratory (PC, Z, FT) | `followup/` | `followup/followup_v1/` |
| Wang et al.'s form of the pairwise term (their Eq. 8), generic penalty | 183 | Exploratory (S, E) | `eq8/` | `eq8/eq8_v1/` |
| Dropout off or shared, strong penalties | 803 | Exploratory | `dropout/` | `dropout/dropout_v1/` |
| The public PINN4SOH scripts' per-batch and small-sample protocols, within datasets | 3,760 | Exploratory | `protocols_seeds/` | `protocols_seeds/protocols_v1/` |
| More seeds for prior minus no prior, no target labels, the code's weights | 1,203 | Exploratory | `protocols_seeds/` | `protocols_seeds/seeds_v1/` |

"The supplement's weights" are the loss weights in Wang et al.'s Supplementary Information, as opposed to the public code's weights.

The last two stages share one runner, `run_protocols_seeds.py`. In their `results.jsonl`, `kind` is `m3` for the protocol runs and `m4` for the more-seeds runs. The protocol runs train through PINN4SOH's own `main_XJTU.py`, `main_MIT.py`, `main_HUST.py` and `main_TJU.py` settings: one model per batch (XJTU, TJU) or on the full training set (MIT, HUST), and the scripts' small-sample settings with one to four training cells (`n`). Their arms are `prior` (the script's own loss weights), `none` (α = β = 0), `pde` (β = 0), `pair` (α = 0) and, for the XJTU small-sample settings, `prior_shared` (the prior with one dropout mask shared by the two rows of each pair). Each record also holds the test RMSE of every test cell (`cells`).

**Contrasts.** Each stage's contrast table (`tests.csv` and `secondary.csv` for the main test, `planned.csv` and `secondary.csv` for SDU, `contrasts.csv` elsewhere) lists every contrast by label (H1, T2, F3, FT1, E5, …) with a description, the estimate, its 95% interval and, where planned, the verdict. Negative differences favour the first term. The protocol runs' `contrasts.csv` lists each protocol (for example "XJTU small sample n=1"), contrast and resampling unit (`run`: seeds; `cell`: seeds and test cells); their `means.csv` and `per_setting.csv` give each arm's mean error and each setting's paired differences. `confirmatory/confirmatory_v1/outputs/tables.md` sets out all results of the main test as tables, from Table 1 (primary contrasts on TJU) to Table 25.

**Figures.** `overview/figures/`: `fig1_trajectories` (SOH against row for every cell of every dataset) and `fig5_prior_effect_summary` (prior minus no prior across targets, with no target labels and after fine-tuning). `confirmatory/confirmatory_v1/figures/`: `fig1_primary_contrasts` (planned contrasts on TJU), `fig2_models` (models on TJU by source), `fig3_example_cells` (the median cell of each TJU batch) and `fig4_error_parts_and_rungs` (early error, missed fall and error after an offset, by input scaling).

**Main terms.**
- Variants (defined in `pilot/controls.py`, `VARIANTS`): `both` is PINN4SOH with its prior, a PDE term (weight α = 0.7) and a pairwise monotonicity term (β = 0.2), the public code's weights; `none` is the same network with both terms off; `pde_only` and `mono_only` keep one term; `weight_decay` and `smooth_generic` are generic regularisers; `ridge` and `rf` are feature models. The later stages add suffixes for the supplement's weights (`_si`) and batch size (`_b512`).
- Input scalings ("rungs"): `source_range` scales features with bounds from source training cells only; `source_clip` also clips them to [−1, 1] and is the main deployable setting; `first_k_K` scales each cell by its own first K rows; `full_life` uses each cell's whole life, as the upstream code does (look-ahead).
- Baselines: constant, linear, square-root and exponential fits of SOH against cycle count on source cells; "chosen" is the one with the lowest source validation error.

The per-cell files (`cells.csv.gz`) hold one row per run, target and cell, with every metric the analyses use.

## Rerunning the analyses without data or training

This needs Python 3.12 with numpy, pandas, scipy and statsmodels (`requirements.txt` pins the versions used), and no data or PINN4SOH. The three largest per-cell files must be unpacked in place first:

```
cd study
python -c "import gzip,shutil;[shutil.copyfileobj(gzip.open(f+'.gz'),open(f,'wb')) for f in ['confirmatory/confirmatory_v1/outputs/cells.csv','confirmatory/confirmatory_v1/outputs/posthoc/cells.csv','exploratory/explore_v1/outputs/cells.csv']]"
cd confirmatory
python reanalyze_from_cells.py      # main test: recomputes tests.csv and secondary.csv and prints the largest gap
python posthoc.py --from-cells      # post hoc contrasts from outputs/posthoc/cells.csv (overwrites those CSVs)
python make_tables.py               # rewrites confirmatory_v1/outputs/tables.md from the outputs (its last printed
                                    # checks need the data and are skipped without it)
cd ..
python reanalyze_later_stages.py    # the later stages: recomputes every contrast from the per-cell files and
                                    # compares it with the saved results; writes nothing in the repository
cd protocols_seeds
python batch_resampled.py           # post hoc: XJTU one-cell prior - none with batches resampled as well as seeds
```

`reanalyze_later_stages.py` recomputes 502 contrasts (exploratory 28, SDU planned 4, SDU secondary 32, follow-up 46, Eq. 8 and generic penalty 40, dropout 156, protocols 148, more seeds 48). It reproduced every saved estimate, interval and p-value to within 1.5 × 10⁻¹⁶.

## Rerunning everything

### Setup

1. Python 3.12 and `pip install -r requirements.txt`. The runs used torch 2.11.0 (CPU build).
2. Clone PINN4SOH into the repository root, at the commit used here:
   ```
   git clone https://github.com/wang-fujin/PINN4SOH
   git -C PINN4SOH checkout bf7a931
   ```
   The scripts expect `PINN4SOH/` beside `study/`, and import `PINN4SOH/Model/Model.py` unchanged. The upstream repository later changed some default settings; use the commit above.
3. The preprocessed XJTU, MIT, HUST and TJU files come with the PINN4SOH repository, in `PINN4SOH/data/`. `study/foundations/outputs/data_manifest.csv` lists the SHA-256 of every file used; `python dataset_facts.py` (in `study/foundations/`) rewrites it for comparison.
4. Move the deposited run folders (`confirmatory_v1`, `explore_v1`, `second_v1`, `followup_v1`, `eq8_v1`, `dropout_v1`, `protocols_v1`, `seeds_v1`, `pilot_v1`, `controls_v1`) elsewhere, or the run scripts treat their jobs as already done.

Numbers change with the processor and thread count. The runs used one thread each on AMD EPYC 7K62 processors (`environment.json` in each run folder), so an exact match needs that setup.

### Commands

```
cd study/foundations
python -m unittest test_pipeline          # pipeline tests
python dataset_facts.py && python noise_floor.py
python tju_raw_check.py TJU_ZIPS          # folder holding Dataset_1_NCA_battery.zip, Dataset_2_NCM_battery.zip, Dataset_3_NCM_NCA_battery.zip

cd ../pilot
python pilot.py --tag pilot_v1 && python analyze.py && python apply_rules.py
python controls_parallel.py --pairs XJTU_2C_to_XJTU_3C,XJTU_2C_to_XJTU_R2.5,XJTU_to_MIT,MIT_to_XJTU,MIT_to_HUST --workers 36 --tag controls_v1
python analyze_controls.py

cd ../confirmatory
python -m unittest test_confirmatory
python sweep.py --workers 94 --tag confirmatory_v1
python analyze.py --tag confirmatory_v1 && python posthoc.py && python make_tables.py && python make_figures.py

cd ../exploratory
python explore.py --workers 90 --tag explore_v1 && python analyze_explore.py && python placebo.py

cd ../second_target
python sdu_structure.py SDU_ZIP                                     # label-free check of the SDU files
python tju_feature_check.py TJU_ZIPS                                # needs tju_raw_check.py's output
python build_targets.py features SDU_ZIP MICH_ZIP && python build_targets.py labels SDU_ZIP MICH_ZIP
python run_second.py --workers 94 --tag second_v1 && python analyze_second.py

cd ../followup
python run_followup.py --workers 94 --tag followup_v1 && python analyze_followup.py
cd ../eq8
python run_eq8.py --workers 46 --tag eq8_v1 && python analyze_eq8.py            # needs followup_v1
cd ../dropout
python run_dropout.py --workers 46 --tag dropout_v1 && python analyze_dropout.py    # needs followup_v1 and eq8_v1
cd ../protocols_seeds
python run_protocols_seeds.py --workers 190 && python analyze_protocols.py && python analyze_seeds.py   # needs followup_v1
cd ../overview
python make_overview_figures.py
```

`SDU_ZIP` is the SDU primary-use archive (`Primary_use_phase.zip`) and `MICH_ZIP` the MICH archive of `.pkl` files from the BatteryLife corpus (links below). The SDU and MICH feature and label files that `build_targets.py` writes are already in `study/second_target/data/`, so `run_second.py` and the later stages can run without the raw archives. `build_targets.py features` also writes TJU files with recomputed slope features (`data/TJU_eq7/`), which need `tju_feature_check.py` first.

Each run script accepts `--dry --limit 1 --epochs 2 --tag dry` for a short test (`sweep.py` also needs `--tju-root` pointing to a stand-in folder). `pilot.py` pauses briefly after each batch; set `PILOT_SLEEP_SHARE=0` to turn this off. It does not change the numbers. Setting `SECOND_STAND_IN=1` gives `run_second.py --dry` synthetic labels, for testing without the label files.

The pipeline test `test_scaling_matches_upstream_loader` imports PINN4SOH's own data loader. With recent pandas versions that loader may need its feature columns cast to float before scaling; in `PINN4SOH/dataloader/dataloader.py`, before `df.iloc[:,:-1] = f_df`, add:
```
            for col in df.columns[:-1]:
                df[col] = df[col].astype(float)
```
The protocol runs (`run_protocols_seeds.py`, kind `m3`) also use that loader, through PINN4SOH's own scripts, and were run with this change; nothing else uses it. They also sort PINN4SOH's directory listings by name, since the scripts pick training and test files by position and `os.listdir` order is arbitrary on Linux.

## Data

Raw and preprocessed data are not included, apart from the derived SDU and MICH files described below. Sources:

| Dataset | Source | Licence |
|---|---|---|
| XJTU | https://zenodo.org/records/10963339 | CC BY 4.0 |
| TJU | https://zenodo.org/records/6405084 | CC BY 4.0 |
| HUST | https://doi.org/10.17632/nsc7hnsg4s.2 | CC BY 4.0 |
| MIT | Severson et al. 2019, https://data.matr.io/1/ | see the source |
| SDU | https://doi.org/10.5281/zenodo.14859405 | CC BY 4.0 |
| MICH | BatteryLife processed corpus, https://doi.org/10.5281/zenodo.18646655 | CC BY 4.0 |

The preprocessed per-cycle files for XJTU, MIT, HUST and TJU used here are those distributed with the PINN4SOH repository.

**Derived files included.** `study/second_target/data/` holds the per-cycle features and capacity labels built by `build_targets.py` from the SDU and MICH records. They are adaptations of CC BY 4.0 datasets and carry the same terms. If you use them, cite the original datasets: Wang, Gao and Tian (2025) for SDU; Weng et al. (2021) and Tan et al. (2025) for MICH.

## Not included

- **Row-level predictions** (`runs/` in each stage). They hold target labels, including MIT's. Every per-cell metric is in the `cells.csv.gz` files. `fig3_example_cells`, `posthoc.py` without `--from-cells`, `analyze_seeds.py`, and the analysis scripts' own reproduction checks need the predictions, so they need a rerun (`reanalyze_later_stages.py` recomputes `analyze_seeds.py`'s contrasts from its per-cell file). The `--check-reference` options of `explore.py`, `run_second.py` and `run_followup.py` compare retrained runs with an `exploratory/reference.npz` built from the original main-test predictions, which is not included.
- **PINN4SOH code and data.** The repository states no licence, so nothing from it is copied here; clone it as above.
- **TJU files with recomputed slopes** (`data/TJU_eq7/`) and the row-level output of `tju_feature_check.py`. Both contain values from the PINN4SOH TJU files; the commands above rebuild them.

## Licence

Code: MIT. Results, tables, figures and text: CC BY 4.0. See `LICENSE`. Neither covers the datasets or PINN4SOH.

## Citation

`CITATION.cff` has the details for citing this code and these results.
