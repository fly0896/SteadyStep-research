# Reproduction guide

## Review without participant records

Run `python scripts/verify_results.py --release` and `python scripts/check_app.py` from the repository root. This route checks the 63 aggregate CSVs and recalculates selected headline results, including the R5 confusion counts and R6 coverage at 20% capacity. Use `python figures/render.py` with the plotting requirements to recreate the figures. The released PNG files preserve the final paper's visual edits.

## Re-run from study inputs

The analysis environment used CPython 3.13.5 with CUDA 12.6 wheels and an NVIDIA GPU. Create a clean venv, activate it, and run `python -m pip install -r requirements-analysis.txt`. Keep the working path short on Windows. TabM, TabICLv2, survey linearization, climate contrast fitting, decoder constraints, seeds and model parameters are in the archived source tree. Training and generation timing depend on GPU and driver. A fresh run can differ numerically because of software, hardware, or source-file revisions.

All commands start in the repository root. `experiment_pipeline/outputs/` contains the processing logs, model outputs and stage-level files. Inspect `progress.json` or the applicable module's `run_state.json`. Raw-data GPU experiments are substantive runs. The release verification tests aggregate reconstruction and executable entry points.

### R1 · BRFSS 2023

```sh
python -c "import sys; sys.path.insert(0,'experiment_pipeline'); from prepare import brfss; brfss()"
python experiment_pipeline/r1.py
```

The preparation and survey code retain sampling units outside age domains for survey variance. Main results are written to `experiment_pipeline/outputs/tables/`, including weighted group summaries and modified Poisson prevalence ratios.

### R2 · NEISS

```sh
python experiment_pipeline/acquire.py
python experiment_pipeline/neiss_raw.py
python -c "import sys; sys.path.insert(0,'experiment_pipeline'); from prepare import population; population()"
python experiment_pipeline/r2.py
python experiment_pipeline/upgrade_v3/r2_standardize.py
python experiment_pipeline/download_model.py
python experiment_pipeline/upgrade_v3/r2_extract.py
```

The incidence pipeline needs the original NEISS and Census files in [data-access.md](data-access.md). The matched LLM comparison also needs the archived `experiment_pipeline/outputs/tables/NEISS_LLM_extraction.csv` with the original eligible case IDs and historic validity flags. The original stage for producing this archive is `neiss_llm.py`, which needs the historical reserve membership supplied locally as `experiment_pipeline/outputs/review/NEISS_400_rater_A.csv` with `case_id` only required from that file. The historic generation config must be matched to repeat the earlier free-output comparison. Use the archived comparison when reproducing its exact values. This release exposes its aggregate counts, schema, prompt and matched-sampling logic. Structural validity and literal traceability are separate from semantic accuracy.

### R3 · Weather and R4 · US predictors

After R1 preparation, build or place the monthly weather input as described in [data-access.md](data-access.md).

```sh
python experiment_pipeline/upgrade_v3/acquire_weather.py
python -c "import sys; sys.path.insert(0,'experiment_pipeline'); from prepare import state_month_weather; state_month_weather()"
python -c "import sys; sys.path.insert(0,'experiment_pipeline/upgrade_v3'); from r3_weather import prepare_daily; prepare_daily()"
python experiment_pipeline/data_expansion_v4/run.py
python experiment_pipeline/r3_context_v5/run.py
```

The expansion driver downloads additional survey and weather inputs, generates the NYC holdout comparison and runs the R4 state-grouped models. It expects a CUDA GPU and waits for at least 8 GiB free. Use `python experiment_pipeline/data_expansion_v4/r4_train.py --help` for one fold. Frozen state assignments are read from a released state-level table, preserving the original split without loading historical fitted models. For an R4-only data build, use `python -c "import sys; sys.path.insert(0,'experiment_pipeline/data_expansion_v4'); from prepare import r4; r4()"` following R1. For R3 without training R4, run the expansion directory's `acquire.py`, `prepare.py` and `r3_models.py` sequentially, then run `r3_context_v5/run.py`. The main R3 outcomes treat weather links as contextual associations. R3's NYC performance is for all-age heat-related ED visits.

For the historical national climate sensitivities, create `weather_daily.parquet` with the `national_weather()` entry point in `prepare.py` and run the R2 incidence branch to create `neiss_daily.parquet` before `upgrade_v3/r3_weather.py`. R4 earlier 19-input comparator and state-fold performance scripts are in `deep_tabular/` and `upgrade_v3/`; the primary expanded input contrasts use the same test records and state folds in `data_expansion_v4/`.

### R5 · Offline benchmark

Run the R1–R4 preparation and fit the extended 28-input R4 models before building the benchmark profiles. Download the language model with `experiment_pipeline/download_model.py`.

```sh
python experiment_pipeline/integrated_r5_v6/bridge.py
python experiment_pipeline/integrated_r5_v6/cases.py
python experiment_pipeline/integrated_r5_v6/evidence.py
python experiment_pipeline/integrated_r5_v6/verify.py
python experiment_pipeline/integrated_r5_v6/benchmark.py
python experiment_pipeline/integrated_r5_v6/evaluate.py
```

The evidence builder uses `experiment_pipeline/integrated_r5_v6/source_registry.json`, which identifies the 13 study sources, their byte hashes and selection keywords. Place permitted copies of the study source files under `experiment_pipeline/outputs/integrated_r5_v6/sources/` using the exact registry filenames. If a source is missing, the builder tries its registered URL. Some links point to publication pages or to resources that have changed, so an exact rerun can require a permitted archived copy. The script checks source hashes before extracting cards and downloads the pinned encoder. For a run with changed source snapshots, record the new version and report it as a separate benchmark. The benchmark uses restricted local profile inputs derived from survey strata. Expert records and the input profiles stay local. The release includes aggregate automatic evaluation only.

### R6 · CHARLS transport and local updating

Obtain the CHARLS files using the procedure in [data-access.md](data-access.md). Complete R4 source preparation first, including `brfss45_extended.parquet`.

```sh
python experiment_pipeline/charls_external_v1/audit_inputs.py
python experiment_pipeline/charls_external_v1/prepare.py
python experiment_pipeline/charls_external_v1/train.py
python experiment_pipeline/charls_external_v1/evaluate.py
python experiment_pipeline/deep_tabular/download_foundation.py
python experiment_pipeline/charls_improve_v2/prepare.py
python experiment_pipeline/charls_improve_v2/train.py
python experiment_pipeline/charls_improve_v2/reproduce_foundation.py
python experiment_pipeline/charls_improve_v2/diagnose.py
python experiment_pipeline/charls_improve_v2/source_only.py
python experiment_pipeline/charls_improve_v2/evaluate.py
python experiment_pipeline/r6_external_v3/run.py
```

The first neural model is frozen on US data before application to CHARLS. Local updating uses nested community folds in CHARLS and excludes 2020 predictor information. The final script compares assessment capacity using the corresponding local held-out score files and cluster bootstrap. These are hypothetical case-coverage results. The local update has internal validation on CHARLS.

## Run in a separate working copy

Original input names, seeds and model versions are sensitive to revisions. For reproducibility, keep a fresh output directory when changing any major input or config. Never upload generated private output files. For data-free GitHub checks, use `python scripts/verify_results.py --release` and `python scripts/check_app.py`. If you change a release file locally, the original release checksum remains a reference to v1.0.0.
