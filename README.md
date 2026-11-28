# SteadyStep research code

Code and aggregate results accompanying *From population data to personalized exercise support for older adults: fall risk stratification and a retrieval-augmented assistant*. This release corresponds to the English manuscript and supplement dated 2026-11-21. Document hashes are recorded in [the version manifest](docs/manuscript-version.json).

## Check the results and regenerate the figures

From the repository root, with Python 3.11 or later:

```sh
python scripts/verify_results.py --release
python scripts/check_app.py
```

The first command verifies release and CSV checksums and recalculates selected reported counts, rates and differences from the aggregate tables. The second checks the local prototype with provider credentials disabled. Both use the standard library.

To render manuscript figure panels with the original plotting code adapted to the public CSV tables, use Python 3.13 and run:

```sh
python -m pip install -r requirements-figures.txt
python figures/render.py
```

The renderer generates 18 figures in PNG at 600 dpi and in PDF under `build/figures/`. Use `python figures/render.py 2 3 S9` for selected figures. Figure parameters are in `figures/render.py` and `figures/legacy_figures.py`. Install Arial to match the study typography. The [submission PNGs](figures/submission) preserve the final article artwork, including author edits to the study diagram and interface labels. Rendered layouts can differ by font, OS and manual edits.

## Analysis code

| Study section | Analysis | Main code |
| --- | --- | --- |
| R1 | Survey-weighted exercise participation and falls | `experiment_pipeline/prepare.py`, `r1.py`, `survey.py` |
| R2 | Injury surveillance and narrative output-format comparison | `experiment_pipeline/neiss_raw.py`, `r2.py`, `upgrade_v3/r2_*.py` |
| R3 | Climate context, participation and activity composition, plus the separate NYC heat analysis | `experiment_pipeline/r3_context_v5/`, `data_expansion_v4/r3_models.py` |
| R4 | US past-year fall classification by state-held-out predictor sets | `experiment_pipeline/data_expansion_v4/`, `deep_tabular/`, `upgrade_v3/` |
| R5 | Offline scripted benchmark of the exercise assistant | `experiment_pipeline/integrated_r5_v6/` |
| R6 | Frozen-source CHARLS transport, local model updating and coverage under capacity limits | `experiment_pipeline/charls_external_v1/`, `charls_improve_v2/`, `r6_external_v3/` |

See [data sources and file layout](docs/data-access.md), [analysis commands and prerequisites](docs/reproduction.md), and [table and figure index](docs/artifacts.md). Participant-level files and analysis outputs stay on the authorized machine. Some historical comparisons rely on frozen local inputs listed in the runbook. The ready-to-run aggregate route covers the released table values and all figure panels.

## SteadyStep prototype

```sh
python app/server.py --open
```

Or open `http://127.0.0.1:8765` after starting the server. The fictional walkthrough, source library and aggregate CHARLS capacity explorer run without cloud keys. The [app instructions](app/README.md) describe optional local speech recognition and read-aloud. The prototype illustrates the research workflow. It has no individual fall-score service and no user evaluation.

## Citation and availability

Cite release `v1.0.0` along with the associated article. [Code availability text](docs/code-availability.md) contains a submission-ready paragraph with a link placeholder for the final repository. Consult [rights and third-party terms](LICENSE.txt) before redistributing or reusing the contents.
