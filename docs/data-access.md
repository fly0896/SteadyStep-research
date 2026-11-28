# Data sources and local inputs

The public result tables in `results/` are aggregated. `results/provenance.json` links each table to its source worksheet by name and SHA-256 and records the public CSV hash. The named input folders below are ignored by Git. Store authorized data in a separate working copy.

| Source | Study use | Local placement |
| --- | --- | --- |
| [CDC BRFSS annual survey files](https://www.cdc.gov/brfss/annual_data/annual_data.htm) | BRFSS 2023 for R1 and R4, US source data for R6, 2021–2025 surveys for R3 | Extract the 2023 SAS transport file to `data-local/us/processed/LLCP2023.XPT`. The R3 acquisition script downloads other waves into `experiment_pipeline/outputs/data_expansion_v4/downloads/`. |
| [CPSC NEISS annual data](https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data) | R2 injury surveillance and narrative extraction | From each original 2019–2025 release, place the tab-delimited or Excel file in `data-local/us/neiss/` as `neissYYYY.tsv` or `neissYYYY.xlsx`. The readers need original column names. |
| [US Census age and sex population estimates](https://www.census.gov/data/tables/time-series/demo/popest/2020s-national-detail.html) | R2 denominators and standard population | Place the 2010–2020 vintage file `nc-est2020-agesex-res.csv` under `data-local/us/raw/census/`. The [2010–2020 series](https://www.census.gov/data/tables/time-series/demo/popest/2010s-national-detail.html) supplies 2019. Place the 2025 vintage file `nc-est2025-agesex-res.csv` under `experiment_pipeline/outputs/downloads/` or let `acquire.py` fetch it. |
| [NOAA nClimGrid-Daily](https://www.ncei.noaa.gov/products/land-based-station/nclimgrid-daily) and [NOAA nClimDiv](https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/) | State-area daily exposure windows, climate normals and monthly comparison data | Run the daily and normals acquisition scripts. Place monthly `climdiv_state_month.parquet` in `data-local/us/processed/` with `state_fips`, `year`, `month`, `tmpc` (°F) and `pcpn` (inches). The older national-sensitivity branch also expects `weather_us_daily_popweighted.csv` in this directory for 2019–2025. |
| [NYC Environment and Health Data Portal](https://a816-dohbesp.nyc.gov/IndicatorPublic/data-features/heat-syndrome/) | R3 supplementary all-age heat-related ED series, with a 2025 temporal holdout | The R3 acquisition command fetches the observed daily series pinned to [the study revision](https://github.com/nychealth/EHDP-data/tree/547482b9df589006543e13e8cdf6546e00ed9998/key-topics/heat-syndrome). |
| [CHARLS 2018 Wave 4](https://charls.pku.edu.cn/en/Data/a2018_CHARLS_Wave_4.htm), [CHARLS 2020 Wave 5](https://charls.pku.edu.cn/en/info/1190/1331.htm) and [data access terms](https://charls.pku.edu.cn/en/Faq/Frequently_Asked_Questions.htm) | R6 common-input transport, follow-up outcomes and local development | Register and obtain the files from CHARLS. Place original Stata modules in `2018-2020charls/2018charls/` and `2018-2020charls/2020charls/`. Retain the supplied dictionaries and questionnaires locally. |

R6 reads `Demographic_Background.dta`, `Health_Status_and_Functioning.dta` and `Sample_Infor.dta` for both waves, plus `Weights.dta` and `Cognition.dta` for 2018. Consult both preparation scripts for field-level eligibility and mapping. Access to records and participant-level outputs follows CHARLS terms. The public package contains aggregate results only.

For R3 monthly comparison data, obtain the four [NOAA statewide nClimDiv files](https://www.ncei.noaa.gov/pub/data/cirs/climdiv/) for `tmpcst`, `pcpnst`, `tmaxst`, and `tminst`. The workflow used the `20261006` vintage. Save those files locally in one directory and run `python scripts/prepare_climdiv.py DIRECTORY`. The script writes the expected monthly Parquet using the included state code crosswalk. An updated vintage can change monthly sensitivity results.

Set `STEADYSTEP_US_DATA` to an absolute authorized data directory to override `data-local/us/`. R6 scripts use the layout above and write private outputs under `R4_CHARLS外部验证_v1/` and `R4_CHARLS精度诊断与改进_v2/`. Keep these outputs local. The external and local-update branches use the same cohort with distinct validation roles.

## Models and evidence

| Purpose | Upstream reference |
| --- | --- |
| R2 and R5 generation | [Qwen2.5-3B-Instruct, revision aa8e725](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) |
| R5 dense retrieval | [intfloat/e5-small-v2, revision ffb93f3](https://huggingface.co/intfloat/e5-small-v2/tree/ffb93f3bd4047442299a41ebb6fa998a38507c52) |
| R6 local and source-context sensitivities | [TabICLv2, revision 4dcd344](https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19), `tabicl-classifier-v2-20260212.ckpt` |

R5 evidence references and selection logic are in `experiment_pipeline/integrated_r5_v6/evidence.py`. Full texts, excerpts and case-level study files follow their source terms and are kept outside this release. A current web download may differ from the extracted pages used in the study.
