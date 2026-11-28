# Manuscript artifact map

The English manuscript and supplementary information are identified by hashes in `manuscript-version.json`. The tables below identify the principal source CSVs under `results/`. Each subdirectory preserves the original sheet prefix.

| Manuscript item | Public input |
| --- | --- |
| Table 1, US classification performance | R4/T02 (metrics), R4/T03 (paired differences) |
| Figure 1, study design | `figures/render.py` study workflow diagram and final submission PNG |
| Figure 2, frozen transport and local updating | R6/T02, T03, T09, T10 |
| Figure 3, capacity and case coverage | R6/T04, T05, T06 |
| Figure 4, scripted agreement and citation coverage | R5/T01 and T04 (aggregate confusion counts) |
| Figure 5, SteadyStep interface | `app/`, `figures/phone_screens/` |
| Figures S1–S3, survey associations and participation | R1/T02, T03, T04, T06, P01, P02 |
| Figures S4–S5, injury burden and extraction format | R2/T01, T03–T07, P01 |
| Figures S6–S9, climate context and NYC heat ED holdout | R3/T05–T09, T13 and S01–S03 |
| Figures S10–S11, US models | R4/T02–T06 and T08 |
| Figure S12, CHARLS thresholds and mappings | R6/T08, T09, T11, T12 |
| Figure S13, challenge and multiturn benchmark | R5/T01 and T03 |

The released results contain R1 sample-flow, weighted descriptions and model effects; R2 rates, denominators, format checks and field coverage; R3 climate support, contrast families and NYC errors; R4 performance, calibration and sensitivity results; R5 automatic diagnostics and paired differences; and R6 follow-up flow, local versus frozen model metrics, capacity, and sensitivity analyses. Figure output files regenerated under `build/` can be compared to the final PNGs in `figures/submission/`.
