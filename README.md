# Polymer-coated magnesium: evidence synthesis and study-aware machine learning

Data, original analysis code and completed numerical results for a retrospective study of polymer-coated magnesium. P095 and DOI 10.3390/polym18020205 are excluded. This repository contains no manuscript, supplementary document or figure files.

## Folders

- **Data/**: full endpoint-register CSV, exact ML candidate input and added-source records.
- **Code/**: evidence analysis, corrected model runner, original model engine and assay-family analysis.
- **Results/**: matched comparisons, sensitivities, time series and saved model results. `Corrected_ML/data/` contains the exact rate and ratio cohorts; `Corrected_ML/tables/` contains predictions, metrics, tuning logs, fold plans and eligibility checks.
- **Audit/**: source corrections, matching/endpoint decisions, exclusions and analysis protocol needed to interpret or reproduce the results.

The register has 2,863 endpoint rows under 118 recorded study identifiers. The corrected model input has 574 candidate rows. The final rate cohort has 210 outcomes/58 study groups; the ratio cohort has 107 outcomes/41 groups. The main matched evidence comprises five coating cases in three studies; the additional inherited cases remain sensitivity evidence.

## Run

Use Python 3.12; the recorded interpreter was 3.12.16. From this repository folder:

```bash
python -m pip install -r requirements.txt
python Code/Analyze_protection_transfer.py
python Code/Assay_specific_ML.py
```

Completed results are already supplied. To intentionally refit the full corrected nested benchmark:

```bash
python Code/Run_corrected_ML.py
```

Run the wrapper above, not `Original_model_engine.py` directly. The engine is imported by the wrapper, which reads the supplied CSV input. The original scripts can generate local plots; plot outputs are ignored by Git and are not included in this repository ZIP.

Validation uses five outer study folds, three inner study folds and seeds 42, 2026 and 3407. Studies are equally weighted, with training-only preprocessing and selection. MAE is primary; R² is secondary. Bootstrap intervals condition on fitted predictions. Recorded ML versions are pinned in `requirements.txt`; plotting/workbook versions were not fully recorded.

`Historical_frozen_v1_external_*` files retain the earlier external comparison for transparency. They do not validate the corrected V2 procedure. Independent human source adjudication and untouched-study validation remain pending. The descriptive assay contrast is not a universal corrosion correction factor or a clinical lifetime prediction. Source DOI and record locators are retained in the CSV files; publisher articles are not redistributed.
