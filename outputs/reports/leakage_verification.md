# Leakage verification — NCRB pipeline scope

**Scope:** NCRB district-year five-class forecasting only. Chicago domestic classification is a separate project and was excluded per the owner's instruction. No cross-pipeline counts, targets, features, or metrics are used below.

## Sequence and split audit

| Check | Status | Evidence / result |
|---|---|---|
| Sequence constructor | VERIFIED AND COMPLETE | `ML_Implementation/generate_forecasting_sequences.py` lines 16-18, 38-56, 97-105, 126-141 (sequence assembly and metadata checks): for target year t, exact same-district feature rows at t−3, t−2, t−1; rejects incomplete sequences; stores target-year label separately. |
| Historical inputs precede target | VERIFIED AND COMPLETE | `outputs/audits/final_technical_completion/all_saved_sequence_year_alignment.csv`: strict consecutive t−3..t−1 checks PASS for audited saved sequence metadata and prediction files. |
| Chronological boundaries | VERIFIED AND COMPLETE | Configured train 2001-2010, validation 2011-2012 and locked test window 2013-2014 in v5 run configs. Saved common-cohort predictions across five seeds contain only target-year 2013 records (671 rows), with no 2014 sequences. |
| Same test cohort | VERIFIED AND COMPLETE | Each v5 run has `locked_test_keys.csv`; run config says common 671 rows. Prior release audit reconciles saved predictions and labels/keys with zero failures. |
| Future labels in training features | VERIFIED AND COMPLETE | Sequence arrays contain feature histories; labels are joined to target-year metadata. Split masks use target years; train/validation/test target years do not overlap. No code path feeds held-out target labels into historical feature arrays. |
| Actual source availability at prediction time | REQUIRES ADDITIONAL DATA | `outputs/audits/final_technical_completion/forecast_origin_and_availability.csv` records unknown NCRB release and retrieval dates. Structural t−1 alignment does not prove data was published before a real forecast issue date. |
| Target source overlap | PARTIALLY VERIFIED | `src/target_audit.py` lines 13-23 and 33-45, `src/target_creation.py` lines 42-100, `outputs/tables/target_predictor_source_overlap.csv`, and `outputs/audits/targeted_evidence_gaps/targeted_evidence_gap_report.md`: target is separate from predictor names, but nine IPC component fields are directly shared across five grouped predictors. Indirect conceptual/category overlap remains unresolved without official annual category/counting rules. Do not call all performance leakage-free. |
| Scaling / model selection | VERIFIED AND COMPLETE | Per-seed run config states feature-wise StandardScaler fit on training sequences for validation selection, then refit on train+validation for final test; `ML_Implementation/three_year_sequence_forecasting_experiment.py` lines 22-29, 67-89, 104-116 shows the fit/selection/refit pattern for the corrected sequence procedure. Model/epoch or C selection uses validation macro-F1. `test_used_for_selection: false`. |

## NCRB Bayesian target encoding and calibration

No Bayesian target encoder or post-hoc calibration step is used in the corrected v5 GRU/LSTM sequence pipeline. The saved procedure uses direct historical feature sequences, standardization, validation-based model/epoch selection, refit on train+validation, and locked test evaluation. Accordingly, NCRB target-encoding and calibration leakage checks are not applicable to these saved sequence results. Chicago-specific encoding/calibration implementation review was excluded per owner request; those items remain **UNVERIFIED** for Chicago.

## Multi-seed metrics

Source: `ML_Implementation/corrected_temporal_results/corrected_v5_multiseed/model_metric_summary.csv`. Values are mean +/- sample SD across five seed runs (11, 23, 37, 53, 71), all evaluated on the same locked 671 NCRB district-year keys, all target year 2013; no 2014 sequences occur in the common cohort.

| Model | Variant | Accuracy | Macro F1 | Weighted F1 | Macro OvR ROC-AUC |
|---|---|---:|---:|---:|---:|
| GRU | Baseline | 0.7192 ± 0.0040 | 0.7005 ± 0.0062 | 0.7244 ± 0.0042 | 0.9371 ± 0.0020 |
| GRU | Enhanced | 0.7249 ± 0.0082 | 0.7083 ± 0.0076 | 0.7298 ± 0.0079 | 0.9361 ± 0.0021 |
| LSTM | Baseline | 0.7159 ± 0.0023 | 0.6972 ± 0.0043 | 0.7217 ± 0.0023 | 0.9369 ± 0.0014 |
| LSTM | Enhanced | 0.7273 ± 0.0061 | 0.7097 ± 0.0066 | 0.7319 ± 0.0054 | 0.9364 ± 0.0017 |

SD here measures variation across optimization seeds on a fixed test cohort. District groups have n=1; district metrics in `outputs/reports/ncrb_district_metrics_from_saved_predictions.csv` are descriptive only. No district fairness assessment or interval estimates are presented. Confusion matrices are saved per model run and recomputed in `outputs/audits/final_release_readiness/recomputed_confusion_matrices_long.csv`.

## Separate out-of-scope Chicago claims

The 0.6876→0.9132 AUC change, Domestic target construction, Chicago count/feature reconciliation, 2025 calibration, and Chicago feature leakage cannot be verified from the NCRB code/results. Per owner instruction, they are untouched and unverified in this deliverable.
