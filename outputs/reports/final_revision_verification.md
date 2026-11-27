# Final revision verification ? NCRB consistency audit

## Scope and decision

This audit covers the NCRB India pipeline only. Per the owner's instruction, the Chicago pipeline was not modified or evaluated. No models were retrained and no saved experiment outputs were overwritten.

**Readiness: NOT SUBMISSION-READY.** The available evidence supports temporal/key integrity and saved metric consistency, but official NCRB publication-time availability and semantic category overlap between predictors and target remain unresolved. Citation numbering and local cross-references were checked. A limited DOI metadata spot-check found a year discrepancy in reference [4] (the article appeared online in 2025 but the publisher's issue citation is 2026); source-by-source verification of all references and of literature claims is incomplete.

## Final consistency findings

- All 40 corrected v5 prediction artifacts checked have 671 identical district-year keys. Every key targets year 2013. The configured test window is 2013-2014, but the saved common cohort contains no 2014 predictions.
- Enhanced LSTM is reported as accuracy 0.7273 ± 0.0061 and Macro F1 0.7097 ± 0.0066, mean ± sample standard deviation over seeds 11, 23, 37, 53, and 71. The cohort is the same 671 target-year 2013 records.
- District summaries in `outputs/reports/ncrb_district_metrics_from_saved_predictions.csv` are descriptive only: each district group has n=1. No fairness assessment or interval estimates are presented.
- Target/source category overlap and historical release timing are still stated as limitations in the paper. No claim that these have been resolved was found.
 - Paper structure check: Tables I-VIII and Figures 1-4 are sequential and unique. All four figure links resolve. References [1]-[18] each match a bibliography entry, and no unmatched numbered citation was found. DOI metadata spot-checks for references [1]-[3] and [6]-[12] were broadly consistent with their listed works; [4] has an online-publication year (2025) versus issue year (2026) discrepancy. Metadata/source-claim verification for [5], [13]-[18], the thesis entry [17], and the literature synthesis remains incomplete. No broad source accuracy claim is made.
- Existing test suite: **47 passed, 0 failed**, command `.venv/Scripts/python.exe -B -m unittest discover -s tests -v`. The saved-cohort test now requires exactly year 2013. The protected-result hash test passed.

## Checklist status

| Item | Status | Evidence / result |
|---|---|---|
| Three-year history precedes each target | VERIFIED AND COMPLETE | `ML_Implementation/generate_forecasting_sequences.py` lines 16-18, 38-56, 97-105, 126-141; `outputs/audits/final_technical_completion/all_saved_sequence_year_alignment.csv`. Inputs are same-district t-3, t-2, t-1; incomplete histories are rejected. |
| Configured chronological partitions and actual test years | VERIFIED AND COMPLETE | v5 configs specify train 2001-2010, validation 2011-2012, test window 2013-2014. Prediction artifacts show all 671 common-cohort labels are year 2013, no 2014 labels. |
| Cross-split target/key integrity | VERIFIED AND COMPLETE | Target-year partitions are disjoint; saved key reconciliation found zero canonical label/key failures. All v5 prediction files share the same 671 keys. |
| Historical data available at a real forecast issue date | REQUIRES ADDITIONAL DATA | No declared issue date, official publication timestamps, or retrieval/access records. See `outputs/audits/final_technical_completion/forecast_origin_and_availability.csv`. |
| Target/predictor category overlap | PARTIALLY VERIFIED | Nine direct IPC source fields are reused across five grouped predictors. Indirect counting/category relationships are not resolved; see `outputs/audits/targeted_evidence_gaps/targeted_evidence_gap_report.md`. |
| Enhanced LSTM five-seed result consistency | VERIFIED AND COMPLETE | Paper Table IV and its summary prose agree with `model_metric_summary.csv`: accuracy 0.7273 ± 0.0061; Macro F1 0.7097 ± 0.0066; mean ± sample SD, five seeds, 671 target-year 2013 keys. |
| District-level metric interpretation | CORRECTED | Output includes sample counts and class metrics. Every district group has n=1; the report and tracking table label these as descriptive only. |
| Figures, tables, cross-references, and image paths | VERIFIED AND COMPLETE | Eight unique table captions; four sequential figure captions; four relative image links resolve. Table/figure result captions distinguish the actual 2013 cohort from configured window. |
| Reference numbering and bibliography | PARTIALLY VERIFIED | Numbering/cross-reference integrity checked for [1]-[18]. DOI metadata spot-checked [1]-[3], [6]-[12]; [4] year discrepancy noted. [5], [13]-[18], thesis metadata, and claim-to-source support still need verification. |
| Existing tests | VERIFIED AND COMPLETE | 47 tests passed. `test_locked_test_cohort_dimensions` asserts saved v4 test keys have year set {2013}. Protected hashes passed. |
| Bayesian target encoding / calibration / Chicago AUC claim | UNVERIFIED | These checks concern the separate Chicago work or are absent from the NCRB sequence pipeline; excluded from this NCRB audit. |

## Remaining issues

- Obtain NCRB release/retrieval evidence and define the forecast origin before claiming operational feature availability.
- Obtain official NCRB category definitions/counting rules to assess indirect predictor-target overlap.
- Resolve reference [4]'s online year (2025) versus issue citation (2026), then verify all [1]-[18] metadata and whether cited sources support the literature-review statements. The current check is partial and is not enough to attest source accuracy.
- The test suite's configured-window metadata still records 2013-2014; actual prediction artifact year coverage is 2013 only. Reports and paper distinguish these facts.

## Files changed in this consistency pass

- `docs/paper/revised_paper_draft.md`
- `tests/test_model_reproducibility_and_metrics.py`
- `outputs/reports/final_revision_verification.md`
- `outputs/reports/reviewer_comment_tracking.md`
- `outputs/reports/leakage_verification.md`
