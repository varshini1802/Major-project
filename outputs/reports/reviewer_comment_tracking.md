# Reviewer-comment tracking ? final NCRB consistency audit

The available checklist is the comment set because separate faculty comment text was not present in the repository. Chicago-specific items remain outside scope at the owner's direction. Status is limited to the evidence in the cited artifacts.

| Reviewer comment | Paper section | Correction made / current finding | Evidence | Status |
|---|---|---|---|---|
| Verify three-year sequences use only prior same-district records | Methods | Confirmed target year t uses same-district t-3, t-2, t-1; incomplete sequences rejected | `ML_Implementation/generate_forecasting_sequences.py`; `all_saved_sequence_year_alignment.csv` | VERIFIED AND COMPLETE |
| State configured train, validation, test boundaries and actual target-year coverage | Methods, Results, captions | Paper separates configured test window 2013-2014 from saved common cohort: 671 rows, all target year 2013 | v5 `run_config.json`; 40 prediction artifacts; revised paper | CORRECTED |
| Confirm same keys and no future labels across splits | Methods / Results | Disjoint target-year partitions; five-seed artifacts share 671 identical keys and targets | `release_readiness_report.md`; v5 `locked_test_keys.csv` and saved predictions | VERIFIED AND COMPLETE |
| Establish historical input availability at an operational forecast date | Limitations | Not established; kept explicit as unresolved | `forecast_origin_and_availability.csv` | REQUIRES ADDITIONAL DATA |
| Resolve predictor-target category overlap | Methods / Limitations | Direct overlap documented; indirect category/counting relationships remain unresolved | `target_predictor_source_overlap.csv`; `targeted_evidence_gap_report.md` | PARTIALLY VERIFIED |
| Report enhanced LSTM five-seed metrics consistently | Abstract, Results, Conclusion | Accuracy 0.7273 ± 0.0061; Macro F1 0.7097 ± 0.0066; mean ± sample SD across five seeds on 671 year-2013 rows | v5 `model_metric_summary.csv`; revised paper Table IV and summary text | CORRECTED |
| Report district summaries without overinterpretation | Supplementary report | Explicit n=1 per district; descriptive only. No fairness assessment or interval estimates presented | `ncrb_district_metrics_from_saved_predictions.csv`; revised verification report | CORRECTED |
| Align result tables, figure captions, numbering, cross-references, and links | Results | Tables I-VIII and Figures 1-4 are unique/sequential; all four linked image files resolve; NCRB test captions state year 2013 | Revised paper structural audit | VERIFIED AND COMPLETE |
| Verify bibliography references | Literature / References | Numbering 1-18 maps to entries. DOI metadata spot-checks for [1]-[3] and [6]-[12] were broadly consistent; [4] has online year 2025 versus publisher issue citation 2026. Entries [5], [13]-[18], thesis metadata, and source support for literature claims remain unverified | Revised paper numbering audit; DOI/publisher metadata spot-check | PARTIALLY VERIFIED |
| Run the existing test suite | Repository tests | 47 passed, 0 failed. Tightened the saved v4 cohort year assertion to exactly 2013 | `.venv/Scripts/python.exe -B -m unittest discover -s tests -v` | VERIFIED AND COMPLETE |
| Verify Bayesian encoding, calibration, and AUC change 0.6876 to 0.9132 | Separate Chicago project | Not evaluated in this NCRB pass, per owner's instruction; do not attribute these claims to NCRB | Scope instruction; NCRB sequence code and results | UNVERIFIED |

## Still unresolved

- NCRB publication/retrieval timing and a declared forecast origin.
- Official NCRB definitions and counting rules needed to determine indirect category overlap.
- Resolve reference [4]'s 2025 online / 2026 issue-year discrepancy; verify references [13]-[18], the thesis metadata, and each literature claim against its cited source. Complete full language/copyedit review.

**Readiness: NOT SUBMISSION-READY.**
