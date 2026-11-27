# Dataset count reconciliation — NCRB pipeline scope

## Scope

The project owner asked that Chicago changes be ignored because Chicago is a separate colleague's project. This reconciliation therefore covers the NCRB India district-year pipeline only. The Chicago figures 756,085 and 757,898, Chicago stage table, and Chicago 14/15/29 predictor discrepancy are not reconciled here and should not be combined with NCRB counts.

## NCRB row counts and cohorts

| Stage / cohort | Rows | Evidence and interpretation |
|---|---:|---|
| Integrated district-year source | 9,856 | Paper draft reports this count; pipeline stage audits are under `outputs/audits/final_corrections_v5/` and `outputs/audits/final_technical_completion/`. This is a district-year row count, not Chicago incident count. |
| Canonical valid violent-burden target | 9,631 | `outputs/audits/targeted_evidence_gaps/targeted_evidence_gap_report.md` reports 9,631 valid-target rows. 225 all-missing grouped feature rows are preserved as missing for relevant groups, not blanket-filled with zero. |
| Complete three-year baseline sequence metadata | 7,161 | `outputs/audits/final_technical_completion/all_saved_sequence_year_alignment.csv`; historical artifact, not final common evaluation cohort. |
| Complete three-year enhanced sequence metadata | 5,842 | Same audit; exact sequence availability depends on selected feature completeness. |
| Strict common sequence cohort | 5,842 | Corrected v3 shared-cohort input and corrected v4/v5 evaluation basis; same cohort for paired baseline/enhanced comparisons. |
| Training sequence targets | 3,847 | Corrected paper and locked cohort report; target years 2001-2010. |
| Validation sequence targets | 1,324 | Corrected paper and locked cohort report; target years 2011-2012. |
| Test sequence targets | 671 | Saved v5 predictions: all 671 rows target 2013; no 2014 sequences occur in the common cohort. |
| Configured locked test target years | 2013–2014 | Per-seed `run_config.json`. |
| Locked test cohort | 671 | All corrected v5 paired runs use 671 same district-year target keys. This differs from earlier v1/v2 artifacts; those historical outputs had unequal key sets (1,276 baseline vs 671 enhanced) and are explicitly superseded in `outputs/audits/final_release_readiness/release_readiness_report.md`. |

## Explanation of sequence row differences

Three-year sequences exist only where the same normalized district has complete feature rows for each of t−3, t−2, and t−1. The generator rejects incomplete histories rather than padding or imputing them. Baseline and enhanced feature availability differ, so their historical metadata counts differ (7,161 vs 5,842). Controlled comparisons subsequently use the strict shared cohort (5,842 sequences), and the configured test window is 2013-2014. The saved common-cohort predictions contain 671 target-year 2013 rows and no 2014 rows. These are sequence-eligibility/cohort effects, not evidence of lost incident records.

## Status

- NCRB counts/cohort: **PARTIALLY VERIFIED** — sequence counts and the locked cohort are supported by saved artifacts and audit tables; the full original download-to-integrated source lineage remains partially unverified.
- Chicago counts 756,085 vs 757,898 and 14/15/29 features: **UNVERIFIED** per owner instruction. Chicago inputs and processing artifacts were not edited or used.

Original NCRB source downloads, retrieval timestamps and complete source extraction logs remain required to close provenance gaps. See `outputs/audits/targeted_evidence_gaps/targeted_evidence_gap_report.md`.
