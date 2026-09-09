# Release readiness and provenance checks

This is a curated local release candidate. No public repository or archival DOI has been created.

1. **Screening area.** Processing selects |I|=10 mA, which represents 10 mA cm−2 only for 1 cm2 exposed area. Confirm geometry before final publication.
2. **Raw coverage.** TEA-GLOSS round 3 sample folders 21–40 are empty. Their reported values remain in the SI-derived table, but cannot be independently recalculated from this collection. TEA-GA round 1 sample 15 uses lsv1.txt. TEA-GA round 3 stores positive cathodic current magnitudes; sign handling is explicitly documented in the audit script.
3. **Recipe totals.** Some nominal aliquot vectors do not sum to 1 mL. The model code reads these recorded values directly; the Figure S3 code normalizes each vector by its sum. Neither representation is a measured alloy composition. No raw recipe was silently changed.
4. **Validation.** SHAP.py fits hyperparameter search on all data before five-fold/8:2 evaluation. The original metrics are post-selection, not nested-validation results. The neural-network code normalizes targets before its random 80:20 split. Independent/grouped evaluation is needed for stronger prospective accuracy claims.
5. **Historical code versus complete run.** The core Au–Cu–Pd–Pt–Ir implementation is supplied, but its full data3/HER_1000.csv training inputs, historical split indices and final checkpoints were not identified under the expected names. Alternate-element her_design_v2 files were not substituted. The 18,000 site structures and id_prop.xlsx do not by themselves establish the exact aggregation into 1000 pretraining labels.
6. **MD definition.** Saved Volmer-like flags and Figure 5h fractions use nHB<=2, exactly one H-down, and nearest M–H<=2.8 Å. The separate short-contact fraction uses 3.0 Å. The revised SI distinguishes these. Verify surface-plane versus nearest-surface-atom distance definitions against the stored columns.
7. **Electronic grids.** Charge-density grids are named *_CHGCAR_diff_pseudo.vasp. The data are preserved with their original names. Confirm their generation and relationship to original electronic-structure outputs before treating them as independently verified DFT densities.
8. **Experimental validation.** This collection includes FTIR exports, device data and screening curves, but does not establish all missing FTIR fit constraints, bulk ICP composition, independent synthesis repeats, Tafel fit intervals or device gas-efficiency measurements. Do not create these by inference.
9. **Final publication.** Resolve the author-approved code/data license, final full-author citation, public links, instrument metadata review, and manuscript ToC graphic. Existing embedded figure-axis issues require original figure-source editing and verification.

The unselected source files remain untouched in the author's original SI directory. Every source path has a disposition in file_manifest.csv.
