# FracAtlas Bone Fracture AI
## Final Dataset, Leakage and Model-Provenance Audit

**Final audit stage:** 6.205

**Project audit status:** COMPLETED WITH DOCUMENTED EXCEPTIONS

**Audit scope:** Stages 6.142?6.205 and their referenced evidence registers.

---

## 1. Executive summary

This audit examined source metadata, split membership, exact and visual image duplication,
historical checkpoint provenance, sampler exposure, strict image decoding and audit
artifact integrity.

The audit identified image-level cross-split contamination risk affecting
**29 test-involved duplicate/candidate groups**.
Of these, **18** have exact decoded-pixel matches.

The visual candidates were assessed preliminarily by AI. These results must not be
represented as confirmed patient identity or examination identity.

Fourteen exact train-side counterpart images were found in the primary checkpoint
lineage. Sampler replay reconstructed **371**
presentations across five later training stages. These are conditional replay counts,
not original historical sampler logs.

Two critical source-label conflict components remain unresolved. Other fracture-count,
metadata, visual-identity and test-boundary risks are retained in the final risk register.

The source dataset and split files were not corrected during this audit. No model was
retrained, and no test predictions were used to quantify metric inflation.

## 2. Dataset and split integrity

- Source records: **4083**
- Original split union: **4068**
- Clean split union: **4010**
- Original-only records excluded from clean splits: **58**
- Source records absent from original split union: **15**
- Duplicate split rows: **0**
- Unknown split IDs: **0**
- Original split-family overlaps: **0**
- Clean split-family overlaps: **0**
- Shared split assignment changes: **0**
- Source-label mismatches where checked: **0**

The clean split family is a strict subset of the original split family. The 58
original-only records were previously traced to strict image-decoding exclusions.
The additional 15 source records were not assigned to the original split union.

Four of those 15 unassigned records are fractured and have COCO annotations.
Their absence from existing split files should not be interpreted as proof that
their annotations are invalid.

## 3. Image integrity

The final image inventory recorded:

- Strict decoding passed: **4022**
- Strict decoding failed: **59**
- Not checked because of missing or multiple physical matches: **2**
- Records without exactly one physical image match: **2**

All 58 original-only images were found and failed strict decoding in the current check.
The additional decode failure belongs to the source records outside the original
split union.

The exact image IDs and decode/matching exceptions are listed in
`integrity_exceptions.csv`. No image was repaired, deleted, moved or replaced.

## 4. Duplicate and split-contamination findings

The test-involved groups comprise:

- 22 train-test groups.
- 7 validation-test groups.
- 18 exact decoded-pixel groups.
- 8 high-confidence visual candidates.
- 2 probable visual candidates.
- 1 uncertain visual candidate.

Exact decoded-pixel equality is evidence of image duplication. Visual correspondence
assessments are preliminary AI screening and do not establish patient identity,
examination identity or clinical equivalence.

The integrated 58-component register includes overlapping risks. The principal
corrected counts are:

- Critical source-label conflicts: **2**
- Fracture-count conflict components, including overlap: **6**
- Metadata-hold components: **7**
- Components crossing the test boundary: **29**
- Formal test-boundary-review dispositions: **23**
- Visual-review components: **10**

These categories overlap and must not be added together as mutually exclusive totals.

## 5. Checkpoint provenance and training exposure

The verified primary checkpoint lineage is:

`6.8 ? 6.12 ? 6.33 ? 6.75 ? 6.109 ? 6.129`

Stage 6.74 is a separate branch from Stage 6.33 and is not included in the
primary-lineage sampler replay total.

Fourteen exact train-side counterparts of test endpoints were present in the
primary lineage. Across Stages 6.12, 6.33, 6.75, 6.109 and 6.129, replay
reconstructed **371** sampler presentations.

Important limitations:

- Stage 6.8 contained two exact train-side counterpart images in its training
  manifest, but their historical per-image sampler exposure was not recovered.
- Replay was performed using the current PyTorch environment and is conditional
  on compatible historical behavior.
- Reconstructed counts are not original sample-index logs.
- The Stage 6.129 training script recorded `test_split_loaded=False`. This does
  not eliminate the separate issue of training on exact copies of test images
  present in its training manifest.
- Six of seven known historical checkpoint hashes were matched in the current
  project search. The remaining hash was not found. This is not proof of a
  hash mismatch or deletion.

The evidence supports an image-level train/test contamination risk for affected
cases. It does not quantify how much the historical model metrics were inflated.

## 6. Label and metadata review

Two components retain critical fracture-label conflicts. These must remain on hold
until the original label discrepancy is adjudicated.

Six components have fracture-count conflict flags: four standalone count conflicts
and two that overlap with the label-conflict cases.

Seven integrated components retain metadata holds. Source metadata was preserved.
No automatic relabeling or metadata correction was performed.

AI visual assessment is not clinical label adjudication. No statement in this report
should be interpreted as confirmation by a radiologist or orthopaedic specialist.

## 7. Patient-level leakage limitations

No patient, study, examination, accession, series or equivalent identifiers were
found in the inspected source/split CSVs and COCO image metadata.

Consequently:

- Patient-level leakage could not be assessed.
- Exact image duplication does not establish that two images belong to the same
  patient or examination.
- The audit cannot establish patient-level split independence.

## 8. Model evaluation implications

The current historical test evaluation should **not be described as a clean,
independent image-level generalization estimate** until the cross-split image
relationships and associated label/metadata holds are resolved.

The audit did not use test predictions to select thresholds, calibrate outputs
or estimate metric inflation. Historical metrics should remain labelled as
historical and potentially affected by contamination.

A future evaluation should use a documented, leakage-aware grouping procedure,
resolve label conflicts before assigning corrected splits, and preserve a
genuinely untouched evaluation set. Patient-level splitting requires reliable
patient or examination identifiers; these were not available in the inspected
metadata.

## 9. Recommended actions

1. Keep the two critical label-conflict components on hold.
2. Review the four standalone fracture-count conflicts and seven metadata holds.
3. Resolve exact and visual cross-split relationships before constructing corrected
   group-aware splits.
4. Investigate the physical image-match exceptions in the integrity register.
5. Preserve the historical checkpoint lineage and document the one checkpoint hash
   that was not located.
6. Re-run model evaluation only after the corrected split protocol is independently
   verified; do not reuse a contaminated test set as an unbiased benchmark.

These are recommendations only. No corrective action was authorized or executed
during this audit.

## 10. Reproducibility and output files

The final audit folder contains:

- `final_audit_summary.json`
- `final_findings_register.csv`
- `final_integrated_risk_register.csv`
- `integrity_exceptions.csv`
- `checkpoint_exposure_register.csv`
- `split_integrity_register.csv`
- `checkpoint_hash_reconciliation.csv`
- `final_evaluator_audit_report.md`
- `audit_artifact_manifest.csv`

Prior stage evidence remains in its original `audit_outputs` subfolders.

## 11. Change-control statement

No source dataset, split CSV, label, image, prediction or checkpoint was modified.
No retraining or test-prediction analysis was performed. Audit outputs were created
as separate records under `audit_outputs`.

The SHA-256 values generated during Stage 6.204 are current-state snapshots.
Where an earlier baseline hash was not available, they do not independently prove
historical immutability.

---

**Final status: Audit stages 6.202?6.205 completed, with exceptions and limitations
explicitly documented.**
