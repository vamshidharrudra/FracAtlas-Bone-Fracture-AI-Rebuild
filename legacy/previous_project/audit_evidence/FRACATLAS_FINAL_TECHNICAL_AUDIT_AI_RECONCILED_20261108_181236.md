# FracAtlas Final Technical Dataset Audit

**Report date:** 2026-11-08T18:12:36
**Overall status:** `TECHNICAL_CANDIDATE_VALIDATED_AI_ONLY_RECONCILIATION_COMPLETE_HOLDS_REMAIN`

## 1. Executive summary

The FracAtlas source dataset contains 4,083 unique records. Candidate V2 contains 3,856 records and passed the documented final technical validation. It has 2,718 training, 569 validation and 569 test records, with no known exact-pixel duplicate groups remaining and no cross-split ID overlaps.

Candidate V2 is **not approved for training or evaluation**. An AI-only, non-clinical preliminary assessment of 21 images has been recorded and reconciled against source metadata and annotation formats. It does not establish clinical ground truth. VOC annotation-generation provenance remains unresolved.

## 2. Source and split audit

| Measure | Result |
|---|---:|
| Source records | 4,083 |
| Original split union | 4,068 |
| Clean split union | 4,010 |
| Original-only versus clean | 58 |
| Clean-only versus original | 0 |
| Original-union unassigned | 15 |
| Split overlaps | 0 |

Original splits: train 2,847; validation 609; test 612.  
Clean splits: train 2,810; validation 598; test 602.

## 3. Candidate dataset

| Version | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Candidate V1 | 2,761 | 569 | 572 | 3,902 |
| Candidate V2 | 2,718 | 569 | 569 | 3,856 |

Candidate V2 passed independent final technical validation. Its 3,856 retained images were reverified. Raw and pixel hash mismatches were zero, and no known exact-pixel duplicate groups or cross-split overlaps remained.

The V1-to-V2 reduction was 46 records, involving technical deduplication, held groups and two ambiguous physical-image IDs. The 124 original registered risk members must not all be described as confirmed duplicates.

## 4. Annotation and VOC provenance

The official Figshare Version 5 archive passed its MD5 verification. It contained 4,083 VOC XML records, matching the number of local XML records.

| Official-versus-local XML result | Count |
|---|---:|
| Exact semantic match | 3,364 |
| Boxes within 2 pixels | 692 |
| Metadata-only difference | 25 |
| Object-count or class difference | 2 |

The 25 metadata-only differences concern `segmented`, `source`, `folder` and `path`; their object annotations are identical.

The two substantive differences are IMG0003375 and IMG0003376. In both cases, official VOC contains zero objects, while local VOC has one fractured object and COCO has one annotation. Each image ID has two physically identical candidate files in different class folders. The authoritative file/class association is unresolved. Both IDs remain held/excluded.

### EXIF-aware geometry

The initial IMG0002628 mismatch was caused by comparing YOLO coordinates using raw dimensions rather than the EXIF-oriented display dimensions. After orientation correction, VOC, COCO and YOLO geometries match within tolerance.

The global EXIF-aware comparison found no remaining VOC-YOLO geometry differences among comparable images.

### Provenance conclusion

The published conversion workflow is COCO ? YOLO ? Pascal VOC. The two local conversion notebooks match the official Version 5 notebook hashes. However, the local YOLO-to-VOC notebook has no saved execution evidence, and its code does not match the existing XML dimensions and pixel-coordinate output. The exact generation history of the current VOC XML files is therefore **unverified**.

## 5. Image integrity

59 images failed strict decoding and could only be partially decoded when lenient mode was enabled. Lenient decoding does not establish image integrity. These records remain excluded/held.

Four physical candidate files for IMG0003375 and IMG0003376 passed strict loading, but their authoritative class-folder associations remain unresolved.

## 6. Checkpoint and evaluation risks

The audited checkpoint lineage is 6.8 ? 6.12 ? 6.33 ? 6.75 ? 6.109 ? 6.129, with a separate 6.74 branch.

The audit documented 14 exact train-side counterparts on test endpoints and 371 reconstructed sampler presentations across the checkpoint lineage. Two Stage 6.8 train-manifest counterparts have unknown sampler exposure. These findings indicate historical evaluation-exposure risks; they do not quantify metric inflation. No checkpoints were modified and no retraining was performed.

## 7. AI-only review and annotation reconciliation

The selected review scope is AI-only and non-clinical. A preliminary AI assessment examined 21 images:

| AI finding | Count |
|---|---:|
| FRACTURE_PRESENT | 2 |
| INDETERMINATE | 19 |

All 21 images were rated limited quality. Confidence counts: {'LOW': 19, 'MODERATE': 2}. Source-image hash checks passed for all 21 images. No independent bounding boxes were assigned.

### Corrected COCO reconciliation

| COCO join outcome | Count |
|---|---:|
| NO_COCO_IMAGE_ENTRY | 4 |
| WITH_ANNOTATIONS | 17 |

The corrected exact COCO image-ID join confirms one annotation each for IMG0002998 and IMG0003034, matching the earlier Stage 8.1 evidence. The previous reconciliation incorrectly reported zero annotations for these two records.

The two AI fracture-present findings are IMG0002750 and IMG0004114. Both have source `fractured=1`, one VOC object and one YOLO label, but zero associated COCO annotations. These are annotation-coverage differences, not contradictions between the source label and the AI assessment. The visible morphology was described as fracture-related postoperative change; acuity and current clinical significance cannot be established.

### Candidate V2 membership correction

| Candidate disposition | Count |
|---|---:|
| EXCLUDED_IN_CANDIDATE_V1_STAGE_9_5 | 5 |
| EXCLUDED_IN_CANDIDATE_V2_STAGE_9_9 | 16 |

All 21 reviewed IDs are excluded from Candidate V2. Sixteen were excluded in Stage 9.9. The remaining five?IMG0002998, IMG0004280, IMG0003034, IMG0004314 and IMG0004341?were already quarantined in Candidate V1 at Stage 9.5. They are not retained Candidate V2 records.

CASE_A (ICOMP_022) remains the exact-pixel train/test group. CASE_B (ICOMP_008) remains the exact-pixel train/validation group with one unassigned member. The AI findings for all five are indeterminate and do not resolve their conflicting source labels.

The AI-only assessment is not clinical ground truth. Indeterminate findings are not negative findings. No labels or annotations were automatically changed.

## 8. Patient-level independence

No patient, study, examination or accession identifiers were found in the inspected metadata. Patient-level independence and patient-level leakage therefore cannot be established or quantified.

## 9. Final readiness decision

**Candidate V2:** Technically validated candidate; 3,856 records.  
**AI-only review:** Completed as a non-clinical preliminary assessment of 21 images.  
**Candidate V2 membership of reviewed records:** All 21 excluded (16 at Stage 9.9; five already quarantined at Stage 9.5).  
**VOC generation provenance:** Unresolved.  
**Image integrity holds:** 59 strict-read failures and two ambiguous physical-image IDs.  
**Training approval:** Not granted.  
**Evaluation approval:** Not granted.

### Remaining technical and governance controls

1. Preserve the 59 strict-read failures as excluded unless authoritative integrity evidence resolves them.
2. Keep the eight held exact-pixel groups and two ambiguous physical-image IDs excluded.
3. Preserve source labels and annotations; the AI-only review does not adjudicate label correctness.
4. Keep the VOC generation-lineage limitation documented; do not regenerate or overwrite XML annotations without evidence and authorization.
5. Continue to disclose that patient/exam-level independence is not established and that historical checkpoint exposure risks do not quantify metric inflation.
6. Maintain the existing training and evaluation blocks until the relevant dataset-governance and task-specific validation requirements are formally satisfied.

## 10. Integrity declaration

This report does not modify source images, annotations, original splits, Candidate V1, Candidate V2 or checkpoints. It does not perform training or evaluation and does not grant approval for either.

---

*This is a technical audit report. It does not establish clinical ground truth or patient-level independence.*

## 11. Corrected AI-only reconciliation ? evidence registration

**Status:** VERIFIED ? corrected lineage and COCO exact-join reconciliation.

Corrected evidence is stored in:

`audit_outputs\AI_ONLY_ANNOTATION_RECONCILIATION_20261108_175632`

Files created by this revision:

- `ai_only_reconciliation_details_CORRECTED_20261108_181236.json`
- `ai_only_reconciliation_matrix_CORRECTED_20261108_181236.csv`
- `ai_only_reconciliation_summary_CORRECTED_20261108_181236.json`
- `corrected_lineage_and_coco_join_20261108_180533.json`
- `AI_ONLY_RECONCILIATION_FINAL_20261108_181236.md`

The corrected reconciliation confirms:

- 21 AI-only assessments: {'INDETERMINATE': 19, 'FRACTURE_PRESENT': 2}.
- Source-image raw hash checks passed: 21/21.
- Candidate V2 reviewed-record membership: all 21 excluded; none retained.
- Stage 9.9 exclusions: 16.
- Stage 9.5 pre-existing quarantines: 5.
- The Stage 8.1 COCO evidence for IMG0002998 and IMG0003034 is confirmed by the corrected exact image-ID join.

The previous AI reconciliation summary is retained as historical evidence, but its Candidate V2 presence count and COCO annotation count are superseded by this corrected revision.

No source data, annotations, splits, Candidate V1, Candidate V2, images or checkpoints were modified. No training or evaluation was performed. Training and evaluation approval remain not granted.

---

*This remains a technical dataset audit with an AI-only, non-clinical preliminary assessment. It does not establish clinical ground truth or patient-level independence.*
