# FracAtlas Final Technical Dataset Audit

**Report date:** 2026-11-08T15:23:04  
**Overall status:** `TECHNICAL_CANDIDATE_VALIDATED_HUMAN_REVIEW_PENDING`

## 1. Executive summary

The FracAtlas source dataset contains 4,083 unique records. Candidate V2 contains 3,856 records and passed the documented final technical validation. It has 2,718 training, 569 validation and 569 test records, with no known exact-pixel duplicate groups remaining and no cross-split ID overlaps.

Candidate V2 is **not approved for training or evaluation**. Independent human review and clinical adjudication have not been completed. VOC annotation-generation provenance remains unresolved.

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

## 7. Human and AI review

Stage 10.1 prepared two separate blinded reviewer packets containing 21 images each, with different randomized orders. Stage 10.2 packet QA passed.

At the last recorded intake:
- Reviewer 1 completed form: not received.
- Reviewer 2 completed form: not received.
- Human review: incomplete.
- Clinical adjudication: incomplete.

A separate AI-only preliminary review examined 21 images. It is not a human review, clinical diagnosis, independent reviewer attestation, or substitute for adjudication.

## 8. Patient-level independence

No patient, study, examination or accession identifiers were found in the inspected metadata. Patient-level independence and patient-level leakage therefore cannot be established or quantified.

## 9. Final readiness decision

**Candidate V2:** Technically validated candidate.  
**Human adjudication:** Pending.  
**VOC generation provenance:** Unresolved.  
**Image integrity holds:** 59 strict-read failures and two ambiguous IDs.  
**Training approval:** Not granted.  
**Evaluation approval:** Not granted.

### Required outstanding actions

1. Obtain two independent completed human-review forms and validate their completeness and agreement.
2. Resolve or formally retain the two ambiguous physical-image IDs as excluded.
3. Keep the 59 strict-read failures excluded unless authoritative integrity evidence resolves them.
4. Document the unresolved VOC generation lineage; do not regenerate or overwrite XML annotations without evidence and authorization.
5. Complete consensus/adjudication and a final governance decision before training or evaluation.

## 10. Integrity declaration

This report does not modify source images, annotations, original splits, Candidate V1, Candidate V2 or checkpoints. It does not perform training or evaluation and does not grant approval for either.

---

*This is a technical audit report. It does not establish clinical ground truth or patient-level independence.*


## 11. AI-only preliminary assessment ? evidence registration

**Status:** VERIFIED AS SEPARATE AI-ONLY SUPPORTING EVIDENCE

Location: `audit_outputs\stage_10_ai_only_preliminary_review`

Files:
- `AI_ONLY_preliminary_assessment_NOT_HUMAN_REVIEW.csv`
- `AI_ONLY_review_readme_copy.txt`

CSV records: 21

CSV SHA-256: `68c77c4efddd2fef60723b2a95c1dd25fedb2a1c222a03501f26e91bdd76d5bc`

README SHA-256: `c92e5911829a9822500599f0d401239b18c5e7f4bb20763cce42bb1043284d8c`

Recorded preliminary assessment:
- 21 images examined.
- 2 with visible fracture-related postoperative changes.
- 19 indeterminate.

This assessment is AI-generated and non-clinical. It is not a completed
human reviewer form, independent clinical assessment, or clinical
adjudication. It must not be substituted for Reviewer 1 or Reviewer 2.

Human review remains pending. Training and evaluation approval remain
not granted.

This report revision registers the AI evidence without changing the
previous audit conclusions or modifying Candidate V2.
