from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import sys

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from skimage.segmentation import slic, find_boundaries

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import train_rf_feature_baseline as rf_code

RF = ROOT / "results" / "experiments" / "random_forest_hog_lbp_glcm_v1"

MODEL_PATH = RF / "random_forest_model.joblib"
CACHE_PATH = RF / "valid_features.npz"
SCHEMA_PATH = RF / "feature_schema.json"

VALID_MANIFEST = ROOT / "data" / "manifests" / "split_v1_valid.csv"

SMOKE_DIR = RF / "occlusion_explanation_validation_smoke_20261113_164313"
MASK_ROOT = ROOT / "data" / "derived" / "localization_masks_v2"
MASK_MANIFEST = MASK_ROOT / "mask_manifest.csv"

N_SEGMENTS = 100
COMPACTNESS = 0.1
TARGET_TOP_AREA_FRACTION = 0.25
THRESHOLD = 0.50


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def predict_probability(model, features):
    positive_index = list(model.classes_).index(1)

    probability = float(
        model.predict_proba(
            np.asarray(features, dtype=np.float32).reshape(1, -1)
        )[0, positive_index]
    )

    if not np.isfinite(probability):
        raise ValueError("Non-finite probability.")

    return probability


def extract_features(image_bytes, image_id):
    digest = sha256_bytes(image_bytes)

    features, names = rf_code.extract_features(
        image_bytes,
        digest,
        image_id,
    )

    if list(names) != FEATURE_NAMES:
        raise ValueError(f"Feature schema mismatch: {image_id}")

    return features


def main():
    global FEATURE_NAMES

    for path in (
        MODEL_PATH,
        CACHE_PATH,
        SCHEMA_PATH,
        VALID_MANIFEST,
        MASK_MANIFEST,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    print("=" * 70)
    print("RANDOM FOREST SUPERPIXEL OCCLUSION SMOKE TEST")
    print("=" * 70)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]

    if model.n_features_in_ != 1900:
        raise ValueError("Unexpected model feature count.")

    if len(model.estimators_) != 500:
        raise ValueError("Unexpected number of trees.")

    if float(bundle["threshold"]) != THRESHOLD:
        raise ValueError("Unexpected threshold.")

    FEATURE_NAMES = list(bundle["feature_names"])

    with SCHEMA_PATH.open("r", encoding="utf-8") as f:
        schema = json.load(f)

    if FEATURE_NAMES != schema["feature_names"]:
        raise ValueError("Feature schema mismatch.")

    with np.load(CACHE_PATH, allow_pickle=False) as cache:
        cache_X = cache["X"]
        cache_y = cache["y"]
        cache_ids = cache["image_ids"].astype(str)
        cache_names = cache["feature_names"].astype(str)

    if cache_X.shape != (586, 1900):
        raise ValueError("Unexpected validation cache shape.")

    if list(cache_names) != FEATURE_NAMES:
        raise ValueError("Cached feature schema mismatch.")

    cache_lookup = {
        image_id.lower(): i
        for i, image_id in enumerate(cache_ids)
    }

    if len(cache_lookup) != 586:
        raise ValueError("Duplicate validation cache IDs.")

    valid_rows = read_csv(VALID_MANIFEST)
    cases = read_csv(SMOKE_DIR / "case_predictions.csv")
    mask_rows = read_csv(MASK_MANIFEST)

    if len(valid_rows) != 586 or len(cases) != 4:
        raise ValueError("Unexpected validation case counts.")

    valid_lookup = {r["image_id"].lower(): r for r in valid_rows}
    mask_lookup = {r["image_id"].lower(): r for r in mask_rows}

    output_dir = (
        RF /
        (
            "superpixel_occlusion_validation_smoke_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
    )

    if output_dir.exists():
        raise FileExistsError(output_dir)

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True)

    results = []
    cache_deltas = []

    print("Model SHA-256:", sha256_file(MODEL_PATH))
    print("Model trees:", len(model.estimators_))
    print("Feature count:", model.n_features_in_)
    print("SLIC target segments:", N_SEGMENTS)

    for case_number, case in enumerate(cases, 1):
        image_id = case["image_id"]
        key = image_id.lower()

        if key not in valid_lookup or key not in mask_lookup:
            raise ValueError(f"Missing validation/mask record: {image_id}")

        row = valid_lookup[key]
        mask_row = mask_lookup[key]

        if row["source_path_validation"] != "VERIFIED":
            raise ValueError(f"Unverified image path: {image_id}")

        if row["sha256_validation"] != "VERIFIED":
            raise ValueError(f"Unverified image hash: {image_id}")

        if mask_row["split"] != "valid":
            raise ValueError(f"Mask is not validation data: {image_id}")

        if row["split"] != "valid":
            raise ValueError(f"Unexpected image split: {image_id}")

        if int(row["label"]) != int(case["true_label"]):
            raise ValueError(f"Label mismatch: {image_id}")

        source_path = Path(row["source_image_path"])
        mask_path = MASK_ROOT / mask_row["combined_mask_path"]

        original_bytes = source_path.read_bytes()

        actual_hash = sha256_bytes(original_bytes)

        if actual_hash.lower() != row["sha256"].lower():
            raise ValueError(f"Source image hash mismatch: {image_id}")

        if actual_hash.lower() != mask_row["source_sha256"].lower():
            raise ValueError(f"Mask/source image mismatch: {image_id}")

        if sha256_file(mask_path).lower() != mask_row["combined_mask_sha256"].lower():
            raise ValueError(f"Mask SHA-256 mismatch: {image_id}")

        # Reproduce original features and compare with the cache.
        features = extract_features(original_bytes, image_id)

        cache_index = cache_lookup.get(key)

        if cache_index is None:
            raise ValueError(f"Missing feature cache entry: {image_id}")

        if int(cache_y[cache_index]) != int(row["label"]):
            raise ValueError(f"Cache label mismatch: {image_id}")

        delta = float(
            np.max(
                np.abs(
                    features.astype(np.float64)
                    - cache_X[cache_index].astype(np.float64)
                )
            )
        )

        cache_deltas.append(delta)

        if not np.allclose(
            features,
            cache_X[cache_index],
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError(f"Feature reproduction failed: {image_id}")

        base_probability = predict_probability(model, features)

        if abs(base_probability - float(case["fracture_probability"])) > 1e-6:
            raise ValueError(f"Baseline probability mismatch: {image_id}")

        with Image.open(source_path) as source:
            original = ImageOps.exif_transpose(source).convert("L")
            original.load()

        image = np.asarray(original, dtype=np.uint8)

        with Image.open(mask_path) as mask_image:
            mask = np.asarray(mask_image.convert("L")) > 0

        height, width = image.shape

        if mask.shape != image.shape:
            raise ValueError(f"Image/mask dimension mismatch: {image_id}")

        print(
            f"\nCase {case_number}/4: {image_id} | "
            f"truth={row['label']} | "
            f"probability={base_probability:.5f}"
        )

        # Segment on the original oriented grayscale X-ray.
        segments = slic(
            image.astype(np.float32) / 255.0,
            n_segments=N_SEGMENTS,
            compactness=COMPACTNESS,
            sigma=1.0,
            start_label=0,
            channel_axis=None,
            enforce_connectivity=True,
        )

        segment_ids = np.unique(segments)

        sensitivity = np.zeros(image.shape, dtype=np.float32)
        region_records = []

        # Occlude one adaptive region at a time.
        for segment_id in segment_ids:
            region = segments == segment_id
            region_area = int(region.sum())

            if region_area == 0:
                continue

            altered = image.copy()

            # Replace with the region's own median intensity.
            fill_value = int(np.median(image[region]))
            altered[region] = fill_value

            buffer = io.BytesIO()
            Image.fromarray(altered).save(buffer, format="PNG")

            altered_features = extract_features(
                buffer.getvalue(),
                f"{image_id}_superpixel_{segment_id}",
            )

            altered_probability = predict_probability(
                model,
                altered_features,
            )

            impact = base_probability - altered_probability
            sensitivity[region] = impact

            region_records.append({
                "segment_id": int(segment_id),
                "area": region_area,
                "impact": float(impact),
            })

        if not np.isfinite(sensitivity).all():
            raise ValueError(f"Non-finite sensitivity: {image_id}")

        # Rank only regions whose removal decreases fracture probability.
        supportive = [
            item for item in region_records
            if item["impact"] > 0
        ]

        supportive.sort(
            key=lambda item: item["impact"],
            reverse=True,
        )

        target_area = int(
            np.ceil(TARGET_TOP_AREA_FRACTION * height * width)
        )

        selected_ids = []
        selected_area = 0

        for item in supportive:
            selected_ids.append(item["segment_id"])
            selected_area += item["area"]

            if selected_area >= target_area:
                break

        selected_mask = (
            np.isin(segments, selected_ids)
            if selected_ids
            else np.zeros(image.shape, dtype=bool)
        )

        selected_area = int(selected_mask.sum())
        selected_annotation_pixels = int(
            np.count_nonzero(mask & selected_mask)
        )

        total_annotation_pixels = int(mask.sum())
        annotation_fraction = float(mask.mean())

        if total_annotation_pixels:
            lesion_coverage = (
                selected_annotation_pixels / total_annotation_pixels
            )

            selected_precision = (
                selected_annotation_pixels / selected_area
                if selected_area else 0.0
            )

            enrichment = (
                selected_precision / annotation_fraction
                if annotation_fraction else None
            )

            positive_support_fraction = float(
                np.mean(sensitivity[mask] > 0)
            )

            mean_annotation_impact = float(sensitivity[mask].mean())

            mean_background_impact = float(
                sensitivity[~mask].mean()
            )
        else:
            lesion_coverage = None
            selected_precision = None
            enrichment = None
            positive_support_fraction = None
            mean_annotation_impact = None
            mean_background_impact = float(sensitivity.mean())

        # Save original, mask, signed superpixel map, and overlay.
        limit = max(
            float(np.max(np.abs(sensitivity))),
            1e-8,
        )

        boundaries = find_boundaries(segments, mode="outer")

        fig, axes = plt.subplots(1, 4, figsize=(19, 6))

        axes[0].imshow(image, cmap="gray")
        axes[0].set_title("Original X-ray")

        axes[1].imshow(image, cmap="gray")
        if total_annotation_pixels:
            axes[1].contour(
                mask.astype(np.uint8),
                levels=[0.5],
                colors=["lime"],
                linewidths=0.8,
            )
        axes[1].set_title("Ground-truth fracture annotation")

        heat = axes[2].imshow(
            sensitivity,
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
        )
        axes[2].contour(
            boundaries.astype(np.uint8),
            levels=[0.5],
            colors=["black"],
            linewidths=0.25,
        )
        axes[2].set_title("RF superpixel sensitivity")
        fig.colorbar(heat, ax=axes[2], fraction=0.046)

        axes[3].imshow(image, cmap="gray")
        axes[3].imshow(
            sensitivity,
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
            alpha=0.45,
        )

        if selected_ids:
            axes[3].contour(
                selected_mask.astype(np.uint8),
                levels=[0.5],
                colors=["yellow"],
                linewidths=0.7,
            )

        if total_annotation_pixels:
            axes[3].contour(
                mask.astype(np.uint8),
                levels=[0.5],
                colors=["lime"],
                linewidths=0.8,
            )

        axes[3].set_title("RF map + annotation + top regions")

        for ax in axes:
            ax.axis("off")

        prediction = int(base_probability >= THRESHOLD)

        fig.suptitle(
            f"{image_id} | Truth={int(row['label'])} | "
            f"Prediction={prediction} | "
            f"Fracture probability={base_probability:.4f}",
            fontsize=12,
        )

        fig.tight_layout()

        figure_path = figure_dir / f"{image_id}_superpixel_rf.png"
        fig.savefig(figure_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        np.save(
            figure_dir / f"{image_id}_sensitivity.npy",
            sensitivity,
            allow_pickle=False,
        )

        np.save(
            figure_dir / f"{image_id}_segments.npy",
            segments.astype(np.int32),
            allow_pickle=False,
        )

        result = {
            "image_id": image_id,
            "true_label": int(row["label"]),
            "prediction_at_0_50": prediction,
            "fracture_probability": base_probability,
            "segment_count": int(len(segment_ids)),
            "positive_supporting_segments": len(supportive),
            "top_region_count": len(selected_ids),
            "selected_area_fraction": (
                selected_area / (height * width)
            ),
            "annotation_pixels": total_annotation_pixels,
            "annotation_fraction": annotation_fraction,
            "top_area_lesion_coverage": lesion_coverage,
            "top_area_annotation_precision": selected_precision,
            "top_area_enrichment": enrichment,
            "annotation_pixels_with_positive_sensitivity_fraction": (
                positive_support_fraction
            ),
            "mean_annotation_sensitivity": mean_annotation_impact,
            "mean_background_sensitivity": mean_background_impact,
            "feature_cache_max_absolute_difference": delta,
            "figure_path": str(figure_path),
            "source_sha256": actual_hash,
        }

        results.append(result)

        print("Actual superpixels:", len(segment_ids))
        print("Selected supporting regions:", len(selected_ids))
        print("Selected area fraction:", round(result["selected_area_fraction"], 4))

        if lesion_coverage is not None:
            print("Lesion coverage:", round(lesion_coverage, 4))
            print("Enrichment:", round(enrichment, 4))
            print(
                "Annotation pixels with positive sensitivity:",
                round(positive_support_fraction, 4),
            )
        else:
            print("Negative annotation: PASS")

        print("Figure:", figure_path)

    with (output_dir / "superpixel_comparison_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    model_hash_after = sha256_file(MODEL_PATH)

    if model_hash_after != bundle_hash:
        raise RuntimeError("Model file hash changed unexpectedly.")

    summary = {
        "status": "COMPLETED",
        "experiment": "rf_superpixel_occlusion_validation_smoke_v1",
        "scope": "same_four_validation_smoke_cases",
        "model_sha256": bundle_hash,
        "tree_count": len(model.estimators_),
        "feature_count": model.n_features_in_,
        "threshold": THRESHOLD,
        "slic_target_segments": N_SEGMENTS,
        "compactness": COMPACTNESS,
        "top_supporting_area_fraction": TARGET_TOP_AREA_FRACTION,
        "feature_cache_reproduction_passed": True,
        "maximum_feature_cache_difference": max(cache_deltas),
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "model_retrained": False,
        "model_modified": False,
        "source_data_modified": False,
        "cases": results,
        "interpretation_limits": [
            "This is superpixel occlusion sensitivity, not Grad-CAM.",
            "Sensitivity is model dependence, not clinical fracture probability.",
            "Superpixel annotation overlap is exploratory, not a final localization benchmark.",
            "The four images are a smoke test, not a statistical performance estimate."
        ],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("SUPERPIXEL RF SMOKE TEST COMPLETED")
    print("=" * 70)
    print("Cases:", len(results))
    print("Feature cache reproduction: PASS")
    print("Model modified: NO")
    print("Test data accessed: NO")
    print("Output:", output_dir)
    print("=" * 70)


if __name__ == "__main__":
    bundle_hash = sha256_file(MODEL_PATH)
    main()
