from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import sys

import joblib
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import train_rf_feature_baseline as rf_code

RF = ROOT / "results" / "experiments" / "random_forest_hog_lbp_glcm_v1"
MODEL_PATH = RF / "random_forest_model.joblib"
CACHE_PATH = RF / "valid_features.npz"
SCHEMA_PATH = RF / "feature_schema.json"

VALID_MANIFEST = ROOT / "data" / "manifests" / "split_v1_valid.csv"
MASK_ROOT = ROOT / "data" / "derived" / "localization_masks_v2"
MASK_MANIFEST = MASK_ROOT / "mask_manifest.csv"

SMOKE_DIR = RF / "occlusion_explanation_validation_smoke_20261113_164313"

THRESHOLD = 0.50
EXPECTED_CASES = 4
EXPECTED_FEATURES = 1900


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get_feature_groups(feature_names):
    groups = {
        "HOG": np.array([
            i for i, n in enumerate(feature_names)
            if n.startswith("hog_")
        ], dtype=int),
        "LBP": np.array([
            i for i, n in enumerate(feature_names)
            if n.startswith("lbp_uniform_")
        ], dtype=int),
        "GLCM": np.array([
            i for i, n in enumerate(feature_names)
            if n.startswith("glcm_")
        ], dtype=int),
    }

    used = np.concatenate(list(groups.values()))

    groups["Pixel_and_gradient"] = np.setdiff1d(
        np.arange(len(feature_names)),
        used,
    )

    expected = {
        "HOG": 1764,
        "LBP": 10,
        "GLCM": 30,
        "Pixel_and_gradient": 96,
    }

    actual = {k: len(v) for k, v in groups.items()}

    if actual != expected:
        raise ValueError(f"Feature group mismatch: {actual}")

    return groups


def map_hog_shap_to_cells(hog_values):
    if len(hog_values) != 1764:
        raise ValueError("Unexpected HOG SHAP vector size.")

    # 7x7 HOG blocks, 2x2 cells per block, 9 orientations.
    descriptors = hog_values.reshape(7, 7, 2, 2, 9)

    spatial = np.zeros((8, 8), dtype=np.float64)

    for br in range(7):
        for bc in range(7):
            for cr in range(2):
                for cc in range(2):
                    spatial[br + cr, bc + cc] += (
                        descriptors[br, bc, cr, cc, :].sum()
                    )

    if not np.isclose(
        spatial.sum(),
        hog_values.sum(),
        atol=1e-8,
    ):
        raise ValueError("HOG spatial attribution conservation failed.")

    return spatial


def project_map_to_original(spatial_map, original_image):
    # Recover the exact letterbox content coordinates used by the
    # existing image-level RF feature extractor.
    _, (x0, y0, x1, y1) = rf_code.letterbox(
        original_image,
        rf_code.IMAGE_SIZE,
    )

    # Each HOG cell represents a 24x24 region of the 192x192 input.
    square_map = Image.fromarray(
        spatial_map.astype(np.float32),
        mode="F",
    ).resize(
        (rf_code.IMAGE_SIZE, rf_code.IMAGE_SIZE),
        Image.Resampling.BICUBIC,
    )

    # Remove artificial black padding before projecting to the X-ray.
    content_map = square_map.crop((x0, y0, x1, y1))

    projected = content_map.resize(
        original_image.size,
        Image.Resampling.BICUBIC,
    )

    return np.asarray(projected, dtype=np.float32)


def save_figure(
    original,
    mask,
    spatial_map,
    group_sums,
    image_id,
    true_label,
    prediction,
    probability,
    base_value,
    additivity_error,
    output_path,
):
    image = np.asarray(original, dtype=np.uint8)

    mask_binary = mask > 0

    limit = max(
        float(np.percentile(np.abs(spatial_map), 99)),
        1e-10,
    )

    display_map = np.clip(spatial_map, -limit, limit)

    fig, axes = plt.subplots(2, 3, figsize=(17, 11))

    axes[0, 0].imshow(image, cmap="gray")
    axes[0, 0].set_title("Original X-ray")

    axes[0, 1].imshow(image, cmap="gray")

    if mask_binary.any():
        axes[0, 1].contour(
            mask_binary.astype(np.uint8),
            levels=[0.5],
            colors=["lime"],
            linewidths=0.9,
        )

    axes[0, 1].set_title("Ground-truth fracture annotation")

    heat = axes[0, 2].imshow(
        display_map,
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
    )

    axes[0, 2].set_title("HOG-SHAP spatial attribution")
    fig.colorbar(heat, ax=axes[0, 2], fraction=0.046)

    axes[1, 0].imshow(image, cmap="gray")
    axes[1, 0].imshow(
        display_map,
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
        alpha=0.48,
    )

    if mask_binary.any():
        axes[1, 0].contour(
            mask_binary.astype(np.uint8),
            levels=[0.5],
            colors=["lime"],
            linewidths=0.8,
        )

    axes[1, 0].set_title("Spatial attribution + annotation")

    names = list(group_sums.keys())
    values = [group_sums[name] for name in names]

    colors = [
        "steelblue" if value >= 0 else "indianred"
        for value in values
    ]

    axes[1, 1].barh(names, values, color=colors)
    axes[1, 1].axvline(0, color="black", linewidth=0.8)
    axes[1, 1].set_title("Feature-group SHAP contributions")
    axes[1, 1].set_xlabel("Signed contribution to fracture probability")

    axes[1, 2].axis("off")

    prediction_name = "FRACTURE" if prediction else "NO FRACTURE"
    truth_name = "FRACTURE" if true_label else "NO FRACTURE"

    details = [
        f"Image: {image_id}",
        "",
        f"Actual label: {truth_name}",
        f"RF prediction: {prediction_name}",
        f"Fracture probability: {probability:.6f}",
        f"Decision threshold: {THRESHOLD:.2f}",
        "",
        f"TreeSHAP base probability: {base_value:.6f}",
        f"Additivity error: {additivity_error:.3e}",
        "",
        "Positive contribution:",
        "Pushes prediction toward fracture",
        "",
        "Negative contribution:",
        "Pushes prediction away from fracture",
        "",
        "Spatial map: HOG features only",
        "Other feature groups: separate chart",
    ]

    axes[1, 2].text(
        0.03,
        0.95,
        "\n".join(details),
        va="top",
        fontsize=11,
        family="monospace",
    )

    for ax in axes.flat:
        if ax.axison:
            ax.axis("off")

    fig.suptitle(
        f"Random Forest TreeSHAP Explanation | {image_id}",
        fontsize=14,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    required = [
        MODEL_PATH,
        CACHE_PATH,
        SCHEMA_PATH,
        VALID_MANIFEST,
        MASK_MANIFEST,
        SMOKE_DIR / "case_predictions.csv",
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("=" * 70)
    print("RANDOM FOREST TREESHAP VISUALIZATION")
    print("FOUR-IMAGE VALIDATION SMOKE TEST")
    print("=" * 70)

    model_hash_before = sha256_file(MODEL_PATH)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feature_names = list(bundle["feature_names"])

    if len(feature_names) != EXPECTED_FEATURES:
        raise ValueError("Unexpected model feature count.")

    if len(model.estimators_) != 500:
        raise ValueError("Unexpected tree count.")

    if float(bundle["threshold"]) != THRESHOLD:
        raise ValueError("Model threshold mismatch.")

    groups = get_feature_groups(feature_names)

    with SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)

    if feature_names != schema["feature_names"]:
        raise ValueError("Feature schema mismatch.")

    with np.load(CACHE_PATH, allow_pickle=False) as data:
        X_all = data["X"]
        y_all = data["y"]
        cache_ids = data["image_ids"].astype(str)
        cache_names = data["feature_names"].astype(str)

    if X_all.shape != (586, 1900):
        raise ValueError(f"Unexpected feature cache: {X_all.shape}")

    if list(cache_names) != feature_names:
        raise ValueError("Cached feature schema mismatch.")

    if len(set(x.lower() for x in cache_ids)) != 586:
        raise ValueError("Duplicate validation cache IDs.")

    cache_lookup = {
        image_id.lower(): i
        for i, image_id in enumerate(cache_ids)
    }

    valid_rows = read_csv(VALID_MANIFEST)
    mask_rows = read_csv(MASK_MANIFEST)
    cases = read_csv(SMOKE_DIR / "case_predictions.csv")

    if len(valid_rows) != 586 or len(cases) != EXPECTED_CASES:
        raise ValueError("Unexpected validation manifest or case count.")

    valid_lookup = {
        row["image_id"].lower(): row
        for row in valid_rows
    }

    mask_lookup = {
        row["image_id"].lower(): row
        for row in mask_rows
    }

    selected_features = []
    selected_indices = []

    for case in cases:
        key = case["image_id"].lower()

        if key not in valid_lookup or key not in mask_lookup:
            raise ValueError(f"Missing case record: {case['image_id']}")

        index = cache_lookup.get(key)

        if index is None:
            raise ValueError(f"Missing cached features: {case['image_id']}")

        row = valid_lookup[key]

        if row["split"] != "valid":
            raise ValueError(f"Non-validation image: {case['image_id']}")

        if int(y_all[index]) != int(row["label"]):
            raise ValueError(f"Cached label mismatch: {case['image_id']}")

        if int(case["true_label"]) != int(row["label"]):
            raise ValueError(f"Smoke-test label mismatch: {case['image_id']}")

        selected_features.append(X_all[index])
        selected_indices.append(index)

    X = np.asarray(selected_features, dtype=np.float32)

    positive_index = list(model.classes_).index(1)

    print("Model SHA-256:", model_hash_before)
    print("TreeSHAP version:", shap.__version__)
    print("Images:", len(cases))
    print("Feature groups:", {
        name: len(indices) for name, indices in groups.items()
    })

    # Generate exact TreeSHAP explanations.
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X)

    shap_values_all = np.asarray(explanation.values)
    base_values_all = np.asarray(explanation.base_values)

    if shap_values_all.shape != (4, 1900, 2):
        raise ValueError(
            f"Unexpected SHAP values shape: {shap_values_all.shape}"
        )

    if base_values_all.shape != (4, 2):
        raise ValueError(
            f"Unexpected base values shape: {base_values_all.shape}"
        )

    positive_shap = shap_values_all[:, :, positive_index]
    positive_base = base_values_all[:, positive_index]

    probabilities = model.predict_proba(X)[:, positive_index]

    reconstructed = positive_base + positive_shap.sum(axis=1)
    errors = np.abs(probabilities - reconstructed)

    if not np.isfinite(positive_shap).all():
        raise ValueError("Non-finite SHAP values.")

    if float(errors.max()) > 1e-5:
        raise ValueError("SHAP additivity validation failed.")

    output_dir = (
        RF /
        (
            "treeshap_validation_smoke_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
    )

    if output_dir.exists():
        raise FileExistsError(output_dir)

    figure_dir = output_dir / "figures"
    map_dir = output_dir / "spatial_maps"
    figure_dir.mkdir(parents=True)
    map_dir.mkdir()

    image_results = []
    group_results = []

    print("\nGenerating four individual explanations...")

    for i, case in enumerate(cases):
        image_id = case["image_id"]
        key = image_id.lower()

        row = valid_lookup[key]
        mask_row = mask_lookup[key]

        if mask_row["split"] != "valid":
            raise ValueError(f"Mask split mismatch: {image_id}")

        if row["source_path_validation"] != "VERIFIED":
            raise ValueError(f"Source path not verified: {image_id}")

        if row["sha256_validation"] != "VERIFIED":
            raise ValueError(f"Source hash not verified: {image_id}")

        if row["decode_status"] != "PASS":
            raise ValueError(f"Image decode failed: {image_id}")

        if int(row["physical_matches"]) != 1:
            raise ValueError(f"Invalid physical match: {image_id}")

        if int(row["integrity_exception_count"]) != 0:
            raise ValueError(f"Source integrity exception: {image_id}")

        source_path = Path(row["source_image_path"])
        mask_path = MASK_ROOT / mask_row["combined_mask_path"]

        image_bytes = source_path.read_bytes()
        image_hash = sha256_bytes(image_bytes)

        if image_hash.lower() != row["sha256"].lower():
            raise ValueError(f"Source SHA-256 mismatch: {image_id}")

        if image_hash.lower() != mask_row["source_sha256"].lower():
            raise ValueError(f"Source/mask link mismatch: {image_id}")

        if sha256_file(mask_path).lower() != mask_row["combined_mask_sha256"].lower():
            raise ValueError(f"Mask SHA-256 mismatch: {image_id}")

        # Reproduce original features.
        reproduced, reproduced_names = rf_code.extract_features(
            image_bytes,
            row["sha256"],
            image_id,
        )

        if list(reproduced_names) != feature_names:
            raise ValueError(f"Feature name mismatch: {image_id}")

        cache_index = selected_indices[i]

        cache_delta = float(
            np.max(
                np.abs(
                    reproduced.astype(np.float64)
                    - X_all[cache_index].astype(np.float64)
                )
            )
        )

        if not np.allclose(
            reproduced,
            X_all[cache_index],
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError(f"Feature cache reproduction failed: {image_id}")

        probability = float(probabilities[i])

        if abs(probability - float(case["fracture_probability"])) > 1e-6:
            raise ValueError(f"Probability mismatch: {image_id}")

        with Image.open(source_path) as source:
            original = ImageOps.exif_transpose(source).convert("L")
            original.load()

        with Image.open(mask_path) as mask_image:
            mask = np.asarray(mask_image.convert("L"))

        if mask.shape != (original.height, original.width):
            raise ValueError(f"Mask/image alignment failure: {image_id}")

        hog_shap = positive_shap[i, groups["HOG"]]

        spatial_8 = map_hog_shap_to_cells(hog_shap)

        # Project HOG contributions through the exact letterbox geometry.
        spatial_original = project_map_to_original(
            spatial_8,
            original,
        )

        mask_binary = mask > 0
        true_label = int(row["label"])

        if true_label == 0 and mask_binary.any():
            raise ValueError(f"Negative case has mask foreground: {image_id}")

        if true_label == 1 and not mask_binary.any():
            raise ValueError(f"Positive case lacks annotation: {image_id}")

        group_sums = {
            name: float(positive_shap[i, indices].sum())
            for name, indices in groups.items()
        }

        group_absolute = {
            name: float(np.abs(positive_shap[i, indices]).sum())
            for name, indices in groups.items()
        }

        group_mean_absolute = {
            name: float(np.abs(positive_shap[i, indices]).mean())
            for name, indices in groups.items()
        }

        prediction = int(probability >= THRESHOLD)

        additivity_error = float(errors[i])

        annotation_pixels = int(mask_binary.sum())

        if annotation_pixels:
            mean_inside = float(spatial_original[mask_binary].mean())
            mean_outside = float(spatial_original[~mask_binary].mean())

            positive_inside = float(
                np.mean(spatial_original[mask_binary] > 0)
            )

            positive_outside = float(
                np.mean(spatial_original[~mask_binary] > 0)
            )

            absolute_inside = float(
                np.abs(spatial_original[mask_binary]).mean()
            )

            absolute_outside = float(
                np.abs(spatial_original[~mask_binary]).mean()
            )
        else:
            mean_inside = None
            mean_outside = float(spatial_original.mean())
            positive_inside = None
            positive_outside = float(np.mean(spatial_original > 0))
            absolute_inside = None
            absolute_outside = float(np.abs(spatial_original).mean())

        figure_path = figure_dir / f"{image_id}_treeshap.png"

        save_figure(
            original=original,
            mask=mask,
            spatial_map=spatial_original,
            group_sums=group_sums,
            image_id=image_id,
            true_label=true_label,
            prediction=prediction,
            probability=probability,
            base_value=float(positive_base[i]),
            additivity_error=additivity_error,
            output_path=figure_path,
        )

        np.save(
            map_dir / f"{image_id}_hog_spatial_8x8.npy",
            spatial_8,
            allow_pickle=False,
        )

        np.save(
            map_dir / f"{image_id}_hog_spatial_original.npy",
            spatial_original,
            allow_pickle=False,
        )

        result = {
            "image_id": image_id,
            "true_label": true_label,
            "prediction_at_0_50": prediction,
            "classification_correct": prediction == true_label,
            "fracture_probability": probability,
            "shap_base_probability": float(positive_base[i]),
            "shap_additivity_error": additivity_error,
            "hog_signed_contribution": group_sums["HOG"],
            "lbp_signed_contribution": group_sums["LBP"],
            "glcm_signed_contribution": group_sums["GLCM"],
            "pixel_gradient_signed_contribution": group_sums["Pixel_and_gradient"],
            "hog_absolute_contribution": group_absolute["HOG"],
            "annotation_pixels": annotation_pixels,
            "mean_hog_attribution_inside_annotation": mean_inside,
            "mean_hog_attribution_outside_annotation": mean_outside,
            "positive_hog_fraction_inside_annotation": positive_inside,
            "positive_hog_fraction_outside_annotation": positive_outside,
            "mean_absolute_hog_inside_annotation": absolute_inside,
            "mean_absolute_hog_outside_annotation": absolute_outside,
            "feature_cache_max_absolute_difference": cache_delta,
            "source_sha256": image_hash,
            "mask_sha256": sha256_file(mask_path),
            "figure_path": str(figure_path),
        }

        image_results.append(result)

        for group_name in groups:
            group_results.append({
                "image_id": image_id,
                "group": group_name,
                "feature_count": len(groups[group_name]),
                "signed_shap_sum": group_sums[group_name],
                "absolute_shap_sum": group_absolute[group_name],
                "mean_absolute_shap": group_mean_absolute[group_name],
            })

        print("\n", image_id)
        print("  Truth:", true_label)
        print("  Prediction:", prediction)
        print("  Fracture probability:", round(probability, 6))
        print("  SHAP base:", round(float(positive_base[i]), 6))
        print("  Additivity error:", f"{additivity_error:.3e}")
        print("  HOG contribution:", round(group_sums["HOG"], 6))
        print("  LBP contribution:", round(group_sums["LBP"], 6))
        print("  GLCM contribution:", round(group_sums["GLCM"], 6))
        print("  Pixel/gradient contribution:", round(
            group_sums["Pixel_and_gradient"], 6
        ))
        print("  Feature cache difference:", cache_delta)
        print("  Figure:", figure_path)

    # Preserve numerical SHAP outputs for reproducibility.
    np.savez_compressed(
        output_dir / "treeshap_values.npz",
        image_ids=np.asarray(
            [case["image_id"] for case in cases],
            dtype=str,
        ),
        shap_values=positive_shap,
        base_values=positive_base,
        probabilities=probabilities,
        feature_names=np.asarray(feature_names, dtype=str),
    )

    with (output_dir / "image_explanation_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(image_results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(image_results)

    with (output_dir / "feature_group_contributions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(group_results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(group_results)

    model_hash_after = sha256_file(MODEL_PATH)

    if model_hash_after != model_hash_before:
        raise RuntimeError("Model file changed during explanation.")

    summary = {
        "status": "COMPLETED",
        "experiment": "rf_treeshap_validation_smoke_v1",
        "scope": "four_validation_images",
        "model_sha256": model_hash_before,
        "model_trees": len(model.estimators_),
        "feature_count": model.n_features_in_,
        "shap_version": shap.__version__,
        "threshold": THRESHOLD,
        "cases": len(image_results),
        "feature_groups": {
            name: len(indices) for name, indices in groups.items()
        },
        "maximum_additivity_error": float(errors.max()),
        "maximum_feature_cache_difference": max(
            r["feature_cache_max_absolute_difference"]
            for r in image_results
        ),
        "shap_additivity_passed": True,
        "hog_spatial_conservation_passed": True,
        "letterbox_projection_used": True,
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "model_retrained": False,
        "model_modified": False,
        "source_data_modified": False,
        "interpretation_limits": [
            "HOG-SHAP is a coarse feature attribution, not a fracture segmentation.",
            "HOG blocks overlap and their attribution is aggregated onto an 8x8 cell grid.",
            "LBP, GLCM, pixel and gradient contributions are not assigned artificial pixel locations.",
            "Annotation overlap is exploratory and does not establish clinical localization.",
            "Four cases are a smoke test, not a statistical performance evaluation."
        ],
        "image_results": image_results,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("TREESHAP VISUALIZATION COMPLETED")
    print("=" * 70)
    print("Cases:", len(image_results))
    print("Maximum additivity error:", f"{errors.max():.3e}")
    print("Model modified: NO")
    print("Test data accessed: NO")
    print("Output:", output_dir)
    print("=" * 70)


if __name__ == "__main__":
    main()
