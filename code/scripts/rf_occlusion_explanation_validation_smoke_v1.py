from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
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


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import train_rf_feature_baseline as rf_code


RF_DIR = ROOT / "results" / "experiments" / "random_forest_hog_lbp_glcm_v1"

MODEL_PATH = RF_DIR / "random_forest_model.joblib"
SCHEMA_PATH = RF_DIR / "feature_schema.json"
CACHE_PATH = RF_DIR / "valid_features.npz"
MANIFEST_PATH = ROOT / "data" / "manifests" / "split_v1_valid.csv"

GRID_SIZE = 6
CASES_PER_CLASS = 2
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


def positive_probability(model, vector):
    positive_index = list(model.classes_).index(1)
    matrix = np.asarray(vector, dtype=np.float32).reshape(1, -1)
    probability = float(model.predict_proba(matrix)[0, positive_index])

    if not np.isfinite(probability):
        raise ValueError("Non-finite model probability.")

    return probability


def extract_probability(model, image_bytes, image_id):
    digest = sha256_bytes(image_bytes)

    vector, names = rf_code.extract_features(
        image_bytes,
        digest,
        image_id,
    )

    if list(names) != FEATURE_NAMES:
        raise ValueError(f"Feature schema mismatch: {image_id}")

    if vector.shape != (model.n_features_in_,):
        raise ValueError(f"Feature dimension mismatch: {image_id}")

    return positive_probability(model, vector)


def make_occlusion_map(model, gray_image, image_id, base_probability):
    array = np.asarray(gray_image, dtype=np.uint8)
    height, width = array.shape

    nonzero = array[array > 0]
    fill_value = (
        int(np.median(nonzero))
        if nonzero.size
        else int(np.median(array))
    )

    impact = np.zeros(
        (GRID_SIZE, GRID_SIZE),
        dtype=np.float32,
    )

    for gy in range(GRID_SIZE):
        y0 = round(gy * height / GRID_SIZE)
        y1 = round((gy + 1) * height / GRID_SIZE)

        for gx in range(GRID_SIZE):
            x0 = round(gx * width / GRID_SIZE)
            x1 = round((gx + 1) * width / GRID_SIZE)

            occluded = array.copy()
            occluded[y0:y1, x0:x1] = fill_value

            buffer = io.BytesIO()
            Image.fromarray(occluded, mode="L").save(
                buffer,
                format="PNG",
            )

            altered_bytes = buffer.getvalue()

            altered_probability = extract_probability(
                model,
                altered_bytes,
                f"{image_id}_occlusion_{gy}_{gx}",
            )

            # Positive: removing this region lowers fracture probability.
            # Negative: removing this region raises fracture probability.
            impact[gy, gx] = (
                base_probability - altered_probability
            )

    return impact, fill_value


def save_visualization(
    image,
    impact,
    image_id,
    true_label,
    probability,
    output_path,
):
    width, height = image.size

    impact_image = Image.fromarray(
        impact.astype(np.float32),
        mode="F",
    ).resize(
        (width, height),
        Image.Resampling.BICUBIC,
    )

    full_map = np.asarray(
        impact_image,
        dtype=np.float32,
    )

    limit = max(float(np.max(np.abs(full_map))), 1e-8)
    prediction = int(probability >= THRESHOLD)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original X-ray")

    heat = axes[1].imshow(
        full_map,
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
    )
    axes[1].set_title("RF signed occlusion sensitivity")
    fig.colorbar(heat, ax=axes[1], fraction=0.046)

    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(
        full_map,
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
        alpha=0.45,
    )
    axes[2].set_title("RF sensitivity overlay")

    for ax in axes:
        ax.axis("off")

    label_text = "Fracture" if prediction else "No fracture"
    truth_text = "Fracture" if true_label else "No fracture"

    fig.suptitle(
        f"{image_id} | Truth: {truth_text} | "
        f"Prediction: {label_text} | "
        f"Fracture probability: {probability:.4f}",
        fontsize=12,
    )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    return full_map


def main():
    global FEATURE_NAMES

    required = [
        MODEL_PATH,
        SCHEMA_PATH,
        CACHE_PATH,
        MANIFEST_PATH,
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("=" * 68)
    print("RANDOM FOREST OCCLUSION EXPLANATION")
    print("VALIDATION-ONLY SMOKE TEST")
    print("=" * 68)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]

    if bundle.get("experiment") != "random_forest_hog_lbp_glcm_v1":
        raise ValueError("Unexpected model experiment.")

    if model.n_features_in_ != 1900:
        raise ValueError("Unexpected Random Forest feature count.")

    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected Random Forest classes.")

    FEATURE_NAMES = list(bundle["feature_names"])
    threshold = float(bundle["threshold"])

    if threshold != THRESHOLD:
        raise ValueError(
            f"Stored threshold mismatch: {threshold}"
        )

    with SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)

    if FEATURE_NAMES != schema["feature_names"]:
        raise ValueError("Model and feature schema mismatch.")

    print("Model SHA-256:", sha256_file(MODEL_PATH))
    print("Random Forest trees:", len(model.estimators_))
    print("Feature count:", model.n_features_in_)
    print("Decision threshold:", threshold)

    rows = read_csv(MANIFEST_PATH)

    if len(rows) != 586:
        raise ValueError("Expected 586 validation images.")

    label_counts = Counter(int(row["label"]) for row in rows)

    if label_counts != {0: 483, 1: 103}:
        raise ValueError(f"Unexpected validation labels: {label_counts}")

    ids = [row["image_id"].lower() for row in rows]

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate validation image IDs.")

    with np.load(CACHE_PATH, allow_pickle=False) as cache:
        cache_X = cache["X"]
        cache_y = cache["y"]
        cache_ids = cache["image_ids"].astype(str)
        cache_names = cache["feature_names"].astype(str)

    if cache_X.shape != (586, 1900):
        raise ValueError(f"Unexpected feature-cache shape: {cache_X.shape}")

    if list(cache_names) != FEATURE_NAMES:
        raise ValueError("Validation cache feature schema mismatch.")

    cache_lookup = {
        image_id.lower(): index
        for index, image_id in enumerate(cache_ids)
    }

    if len(cache_lookup) != len(cache_ids):
        raise ValueError("Duplicate IDs in validation feature cache.")

    # Deterministic sample: two negative and two positive images.
    selected = []

    for label in (0, 1):
        candidates = sorted(
            [r for r in rows if int(r["label"]) == label],
            key=lambda r: r["image_id"],
        )
        selected.extend(candidates[:CASES_PER_CLASS])

    if len(selected) != 4:
        raise ValueError("Expected four smoke-test cases.")

    output_dir = (
        RF_DIR
        / (
            "occlusion_explanation_validation_smoke_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
    )

    if output_dir.exists():
        raise FileExistsError(output_dir)

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True)

    case_results = []
    cache_deltas = []

    print("\nSelected validation images:")
    for row in selected:
        print(row["image_id"], "label =", row["label"])

    print("\nRunning feature reproduction and occlusion...")

    for case_number, row in enumerate(selected, 1):
        image_id = row["image_id"]
        true_label = int(row["label"])

        if row["source_path_validation"] != "VERIFIED":
            raise ValueError(f"Unverified source path: {image_id}")

        if row["sha256_validation"] != "VERIFIED":
            raise ValueError(f"Unverified image hash: {image_id}")

        if row["decode_status"] != "PASS":
            raise ValueError(f"Image decode failed: {image_id}")

        if int(row["physical_matches"]) != 1:
            raise ValueError(f"Invalid physical match: {image_id}")

        if int(row["integrity_exception_count"]) != 0:
            raise ValueError(f"Integrity exception: {image_id}")

        source_path = Path(row["source_image_path"])

        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        original_bytes = source_path.read_bytes()
        actual_hash = sha256_bytes(original_bytes)

        if actual_hash.lower() != row["sha256"].lower():
            raise ValueError(f"Source SHA-256 mismatch: {image_id}")

        vector, names = rf_code.extract_features(
            original_bytes,
            row["sha256"],
            image_id,
        )

        if list(names) != FEATURE_NAMES:
            raise ValueError("Feature extraction schema mismatch.")

        cache_index = cache_lookup.get(image_id.lower())

        if cache_index is None:
            raise ValueError(f"Missing cached validation row: {image_id}")

        if int(cache_y[cache_index]) != true_label:
            raise ValueError(f"Cached label mismatch: {image_id}")

        delta = float(
            np.max(
                np.abs(
                    vector.astype(np.float64)
                    - cache_X[cache_index].astype(np.float64)
                )
            )
        )

        cache_deltas.append(delta)

        if not np.allclose(
            vector,
            cache_X[cache_index],
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError(
                f"Feature reproduction failed for {image_id}: {delta}"
            )

        base_probability = positive_probability(model, vector)

        with Image.open(source_path) as source:
            original_image = ImageOps.exif_transpose(
                source
            ).convert("L")
            original_image.load()

        print(
            f"\nCase {case_number}/4: {image_id} | "
            f"truth={true_label} | "
            f"probability={base_probability:.5f}"
        )

        impact, fill_value = make_occlusion_map(
            model,
            original_image,
            image_id,
            base_probability,
        )

        figure_path = figure_dir / f"{image_id}_rf_occlusion.png"

        full_map = save_visualization(
            original_image,
            impact,
            image_id,
            true_label,
            base_probability,
            figure_path,
        )

        np.save(
            figure_dir / f"{image_id}_signed_sensitivity.npy",
            full_map,
            allow_pickle=False,
        )

        prediction = int(base_probability >= THRESHOLD)

        case_results.append({
            "image_id": image_id,
            "true_label": true_label,
            "predicted_label_at_0_50": prediction,
            "fracture_probability": base_probability,
            "classification_correct": prediction == true_label,
            "feature_cache_max_absolute_difference": delta,
            "occlusion_grid": GRID_SIZE,
            "occlusion_count": GRID_SIZE * GRID_SIZE,
            "occlusion_fill_value": fill_value,
            "maximum_positive_region_impact": float(max(0.0, impact.max())),
            "maximum_negative_region_impact": float(min(0.0, impact.min())),
            "figure_path": str(figure_path),
            "source_sha256": actual_hash,
        })

        print("Occlusion regions:", GRID_SIZE * GRID_SIZE)
        print("Figure:", figure_path)

    with (output_dir / "case_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(case_results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(case_results)

    summary = {
        "status": "COMPLETED",
        "experiment": "random_forest_occlusion_explanation_validation_smoke_v1",
        "scope": "split_v1_validation_only",
        "model_path": str(MODEL_PATH),
        "model_sha256": sha256_file(MODEL_PATH),
        "feature_count": 1900,
        "tree_count": len(model.estimators_),
        "threshold": threshold,
        "selected_cases": len(case_results),
        "cases_per_class": CASES_PER_CLASS,
        "occlusion_grid": [GRID_SIZE, GRID_SIZE],
        "occlusions_per_image": GRID_SIZE * GRID_SIZE,
        "feature_cache_reproduction_passed": True,
        "maximum_feature_cache_absolute_difference": max(cache_deltas),
        "all_source_image_hashes_verified": True,
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "model_retrained": False,
        "model_modified": False,
        "original_data_modified": False,
        "interpretation_limitations": [
            "Occlusion sensitivity measures changes in model probability "
            "when regions are replaced by an image-specific median intensity.",
            "The map is a model-sensitivity explanation, not a fracture "
            "segmentation mask or clinical localization guarantee.",
            "The 6x6 grid is a coarse smoke test, not final spatial resolution.",
            "The four selected validation cases are not a performance estimate."
        ],
        "cases": case_results,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("OCCLUSION SMOKE TEST COMPLETED")
    print("=" * 68)
    print("Cases:", len(case_results))
    print("Images per class:", CASES_PER_CLASS)
    print("Occlusion tests per image:", GRID_SIZE * GRID_SIZE)
    print("Feature-cache reproduction: PASS")
    print("Maximum feature difference:", max(cache_deltas))
    print("Test data accessed: NO")
    print("Model modified: NO")
    print("Output:", output_dir)
    print("=" * 68)


if __name__ == "__main__":
    main()
