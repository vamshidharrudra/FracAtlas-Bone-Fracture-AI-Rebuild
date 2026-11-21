from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import PIL
import sklearn
import skimage
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from skimage.feature import (
    graycomatrix,
    graycoprops,
    hog,
    local_binary_pattern,
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
)

from joblib import Parallel, delayed


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

# Expected location: project_root/code/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config.settings import resolve_dataset_path

MANIFEST_DIR = PROJECT_ROOT / "data" / "portable" / "manifests"

TRAIN_CSV = MANIFEST_DIR / "split_v1_train.csv"
VALID_CSV = MANIFEST_DIR / "split_v1_valid.csv"

RUN_NAME = "random_forest_hog_lbp_glcm_v1"

RUN_DIR = (
    PROJECT_ROOT
    / "results"
    / "experiments"
    / RUN_NAME
)

SEED = 42

IMAGE_SIZE = 192
TEXTURE_SIZE = 128

LBP_POINTS = 8
LBP_RADIUS = 1

GLCM_LEVELS = 16

GLCM_DISTANCES = (1, 2, 4)

GLCM_ANGLES = (
    0.0,
    np.pi / 4,
    np.pi / 2,
    3 * np.pi / 4,
)

THRESHOLD = 0.50

WORKERS = min(
    8,
    max(1, os.cpu_count() or 1),
)


# ============================================================
# 2. EXPECTED DATASET COUNTS
# ============================================================

EXPECTED = {
    "train": {
        0: 2252,
        1: 478,
    },
    "valid": {
        0: 483,
        1: 103,
    },
}


REQUIRED_COLUMNS = {
    "image_id",
    "label",
    "source_image_path",
    "sha256",
    "sha256_validation",
    "source_path_validation",
    "decode_status",
    "physical_matches",
    "integrity_exception_count",
}


# ============================================================
# 3. RANDOM FOREST CONFIGURATION
# ============================================================

RF_PARAMETERS = {
    "n_estimators": 500,
    "criterion": "gini",
    "max_features": "sqrt",
    "min_samples_leaf": 2,
    "class_weight": "balanced_subsample",
    "bootstrap": True,
    "random_state": SEED,
    "n_jobs": WORKERS,
}


# ============================================================
# 4. GENERAL UTILITIES
# ============================================================

def sha256_bytes(data: bytes) -> str:

    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def write_json(
    path: Path,
    data: dict[str, Any],
) -> None:

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


# ============================================================
# 5. MANIFEST VALIDATION
# ============================================================

def load_manifest(
    path: Path,
    split: str,
) -> list[dict[str, str]]:

    if not path.is_file():

        raise FileNotFoundError(
            f"Missing {split} manifest: {path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        reader = csv.DictReader(handle)

        columns = set(
            reader.fieldnames or []
        )

        missing = REQUIRED_COLUMNS - columns

        if missing:

            raise ValueError(
                f"{split} manifest missing columns: "
                f"{sorted(missing)}"
            )

        rows = list(reader)

    expected_total = sum(
        EXPECTED[split].values()
    )

    if len(rows) != expected_total:

        raise ValueError(
            f"{split}: expected {expected_total} rows, "
            f"got {len(rows)}"
        )

    ids = set()
    paths = set()
    hashes = set()

    counts = {
        0: 0,
        1: 0,
    }

    for line, row in enumerate(rows, start=2):

        image_id = str(
            row["image_id"]
        ).strip()

        key = image_id.replace(
            "\\",
            "/",
        ).lower()

        if not image_id or key in ids:

            raise ValueError(
                f"{split} row {line}: "
                f"empty or duplicate image_id {image_id!r}"
            )

        ids.add(key)

        try:

            label = int(
                row["label"]
            )

        except (TypeError, ValueError) as error:

            raise ValueError(
                f"{split} row {line}: invalid label for {image_id}"
            ) from error

        if label not in (0, 1):

            raise ValueError(
                f"{split}: label must be 0 or 1 for {image_id}"
            )

        counts[label] += 1

        image_path = resolve_dataset_path(str(row["source_image_path"]).strip())


        path_key = str(
            image_path.resolve()
        ).casefold()

        if path_key in paths:

            raise ValueError(
                f"{split}: duplicate image path for {image_id}"
            )

        paths.add(path_key)

        digest = str(
            row["sha256"]
        ).strip().lower()

        if len(digest) != 64:

            raise ValueError(
                f"{split}: invalid SHA-256 for {image_id}"
            )

        try:

            int(digest, 16)

        except ValueError as error:

            raise ValueError(
                f"{split}: invalid SHA-256 characters for {image_id}"
            ) from error

        if digest in hashes:

            raise ValueError(
                f"{split}: duplicate content hash for {image_id}"
            )

        hashes.add(digest)

        checks = {
            "sha256_validation": "VERIFIED",
            "source_path_validation": "VERIFIED",
            "decode_status": "PASS",
            "physical_matches": "1",
            "integrity_exception_count": "0",
        }

        for field, wanted in checks.items():

            if str(row[field]).strip().upper() != wanted:

                raise ValueError(
                    f"{split}: {field}={row[field]!r} "
                    f"for {image_id}; expected {wanted}"
                )

    if counts != EXPECTED[split]:

        raise ValueError(
            f"{split} class counts mismatch: "
            f"expected {EXPECTED[split]}, got {counts}"
        )

    print(
        f"{split}: {len(rows)} images | "
        f"negative={counts[0]} | "
        f"positive={counts[1]}"
    )

    return rows


def check_split_separation(
    train: list[dict[str, str]],
    valid: list[dict[str, str]],
) -> None:

    def values(rows, field, as_path=False):

        result = set()

        for row in rows:

            value = str(
                row[field]
            ).strip()

            if as_path:

                value = str(resolve_dataset_path(value)).casefold()

            else:

                value = value.replace(
                    "\\",
                    "/",
                ).lower()

            result.add(value)

        return result

    comparisons = [
        (
            "image_id",
            values(train, "image_id"),
            values(valid, "image_id"),
        ),
        (
            "source_image_path",
            values(train, "source_image_path", True),
            values(valid, "source_image_path", True),
        ),
        (
            "sha256",
            values(train, "sha256"),
            values(valid, "sha256"),
        ),
    ]

    for name, left, right in comparisons:

        overlap = left & right

        if overlap:

            raise ValueError(
                f"Train/validation overlap in {name}: {len(overlap)}"
            )

    print(
        "Train/validation ID, file-path and SHA-256 separation: PASS"
    )

    print(
        "Test manifest: NOT OPENED"
    )


# ============================================================
# 6. IMAGE PREPROCESSING
# ============================================================

def letterbox(
    image: Image.Image,
    size: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:

    image = image.convert("L")

    width, height = image.size

    if width <= 0 or height <= 0:

        raise ValueError(
            "Invalid image dimensions"
        )

    scale = min(
        size / width,
        size / height,
    )

    new_width = max(
        1,
        min(size, round(width * scale)),
    )

    new_height = max(
        1,
        min(size, round(height * scale)),
    )

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )

    canvas = Image.new(
        "L",
        (size, size),
        0,
    )

    left = (size - new_width) // 2
    top = (size - new_height) // 2

    canvas.paste(
        resized,
        (left, top),
    )

    return (
        np.asarray(canvas, dtype=np.uint8),
        (
            left,
            top,
            left + new_width,
            top + new_height,
        ),
    )


def safe_entropy(
    image: np.ndarray,
) -> float:

    counts = np.bincount(
        image.reshape(-1),
        minlength=256,
    ).astype(np.float64)

    probabilities = (
        counts[counts > 0] / counts.sum()
    )

    return float(
        -(probabilities * np.log2(probabilities)).sum()
    )


# ============================================================
# 7. FEATURE EXTRACTION
# ============================================================

def extract_features(
    image_bytes: bytes,
    expected_hash: str,
    image_id: str,
):

    # Verify the actual image file against its manifest hash.
    if sha256_bytes(image_bytes).lower() != expected_hash.lower():

        raise ValueError(
            f"Source image SHA-256 mismatch: {image_id}"
        )

    try:

        with Image.open(
            io.BytesIO(image_bytes)
        ) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("L")

            image.load()

    except Exception as error:

        raise RuntimeError(
            f"Image decode failed for {image_id}: {error}"
        ) from error

    square, (
        x0,
        y0,
        x1,
        y1,
    ) = letterbox(
        image,
        IMAGE_SIZE,
    )

    content = square[y0:y1, x0:x1]

    if content.size == 0:

        raise ValueError(
            f"Empty image content: {image_id}"
        )

    # Fixed-size HOG input.
    hog_image = np.asarray(
        Image.fromarray(square).resize(
            (
                TEXTURE_SIZE,
                TEXTURE_SIZE,
            ),
            Image.Resampling.BILINEAR,
        ),
        dtype=np.uint8,
    )

    # Texture input excludes the black letterbox padding.
    texture = np.asarray(
        Image.fromarray(content).resize(
            (
                TEXTURE_SIZE,
                TEXTURE_SIZE,
            ),
            Image.Resampling.BILINEAR,
        ),
        dtype=np.uint8,
    )

    names = []
    values = []

    def scalar(name, value):

        value = float(value)

        if not np.isfinite(value):
            value = 0.0

        names.append(name)
        values.append(value)

    def vector(prefix, array):

        for i, value in enumerate(
            np.asarray(array).reshape(-1)
        ):

            scalar(
                f"{prefix}_{i:04d}",
                float(value),
            )

    # --------------------------------------------------------
    # A. HOG
    # --------------------------------------------------------

    hog_features = hog(
        hog_image.astype(np.float32) / 255.0,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    vector(
        "hog",
        hog_features,
    )

    # --------------------------------------------------------
    # B. LBP
    # --------------------------------------------------------

    lbp = local_binary_pattern(
        texture,
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method="uniform",
    )

    lbp_hist, _ = np.histogram(
        lbp,
        bins=np.arange(
            0,
            LBP_POINTS + 3,
        ),
    )

    lbp_hist = lbp_hist.astype(np.float64)

    lbp_hist /= max(
        lbp_hist.sum(),
        1.0,
    )

    vector(
        "lbp_uniform",
        lbp_hist,
    )

    # --------------------------------------------------------
    # C. GLCM
    # --------------------------------------------------------

    quantized = (
        texture.astype(np.uint16)
        * GLCM_LEVELS
        // 256
    ).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=list(GLCM_DISTANCES),
        angles=list(GLCM_ANGLES),
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )

    for prop in (
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM",
    ):

        matrix = graycoprops(
            glcm,
            prop,
        ).astype(np.float64)

        scalar(
            f"glcm_{prop}_mean",
            matrix.mean(),
        )

        scalar(
            f"glcm_{prop}_std",
            matrix.std(),
        )

        for i, distance in enumerate(GLCM_DISTANCES):

            scalar(
                f"glcm_{prop}_d{distance}_mean",
                matrix[i, :].mean(),
            )

    # --------------------------------------------------------
    # D. GLOBAL PIXEL INTENSITY STATISTICS
    # --------------------------------------------------------

    raw = content.astype(np.float32) / 255.0

    for name, value in (
        ("pixel_mean", raw.mean()),
        ("pixel_std", raw.std()),
        ("pixel_min", raw.min()),
        ("pixel_max", raw.max()),
        ("pixel_median", np.median(raw)),
        ("pixel_p05", np.percentile(raw, 5)),
        ("pixel_p25", np.percentile(raw, 25)),
        ("pixel_p75", np.percentile(raw, 75)),
        ("pixel_p95", np.percentile(raw, 95)),
        ("pixel_entropy", safe_entropy(content)),
    ):

        scalar(
            name,
            value,
        )

    hist, _ = np.histogram(
        content,
        bins=32,
        range=(0, 256),
    )

    hist = hist.astype(np.float64)

    hist /= max(
        float(hist.sum()),
        1.0,
    )

    vector(
        "pixel_hist32",
        hist,
    )

    # --------------------------------------------------------
    # E. FOUR-QUADRANT REGIONAL PIXEL STATISTICS
    # --------------------------------------------------------

    hmid = max(
        1,
        content.shape[0] // 2,
    )

    wmid = max(
        1,
        content.shape[1] // 2,
    )

    quadrants = [
        (
            "top_left",
            content[:hmid, :wmid],
        ),
        (
            "top_right",
            content[:hmid, wmid:],
        ),
        (
            "bottom_left",
            content[hmid:, :wmid],
        ),
        (
            "bottom_right",
            content[hmid:, wmid:],
        ),
    ]

    for qname, q in quadrants:

        if q.size == 0:
            q = content

        qf = q.astype(np.float32) / 255.0

        scalar(
            f"{qname}_mean",
            qf.mean(),
        )

        scalar(
            f"{qname}_std",
            qf.std(),
        )

        scalar(
            f"{qname}_p10",
            np.percentile(qf, 10),
        )

        scalar(
            f"{qname}_p90",
            np.percentile(qf, 90),
        )

        qhist, _ = np.histogram(
            q,
            bins=8,
            range=(0, 256),
        )

        qhist = qhist.astype(np.float64)

        qhist /= max(
            float(qhist.sum()),
            1.0,
        )

        vector(
            f"{qname}_hist8",
            qhist,
        )

    # --------------------------------------------------------
    # F. GRADIENT MAGNITUDE STATISTICS
    # --------------------------------------------------------

    texture_float = (
        texture.astype(np.float32) / 255.0
    )

    gy, gx = np.gradient(
        texture_float
    )

    magnitude = np.sqrt(
        gx * gx + gy * gy
    )

    scalar("gradient_mean", magnitude.mean())
    scalar("gradient_std", magnitude.std())

    scalar(
        "gradient_p50",
        np.percentile(magnitude, 50),
    )

    scalar(
        "gradient_p90",
        np.percentile(magnitude, 90),
    )

    scalar(
        "gradient_p99",
        np.percentile(magnitude, 99),
    )

    scalar(
        "gradient_fraction_gt_005",
        np.mean(magnitude > 0.05),
    )

    feature_vector = np.asarray(
        values,
        dtype=np.float32,
    )

    if not np.isfinite(feature_vector).all():

        raise ValueError(
            f"Non-finite feature vector for {image_id}"
        )

    return feature_vector, names


# ============================================================
# 8. EXTRACT TRAIN AND VALIDATION FEATURES
# ============================================================

def extract_split(
    rows: list[dict[str, str]],
    split: str,
):

    def process(row):

        path = resolve_dataset_path(row["source_image_path"])

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing {split} image: {path}"
            )

        vector, names = extract_features(
            path.read_bytes(),
            row["sha256"],
            row["image_id"],
        )

        return (
            row["image_id"],
            int(row["label"]),
            vector,
            names,
        )

    print(
        f"\nExtracting {split} features "
        f"from {len(rows)} images..."
    )

    records = Parallel(
        n_jobs=WORKERS,
        prefer="threads",
        verbose=10,
        batch_size=8,
    )(
        delayed(process)(row)
        for row in rows
    )

    ids = [
        r[0] for r in records
    ]

    y = np.asarray(
        [r[1] for r in records],
        dtype=np.int64,
    )

    names = records[0][3]

    for record in records:

        if (
            record[3] != names
            or record[2].shape[0] != len(names)
        ):

            raise RuntimeError(
                f"Inconsistent feature schema in {split}"
            )

    X = np.vstack(
        [r[2] for r in records]
    ).astype(
        np.float32,
        copy=False,
    )

    if not np.isfinite(X).all():

        raise RuntimeError(
            f"Non-finite feature matrix in {split}"
        )

    print(
        f"{split}: X={X.shape}, y={y.shape}"
    )

    return X, y, ids, names


# ============================================================
# 9. VALIDATION METRICS
# ============================================================

def validation_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
) -> dict[str, Any]:

    prediction = (
        probability >= THRESHOLD
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        prediction,
        labels=[0, 1],
    ).ravel()

    return {
        "n": int(len(y_true)),
        "positive": int((y_true == 1).sum()),
        "negative": int((y_true == 0).sum()),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probability,
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                probability,
            )
        ),

        "accuracy_at_0_50": float(
            accuracy_score(
                y_true,
                prediction,
            )
        ),

        "balanced_accuracy_at_0_50": float(
            balanced_accuracy_score(
                y_true,
                prediction,
            )
        ),

        "precision_at_0_50": float(
            precision_score(
                y_true,
                prediction,
                zero_division=0,
            )
        ),

        "sensitivity_at_0_50": float(
            recall_score(
                y_true,
                prediction,
                zero_division=0,
            )
        ),

        "specificity_at_0_50": (
            float(tn / (tn + fp))
            if tn + fp else None
        ),

        "f1_at_0_50": float(
            f1_score(
                y_true,
                prediction,
                zero_division=0,
            )
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "threshold": THRESHOLD,
        "threshold_tuned_on_validation": False,
    }


# ============================================================
# 10. MAIN EXPERIMENT
# ============================================================

def main() -> None:

    started = time.perf_counter()

    print("=" * 72)
    print("FRACATLAS RANDOM FOREST FEATURE-ENGINEERING BASELINE V1")
    print("=" * 72)

    if RUN_DIR.exists():

        raise FileExistsError(
            f"Refusing to overwrite existing experiment: {RUN_DIR}. "
            "Change RUN_NAME for a separate run."
        )

    # Read only the authorized development manifests.
    train_rows = load_manifest(
        TRAIN_CSV,
        "train",
    )

    valid_rows = load_manifest(
        VALID_CSV,
        "valid",
    )

    check_split_separation(
        train_rows,
        valid_rows,
    )

    # Never overwrite any existing model or prior experiment.
    RUN_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    # --------------------------------------------------------
    # FEATURE EXTRACTION
    # --------------------------------------------------------

    X_train, y_train, train_ids, feature_names = (
        extract_split(
            train_rows,
            "train",
        )
    )

    X_valid, y_valid, valid_ids, valid_names = (
        extract_split(
            valid_rows,
            "valid",
        )
    )

    if feature_names != valid_names:

        raise RuntimeError(
            "Train/validation feature schema mismatch"
        )

    # Save reproducible feature matrices.
    np.savez_compressed(
        RUN_DIR / "train_features.npz",
        X=X_train,
        y=y_train,
        image_ids=np.asarray(train_ids, dtype=str),
        feature_names=np.asarray(feature_names, dtype=str),
    )

    np.savez_compressed(
        RUN_DIR / "valid_features.npz",
        X=X_valid,
        y=y_valid,
        image_ids=np.asarray(valid_ids, dtype=str),
        feature_names=np.asarray(feature_names, dtype=str),
    )

    feature_groups = {
        "hog": sum(
            n.startswith("hog_") for n in feature_names
        ),

        "lbp": sum(
            n.startswith("lbp_uniform_") for n in feature_names
        ),

        "glcm": sum(
            n.startswith("glcm_") for n in feature_names
        ),

        "pixel_global": sum(
            n.startswith("pixel_") for n in feature_names
        ),

        "pixel_quadrants": sum(
            n.startswith((
                "top_left_",
                "top_right_",
                "bottom_left_",
                "bottom_right_",
            ))
            for n in feature_names
        ),

        "gradient": sum(
            n.startswith("gradient_") for n in feature_names
        ),
    }

    write_json(
        RUN_DIR / "feature_schema.json",
        {
            "feature_count": len(feature_names),
            "groups": feature_groups,
            "feature_names": feature_names,
        },
    )

    # --------------------------------------------------------
    # TRAIN RANDOM FOREST
    # --------------------------------------------------------

    print(
        "\nTraining Random Forest on train split only..."
    )

    model_started = time.perf_counter()

    model = RandomForestClassifier(
        **RF_PARAMETERS
    )

    model.fit(
        X_train,
        y_train,
    )

    training_seconds = (
        time.perf_counter() - model_started
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print(
        "\nEvaluating on validation only..."
    )

    positive_index = list(
        model.classes_
    ).index(1)

    valid_probability = model.predict_proba(
        X_valid
    )[:, positive_index]

    if not np.isfinite(valid_probability).all():

        raise RuntimeError(
            "Non-finite validation probabilities"
        )

    metrics = validation_metrics(
        y_valid,
        valid_probability,
    )

    metrics["training_seconds"] = training_seconds
    metrics["feature_count"] = int(X_train.shape[1])

    write_json(
        RUN_DIR / "validation_metrics.json",
        metrics,
    )

    valid_prediction = (
        valid_probability >= THRESHOLD
    ).astype(np.int64)

    # Save per-image validation predictions.
    with (
        RUN_DIR / "validation_predictions.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        writer = csv.writer(handle)

        writer.writerow([
            "image_id",
            "true_label",
            "fracture_score",
            "predicted_label_at_0_50",
        ])

        writer.writerows([
            [
                image_id,
                int(label),
                f"{float(prob):.10f}",
                int(prediction),
            ]
            for image_id, label, prob, prediction in zip(
                valid_ids,
                y_valid,
                valid_probability,
                valid_prediction,
            )
        ])

    # Save feature importance.
    order = np.argsort(
        model.feature_importances_
    )[::-1]

    with (
        RUN_DIR / "feature_importance.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        writer = csv.writer(handle)

        writer.writerow([
            "rank",
            "feature",
            "importance",
        ])

        writer.writerows([
            [
                rank,
                feature_names[index],
                float(model.feature_importances_[index]),
            ]
            for rank, index in enumerate(order, start=1)
        ])

    # Validation classification report.
    report = classification_report(
        y_valid,
        valid_prediction,
        labels=[0, 1],
        target_names=[
            "Non-fractured",
            "Fractured",
        ],
        output_dict=True,
        zero_division=0,
    )

    write_json(
        RUN_DIR / "validation_classification_report.json",
        report,
    )

    # Validation confusion matrix plot.
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_valid,
        valid_prediction,
        labels=[0, 1],
        display_labels=[
            "Non-fractured",
            "Fractured",
        ],
        cmap="Blues",
        values_format="d",
        ax=ax,
        colorbar=False,
    )

    ax.set_title(
        "Random Forest — validation confusion matrix"
    )

    fig.tight_layout()

    fig.savefig(
        RUN_DIR / "validation_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # SAVE MODEL BUNDLE
    # --------------------------------------------------------

    bundle = {
        "model": model,
        "feature_names": feature_names,
        "threshold": THRESHOLD,
        "experiment": RUN_NAME,
        "feature_config": {
            "image_size": IMAGE_SIZE,
            "texture_size": TEXTURE_SIZE,
            "lbp_points": LBP_POINTS,
            "lbp_radius": LBP_RADIUS,
            "glcm_levels": GLCM_LEVELS,
            "glcm_distances": GLCM_DISTANCES,
            "glcm_angles": GLCM_ANGLES,
        },
    }

    joblib.dump(
        bundle,
        RUN_DIR / "random_forest_model.joblib",
        compress=3,
    )

    # --------------------------------------------------------
    # SAVE EXPERIMENT CONFIGURATION AND SUMMARY
    # --------------------------------------------------------

    config = {
        "experiment": RUN_NAME,
        "status": "COMPLETED",
        "created_utc": datetime.now(timezone.utc).isoformat(),

        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "scikit_image": skimage.__version__,
        "pillow": PIL.__version__,
        "joblib": joblib.__version__,

        "train_manifest": str(TRAIN_CSV),
        "valid_manifest": str(VALID_CSV),

        "train_manifest_sha256": sha256_file(TRAIN_CSV),
        "valid_manifest_sha256": sha256_file(VALID_CSV),

        "train_count": len(train_rows),
        "valid_count": len(valid_rows),

        "train_label_counts": EXPECTED["train"],
        "valid_label_counts": EXPECTED["valid"],

        "feature_groups": feature_groups,
        "feature_count": len(feature_names),

        "random_forest_parameters": RF_PARAMETERS,

        "classification_threshold": THRESHOLD,
        "threshold_tuned_on_validation": False,

        "test_manifest_opened": False,
        "test_images_loaded": False,
        "test_evaluation_performed": False,

        "original_manifests_modified": False,
        "source_images_modified": False,

        "existing_gradnorm_or_deeplab_checkpoints_modified": False,

        "augmentation": "None",
        "scaling": "None; Random Forest is tree-based",

        "method_notes": [
            "Image-level classification; one feature vector per X-ray.",
            "HOG, uniform LBP, GLCM, pixel intensity and quadrant statistics, and gradient statistics.",
            "No segmentation mask or fracture annotation is used as an input feature.",
            "No pixels are treated as independent training examples.",
            "Random Forest is trained on train only; validation is used for reporting.",
            "This model does not produce a fracture localization mask.",
        ],
    }

    write_json(
        RUN_DIR / "experiment_config.json",
        config,
    )

    summary = {
        "experiment": RUN_NAME,
        "status": "COMPLETED",

        "train_images": int(len(y_train)),
        "validation_images": int(len(y_valid)),

        "feature_count": int(X_train.shape[1]),
        "feature_groups": feature_groups,

        "validation_metrics": metrics,

        "training_seconds": training_seconds,
        "total_seconds": time.perf_counter() - started,

        "test_data_used": False,
        "prior_models_modified": False,
        "source_data_modified": False,
    }

    write_json(
        RUN_DIR / "run_summary.json",
        summary,
    )

    # --------------------------------------------------------
    # FINAL TERMINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("RANDOM FOREST FEATURE BASELINE COMPLETED")
    print("=" * 72)

    print(
        f"Feature count: {X_train.shape[1]}"
    )

    print(
        f"Validation AUROC: {metrics['roc_auc']:.4f}"
    )

    print(
        f"Validation AP: {metrics['average_precision']:.4f}"
    )

    print(
        f"Validation sensitivity @ 0.50: "
        f"{metrics['sensitivity_at_0_50']:.4f}"
    )

    print(
        f"Validation specificity @ 0.50: "
        f"{metrics['specificity_at_0_50']:.4f}"
    )

    print(
        f"Validation F1 @ 0.50: "
        f"{metrics['f1_at_0_50']:.4f}"
    )

    print(
        f"Results: {RUN_DIR}"
    )

    print("Test set opened: NO")
    print("Existing checkpoints changed: NO")


if __name__ == "__main__":
    main()