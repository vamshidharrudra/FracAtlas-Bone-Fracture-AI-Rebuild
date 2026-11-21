from pathlib import Path
from datetime import datetime
import csv
import json
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]

COMPARISON_DIR = (
    ROOT / "results" / "experiments"
    / "random_forest_hog_lbp_glcm_v1"
    / "head_to_head_validation_comparison_20261113_073916"
)

INPUT_CSV = COMPARISON_DIR / "paired_validation_predictions.csv"

OUT_DIR = COMPARISON_DIR / (
    "disagreement_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)

EXPECTED_ROWS = 586
EXPECTED_DISAGREEMENTS = 144


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_binary(value, description):
    result = int(value)
    if result not in (0, 1):
        raise ValueError(f"Invalid binary value for {description}: {value}")
    return result


def main():
    rows = read_rows(INPUT_CSV)

    if len(rows) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows, found {len(rows)}."
        )

    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUT_DIR}")

    seen_ids = set()
    all_cases = []
    disagreements = []

    cross_tab = defaultdict(int)
    correctness_counts = Counter()
    directional_counts = Counter()

    for row in rows:
        image_id = row["image_id"]

        normalized_id = image_id.replace("\\", "/").strip().lower()
        if normalized_id in seen_ids:
            raise ValueError(f"Duplicate image ID: {image_id}")
        seen_ids.add(normalized_id)

        truth = parse_binary(row["true_label"], "true_label")
        grad_pred = parse_binary(
            row["gradnorm_prediction"], "gradnorm_prediction"
        )
        rf_pred = parse_binary(
            row["rf_prediction_at_oof_threshold"], "rf_prediction"
        )

        grad_prob = float(row["gradnorm_probability"])
        rf_prob = float(row["rf_probability"])

        if not (0.0 <= grad_prob <= 1.0):
            raise ValueError(f"Invalid GradNorm probability: {image_id}")
        if not (0.0 <= rf_prob <= 1.0):
            raise ValueError(f"Invalid RF probability: {image_id}")

        disagreement = grad_pred != rf_pred

        grad_correct = grad_pred == truth
        rf_correct = rf_pred == truth

        if disagreement:
            if grad_correct and rf_correct:
                raise RuntimeError("Both models cannot be correct on a disagreement.")
            if not grad_correct and not rf_correct:
                raise RuntimeError("Both models cannot be wrong on a binary disagreement.")

            if grad_correct:
                which_correct = "GradNorm"
                category = "GradNorm correct; RF incorrect"
                correctness_counts["GradNorm correct; RF incorrect"] += 1
            else:
                which_correct = "RF"
                category = "RF correct; GradNorm incorrect"
                correctness_counts["RF correct; GradNorm incorrect"] += 1

            if grad_pred == 1 and rf_pred == 0:
                direction = "GradNorm positive; RF negative"
            else:
                direction = "GradNorm negative; RF positive"

            directional_counts[direction] += 1

        else:
            which_correct = "Both" if grad_correct else "Neither"
            category = (
                "Agreement; both correct"
                if grad_correct
                else "Agreement; both incorrect"
            )
            correctness_counts[category] += 1
            direction = "Agreement"

        cross_tab[(truth, grad_pred, rf_pred)] += 1

        case = {
            "image_id": image_id,
            "true_label": truth,
            "gradnorm_probability": grad_prob,
            "gradnorm_prediction": grad_pred,
            "gradnorm_correct": grad_correct,
            "rf_probability": rf_prob,
            "rf_prediction": rf_pred,
            "rf_correct": rf_correct,
            "prediction_disagreement": disagreement,
            "prediction_direction": direction,
            "which_model_was_correct": which_correct,
            "case_category": category,
        }

        all_cases.append(case)

        if disagreement:
            disagreements.append(case)

    if len(disagreements) != EXPECTED_DISAGREEMENTS:
        raise ValueError(
            f"Expected {EXPECTED_DISAGREEMENTS} disagreements, "
            f"found {len(disagreements)}."
        )

    # Check that every disagreement has exactly one correct model.
    for case in disagreements:
        if case["gradnorm_correct"] == case["rf_correct"]:
            raise RuntimeError("Disagreement correctness check failed.")

    OUT_DIR.mkdir(parents=True)

    fields = list(all_cases[0].keys())

    def write_csv(path, data):
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)

    # Full 586-row audit.
    write_csv(OUT_DIR / "all_586_case_comparison.csv", all_cases)

    # All 144 prediction disagreements.
    disagreements.sort(
        key=lambda row: (
            row["case_category"],
            row["true_label"],
            row["image_id"],
        )
    )
    write_csv(
        OUT_DIR / "all_144_disagreement_cases.csv",
        disagreements,
    )

    # Cases where GradNorm is correct and RF is wrong.
    grad_advantage = [
        row for row in disagreements
        if row["which_model_was_correct"] == "GradNorm"
    ]
    write_csv(
        OUT_DIR / "gradnorm_correct_rf_wrong.csv",
        grad_advantage,
    )

    # Cases where RF is correct and GradNorm is wrong.
    rf_advantage = [
        row for row in disagreements
        if row["which_model_was_correct"] == "RF"
    ]
    write_csv(
        OUT_DIR / "rf_correct_gradnorm_wrong.csv",
        rf_advantage,
    )

    # Directional breakdown by true class.
    breakdown = []
    for truth in (0, 1):
        for grad_pred in (0, 1):
            for rf_pred in (0, 1):
                count = cross_tab[(truth, grad_pred, rf_pred)]
                if count:
                    breakdown.append({
                        "true_label": truth,
                        "gradnorm_prediction": grad_pred,
                        "rf_prediction": rf_pred,
                        "count": count,
                    })

    with (OUT_DIR / "prediction_cross_tabulation.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "true_label",
                "gradnorm_prediction",
                "rf_prediction",
                "count",
            ],
        )
        writer.writeheader()
        writer.writerows(breakdown)

    summary = {
        "analysis": "gradnorm_rf_validation_disagreement_audit",
        "scope": "validation_only",
        "total_validation_cases": len(all_cases),
        "total_disagreements": len(disagreements),
        "agreement_count": len(all_cases) - len(disagreements),
        "gradnorm_correct_rf_wrong": len(grad_advantage),
        "rf_correct_gradnorm_wrong": len(rf_advantage),
        "agreement_both_correct": correctness_counts[
            "Agreement; both correct"
        ],
        "agreement_both_incorrect": correctness_counts[
            "Agreement; both incorrect"
        ],
        "disagreement_directions": dict(directional_counts),
        "cross_tabulation": breakdown,
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "models_retrained": False,
        "models_modified": False,
        "source_images_opened": False,
    }

    (OUT_DIR / "disagreement_audit_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("=" * 68)
    print("GRADNORM vs RF — DISAGREEMENT AUDIT")
    print("=" * 68)
    print("Validation cases:", len(all_cases))
    print("Agreements:", len(all_cases) - len(disagreements))
    print("Disagreements:", len(disagreements))

    print("\n--- Who was correct on disagreements? ---")
    print("GradNorm correct; RF wrong:", len(grad_advantage))
    print("RF correct; GradNorm wrong:", len(rf_advantage))

    print("\n--- Agreement correctness ---")
    print(
        "Both correct:",
        correctness_counts["Agreement; both correct"],
    )
    print(
        "Both incorrect:",
        correctness_counts["Agreement; both incorrect"],
    )

    print("\n--- Prediction directions ---")
    for direction, count in directional_counts.items():
        print(f"{direction}: {count}")

    print("\n--- Disagreement breakdown by true class ---")
    for item in breakdown:
        if item["gradnorm_prediction"] != item["rf_prediction"]:
            truth_text = (
                "Fractured" if item["true_label"] == 1
                else "Non-fractured"
            )
            print(
                f"True={truth_text}, "
                f"GradNorm={item['gradnorm_prediction']}, "
                f"RF={item['rf_prediction']}: {item['count']}"
            )

    print("\nOutput directory:", OUT_DIR)
    print("Test data used: NO")
    print("Source images opened: NO")
    print("Models retrained: NO")
    print("=" * 68)


if __name__ == "__main__":
    main()
