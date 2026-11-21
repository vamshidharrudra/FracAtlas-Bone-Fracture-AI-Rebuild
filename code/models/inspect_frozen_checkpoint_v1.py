
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torchvision.models import mobilenet_v3_small


ROOT = Path(__file__).resolve().parents[2]

SELECTION_FILE = (
    ROOT
    / "results"
    / "validation_analysis"
    / "final_model_selection_v1.json"
)

EXPECTED_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)

OUTPUT = (
    ROOT
    / "results"
    / "architecture_probe"
    / "checkpoint_inspection_v1"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_key(key: str) -> str:
    prefixes = (
        "module.",
        "model.",
        "network.",
        "backbone.",
    )

    changed = True

    while changed:
        changed = False

        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True

    return key


def find_tensor_dictionaries(obj, path="root", depth=0):
    """
    Find nested dictionaries containing tensors.
    No checkpoint values are executed or modified.
    """
    if not isinstance(obj, dict):
        return

    tensor_count = sum(
        torch.is_tensor(value)
        for value in obj.values()
    )

    if tensor_count:
        yield path, obj

    if depth >= 4:
        return

    for key, value in obj.items():
        if isinstance(value, dict):
            yield from find_tensor_dictionaries(
                value,
                f"{path}.{key}",
                depth + 1,
            )


def score_state_dictionary(state_dict, expected_state):
    normalized = {}

    for key, value in state_dict.items():
        if torch.is_tensor(value):
            normalized[normalize_key(str(key))] = value

    feature_targets = {
        key: value
        for key, value in expected_state.items()
        if key.startswith("features.")
    }

    classifier_targets = {
        key: value
        for key, value in expected_state.items()
        if key.startswith("classifier.")
    }

    feature_matches = []
    feature_missing = []
    feature_shape_errors = []

    for key, target in feature_targets.items():
        source = normalized.get(key)

        if source is None:
            feature_missing.append(key)
        elif source.shape != target.shape:
            feature_shape_errors.append({
                "key": key,
                "checkpoint_shape": list(source.shape),
                "model_shape": list(target.shape),
            })
        else:
            feature_matches.append(key)

    classifier_matches = []
    classifier_missing = []
    classifier_shape_errors = []

    for key, target in classifier_targets.items():
        source = normalized.get(key)

        if source is None:
            classifier_missing.append(key)
        elif source.shape != target.shape:
            classifier_shape_errors.append({
                "key": key,
                "checkpoint_shape": list(source.shape),
                "model_shape": list(target.shape),
            })
        else:
            classifier_matches.append(key)

    return {
        "normalized_state": normalized,
        "feature_matches": feature_matches,
        "feature_missing": feature_missing,
        "feature_shape_errors": feature_shape_errors,
        "classifier_matches": classifier_matches,
        "classifier_missing": classifier_missing,
        "classifier_shape_errors": classifier_shape_errors,
    }


def main():
    print("=" * 76)
    print("SAFE FROZEN CHECKPOINT INSPECTION V1")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite:\n{OUTPUT}"
        )

    if not SELECTION_FILE.is_file():
        raise FileNotFoundError(SELECTION_FILE)

    with SELECTION_FILE.open("r", encoding="utf-8") as file:
        selection = json.load(file)

    selected = selection["selected_model"]

    if selected["run_name"] != "mobilenet_frozen_full_v1":
        raise ValueError("Unexpected selected baseline model.")

    checkpoint_path = Path(selected["checkpoint_path"])
    manifest_hash = selected["checkpoint_sha256"].lower()

    if manifest_hash != EXPECTED_SHA256:
        raise ValueError("Frozen checkpoint manifest hash changed.")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    actual_hash = sha256_file(checkpoint_path)

    if actual_hash != EXPECTED_SHA256:
        raise ValueError(
            "Frozen checkpoint SHA-256 mismatch. Loading stopped."
        )

    print("\nCheckpoint file:", checkpoint_path)
    print("SHA-256 verified: YES")

    # --------------------------------------------------------
    # 1. Inspect unsupported globals statically
    # --------------------------------------------------------

    print("\nScanning checkpoint globals...")

    if not hasattr(
        torch.serialization,
        "get_unsafe_globals_in_checkpoint",
    ):
        raise RuntimeError(
            "This PyTorch version does not expose the static "
            "checkpoint-global inspection API."
        )

    unsafe_globals = (
        torch.serialization.get_unsafe_globals_in_checkpoint(
            checkpoint_path
        )
    )

    print("Unsupported globals:", unsafe_globals)

    # Only permit the exact metadata class identified by the
    # previous PyTorch error. Do not allowlist arbitrary globals.
    permitted_name = "torch.torch_version.TorchVersion"

    unexpected = [
        name for name in unsafe_globals
        if name != permitted_name
    ]

    if unexpected:
        result = {
            "status": "BLOCKED_UNEXPECTED_GLOBALS",
            "sha256_verified": True,
            "unsupported_globals": unsafe_globals,
            "unexpected_globals": unexpected,
            "weights_only": True,
            "checkpoint_modified": False,
        }

        OUTPUT.mkdir(parents=True, exist_ok=False)

        with (OUTPUT / "checkpoint_inspection_summary.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(result, file, indent=4)

        print("\nUnexpected globals detected. Loading stopped safely.")
        print(json.dumps(result, indent=2))
        return

    # --------------------------------------------------------
    # 2. Safe load with one explicitly allowlisted metadata type
    # --------------------------------------------------------

    print("\nLoading with weights_only=True...")

    from torch.torch_version import TorchVersion

    with torch.serialization.safe_globals([TorchVersion]):
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

    print("Safe checkpoint load: PASS")
    print("Checkpoint type:", type(checkpoint).__name__)

    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a dictionary checkpoint.")

    print("Top-level keys:", list(checkpoint.keys()))

    top_level_types = {
        str(key): type(value).__name__
        for key, value in checkpoint.items()
    }

    # --------------------------------------------------------
    # 3. Locate model state dictionary
    # --------------------------------------------------------

    model = mobilenet_v3_small(weights=None)
    expected_state = model.state_dict()

    candidates = []

    for path, state_dict in find_tensor_dictionaries(checkpoint):
        score = score_state_dictionary(
            state_dict,
            expected_state,
        )

        candidates.append({
            "path": path,
            "score": score,
        })

    if not candidates:
        raise ValueError("No tensor state dictionary was found.")

    candidates.sort(
        key=lambda item: (
            len(item["score"]["feature_matches"]),
            len(item["score"]["classifier_matches"]),
            "state_dict" in item["path"].lower(),
        ),
        reverse=True,
    )

    best = candidates[0]
    score = best["score"]

    total_features = sum(
        key.startswith("features.")
        for key in expected_state
    )

    total_classifier = sum(
        key.startswith("classifier.")
        for key in expected_state
    )

    feature_match_count = len(score["feature_matches"])
    classifier_match_count = len(score["classifier_matches"])

    encoder_compatible = (
        feature_match_count == total_features
        and not score["feature_missing"]
        and not score["feature_shape_errors"]
    )

    classifier_compatible = (
        classifier_match_count == total_classifier
        and not score["classifier_missing"]
        and not score["classifier_shape_errors"]
    )

    print("\nBest state dictionary:", best["path"])

    print(
        f"Encoder tensors matched: "
        f"{feature_match_count}/{total_features}"
    )

    print(
        f"Classifier tensors matched: "
        f"{classifier_match_count}/{total_classifier}"
    )

    print("Encoder compatible:", encoder_compatible)
    print("Classifier compatible:", classifier_compatible)

    if score["feature_missing"]:
        print(
            "Missing encoder keys:",
            score["feature_missing"][:15],
        )

    if score["feature_shape_errors"]:
        print(
            "Encoder shape mismatches:",
            score["feature_shape_errors"][:10],
        )

    if score["classifier_missing"]:
        print(
            "Missing classifier keys:",
            score["classifier_missing"][:15],
        )

    if score["classifier_shape_errors"]:
        print(
            "Classifier shape mismatches:",
            score["classifier_shape_errors"][:10],
        )

    result = {
        "stage": "33A_checkpoint_inspection",
        "status": "COMPLETED",
        "checkpoint_path": str(checkpoint_path),
        "sha256_verified": True,
        "unsupported_globals": unsafe_globals,
        "allowlisted_global": permitted_name,
        "weights_only": True,
        "state_dictionary_path": best["path"],
        "top_level_keys": list(checkpoint.keys()),
        "top_level_types": top_level_types,
        "total_feature_tensors": total_features,
        "matched_feature_tensors": feature_match_count,
        "missing_feature_keys": score["feature_missing"],
        "feature_shape_errors": score["feature_shape_errors"],
        "encoder_compatible": encoder_compatible,
        "total_classifier_tensors": total_classifier,
        "matched_classifier_tensors": classifier_match_count,
        "missing_classifier_keys": score["classifier_missing"],
        "classifier_shape_errors": score["classifier_shape_errors"],
        "classifier_compatible": classifier_compatible,
        "warm_start_possible": encoder_compatible,
        "checkpoint_modified": False,
        "model_modified": False,
        "training_performed": False,
        "test_data_used": False,
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)

    with (OUTPUT / "checkpoint_inspection_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(result, file, indent=4)

    print("\n" + "=" * 76)
    print("CHECKPOINT INSPECTION COMPLETED")
    print("=" * 76)

    print("Encoder compatibility:", encoder_compatible)
    print("Classifier compatibility:", classifier_compatible)
    print("Warm start possible:", encoder_compatible)

    print("\nOutput:")
    print(OUTPUT)

    print("\nCheckpoint modified: NO")
    print("Training performed: NO")
    print("Test data used: NO")


if __name__ == "__main__":
    main()
