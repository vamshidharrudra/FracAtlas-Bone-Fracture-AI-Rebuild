
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torchvision
from torchvision.models import mobilenet_v3_small


ROOT = Path(__file__).resolve().parents[2]

RUN_DIR = (
    ROOT / "results" / "experiments" / "mobilenet_frozen_full_v1"
)

SELECTION_FILE = (
    ROOT / "results" / "validation_analysis"
    / "final_model_selection_v1.json"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)

OUTPUT = (
    ROOT / "results" / "architecture_probe"
    / "multitask_readiness_v1"
)

INPUT_SIZES = [320, 384, 448]
CPU_THREADS = 8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return None, "Checkpoint is not a dictionary"

    candidates = [
        "model_state_dict",
        "state_dict",
        "model",
        "network",
        "weights",
    ]

    for name in candidates:
        value = checkpoint.get(name)

        if isinstance(value, dict):
            if any(torch.is_tensor(v) for v in value.values()):
                return value, name

    if checkpoint and all(
        torch.is_tensor(value) for value in checkpoint.values()
    ):
        return checkpoint, "raw_state_dict"

    return None, "No tensor state dictionary found"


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


def inspect_checkpoint(model):
    result = {
        "file_found": False,
        "sha256_verified": False,
        "state_dict_found": False,
        "state_dict_container": None,
        "feature_tensor_matches": 0,
        "total_feature_tensors": len([
            key for key in model.state_dict()
            if key.startswith("features.")
        ]),
        "feature_match_fraction": 0.0,
        "warm_start_compatible": False,
    }

    if not RUN_DIR.is_dir():
        result["error"] = f"Run directory missing: {RUN_DIR}"
        return result

    candidate_files = [
        path for path in RUN_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".pt", ".pth", ".ckpt", ".bin"}
    ]

    checkpoint_path = None

    for path in candidate_files:
        if sha256_file(path) == EXPECTED_CHECKPOINT_SHA256:
            checkpoint_path = path
            break

    if checkpoint_path is None:
        result["error"] = (
            "Checkpoint with the frozen SHA-256 was not found."
        )
        result["candidate_files"] = [
            str(path.relative_to(ROOT))
            for path in candidate_files
        ]
        return result

    result["file_found"] = True
    result["sha256_verified"] = True
    result["checkpoint_path"] = str(checkpoint_path)

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        result["error"] = (
            f"Safe checkpoint inspection failed: {exc}"
        )
        return result

    state_dict, container = extract_state_dict(checkpoint)

    if state_dict is None:
        result["error"] = container
        return result

    result["state_dict_found"] = True
    result["state_dict_container"] = container
    result["checkpoint_top_level_keys"] = (
        list(checkpoint.keys())
        if isinstance(checkpoint, dict)
        else []
    )

    result["sample_checkpoint_keys"] = [
        str(key) for key in list(state_dict.keys())[:12]
    ]

    expected_state = model.state_dict()
    normalized_state = {
        normalize_key(str(key)): value
        for key, value in state_dict.items()
        if torch.is_tensor(value)
    }

    matches = 0

    for key, target_tensor in expected_state.items():
        if not key.startswith("features."):
            continue

        source_tensor = normalized_state.get(key)

        if source_tensor is not None:
            if source_tensor.shape == target_tensor.shape:
                matches += 1

    total = result["total_feature_tensors"]

    result["feature_tensor_matches"] = matches
    result["feature_match_fraction"] = (
        round(matches / total, 6) if total else 0.0
    )

    result["warm_start_compatible"] = (
        matches == total and total > 0
    )

    return result


def feature_shape_probe(model, input_size):
    x = torch.zeros(1, 3, input_size, input_size)

    shapes = []

    with torch.inference_mode():
        for index, layer in enumerate(model.features):
            x = layer(x)

            _, channels, height, width = x.shape

            stride = input_size // height

            shapes.append({
                "layer_index": index,
                "channels": int(channels),
                "height": int(height),
                "width": int(width),
                "nominal_stride": int(stride),
            })

    return shapes


def benchmark_forward(model, input_size):
    x = torch.zeros(1, 3, input_size, input_size)

    with torch.inference_mode():
        model(x)

        timings = []

        for _ in range(4):
            start = time.perf_counter()
            model(x)
            timings.append(time.perf_counter() - start)

    return round(
        1000 * sorted(timings)[len(timings) // 2],
        2,
    )


def main():
    print("=" * 76)
    print("FRACATLAS MULTI-TASK ARCHITECTURE READINESS PROBE")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output exists; refusing to overwrite:\n{OUTPUT}"
        )

    torch.set_num_threads(CPU_THREADS)

    print("\nEnvironment:")
    print("PyTorch:", torch.__version__)
    print("TorchVision:", torchvision.__version__)
    print("Device: CPU")
    print("CPU threads:", torch.get_num_threads())

    if SELECTION_FILE.is_file():
        with SELECTION_FILE.open("r", encoding="utf-8") as file:
            selection = json.load(file)
    else:
        selection = None

    print("\nFrozen classifier selection:")
    print(
        json.dumps(selection, indent=2)
        if selection is not None
        else "Selection file not found"
    )

    print("\nInitializing MobileNetV3-Small without downloading weights...")

    model = mobilenet_v3_small(weights=None)
    model.eval()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    feature_parameters = sum(
        parameter.numel()
        for parameter in model.features.parameters()
    )

    print("Total parameters:", f"{total_parameters:,}")
    print("Encoder parameters:", f"{feature_parameters:,}")

    print("\nChecking frozen checkpoint compatibility...")

    checkpoint_info = inspect_checkpoint(model)

    print(json.dumps(checkpoint_info, indent=2))

    print("\nFeature-map architecture:")

    shape_results = {}

    for size in INPUT_SIZES:
        shapes = feature_shape_probe(model, size)
        shape_results[str(size)] = shapes

        print(f"\nInput: {size} x {size}")

        for item in shapes:
            print(
                f"Layer {item['layer_index']:02d} | "
                f"channels={item['channels']:3d} | "
                f"shape={item['height']}x{item['width']} | "
                f"stride={item['nominal_stride']}"
            )

    print("\nCPU forward benchmark:")

    benchmark_results = {}

    for size in INPUT_SIZES:
        milliseconds = benchmark_forward(model, size)
        benchmark_results[str(size)] = milliseconds

        print(
            f"{size}x{size}: "
            f"{milliseconds} ms/image (approximate)"
        )

    # Identify the last encoder layer at each spatial stride
    # for the proposed decoder skip connections.
    selected_taps = {}

    for stride in (4, 8, 16, 32):
        candidates = [
            item for item in shape_results["384"]
            if item["nominal_stride"] == stride
        ]

        if candidates:
            selected_taps[str(stride)] = candidates[-1]

    result = {
        "stage": "33A",
        "status": "COMPLETED",
        "architecture": "MobileNetV3-Small",
        "input_sizes_probed": INPUT_SIZES,
        "total_parameters": total_parameters,
        "encoder_parameters": feature_parameters,
        "cpu_threads": torch.get_num_threads(),
        "checkpoint_compatibility": checkpoint_info,
        "feature_shapes": shape_results,
        "proposed_decoder_taps_at_384": selected_taps,
        "forward_benchmark_ms_per_image": benchmark_results,
        "proposed_input_resolution": 384,
        "proposed_segmentation_output": "96x96",
        "pretrained_weights_downloaded": False,
        "checkpoint_modified": False,
        "training_performed": False,
        "test_data_used": False,
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)

    with (OUTPUT / "architecture_probe_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(result, file, indent=4)

    print("\n" + "=" * 76)
    print("ARCHITECTURE READINESS PROBE COMPLETED")
    print("=" * 76)

    print("Proposed input: 384 x 384")
    print("Proposed mask output: 96 x 96")
    print("Warm-start compatibility:",
          checkpoint_info["warm_start_compatible"])

    print("\nProbe output:")
    print(OUTPUT)

    print("\nCheckpoint modified: NO")
    print("Training performed: NO")
    print("Test data used: NO")


if __name__ == "__main__":
    main()
