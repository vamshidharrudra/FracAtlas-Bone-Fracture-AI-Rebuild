# FracAtlas — Stage 6.109 Inference Package

## Model

- Architecture: DeepLabV3 MobileNetV3-Large
- Task: fracture-region segmentation
- Input: RGB image
- Input resolution: 384 x 384
- Normalization: ImageNet mean and standard deviation
- Probability threshold: 0.10
- Checkpoint: Stage 6.109 augmentation fine-tuning
- Checkpoint SHA256:
  393e5852ea7f5e7a7c29b297cfd071deecbae8a9473b3830c282093756401756

## Requirements

Install the required packages in your Python environment:

    python -m pip install torch torchvision pillow numpy

Use a compatible PyTorch and torchvision installation.

## Run on one image

From this package directory:

    python inference.py --input "C:\path\to\xray.jpg"

## Run on a folder

    python inference.py --input "C:\path\to\xray_folder"

## Choose an output directory

    python inference.py --input "C:\path\to\xray.jpg" --output "my_results"

The output directory must not already exist.

## Outputs

- masks/: binary segmentation masks
- overlays/: red-highlighted segmentation overlays
- predictions.csv: per-image prediction statistics and output paths
- failures.csv: images that could not be processed
- run_manifest.json: model identity and inference settings

## Important limitations

This is a research segmentation model, not a clinically validated
diagnostic device. A predicted region is not proof of a fracture.
The threshold is the locked research threshold and should not be
changed based on test-set performance.

Review predictions with qualified clinical expertise before any
medical interpretation.
