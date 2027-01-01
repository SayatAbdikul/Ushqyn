# Phase 16 evaluation models

This suite adds four independently trained classifiers to the two public MLPerf Tiny checkpoints.
The additions test how well the compiler handles unfamiliar layer shapes.
Their latency and accuracy apply to their own tasks. They do not measure MLPerf Tiny performance.

We checked public alternatives before training.
The [NXP VWW example](https://github.com/NXP/eiq-model-zoo/blob/main/tasks/vision/classification/visual-wake-word/README.md) uses the existing MLCommons model.
The [streaming MixedNet example](https://github.com/Raj24-dev/Kws/blob/main/README.md) maintains state across calls.
For this test, we needed separate checkpoints with one fixed input per inference.

## Model roles and reference results

| Model | Compiler use | Classes | Training | Calibration | Evaluation | Float correct | INT8 correct |
|---|---|---:|---:|---:|---:|---:|---:|
| sonar | Development | 2 | 124 | 32 | 52 | 45 | 44 |
| optdigits | Development | 10 | 3,723 | 100 | 1,797 | 1,768 | 1,768 |
| ionosphere | Holdout | 2 | 230 | 32 | 88 | 79 | 79 |
| pendigits | Holdout | 10 | 7,394 | 100 | 3,498 | 3,454 | 3,459 |

The last two columns count correct top-1 predictions on every evaluation example.
The float column uses PyTorch on the dequantized inputs.
The INT8 column uses LiteRT's built-in reference kernels with the model's terminal Softmax.
Ties go to the first class. These counts are independent of compiler output.
The two-class models test the hardware Softmax path. The ten-class models test the supplementary logits path.

We trained all four models before the compiler freeze. We kept the two holdout exports out of the compiler tests
until [the freeze](../../hardware/releases/phase16/freeze.json).
Holdout status applies to compiler development. Each classifier also has its own separate evaluation examples.

## Data sources and changes

The following UCI Machine Learning Repository datasets carry the
[Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).
The bundled NPZ files contain transformed examples from these sources.

| Model and credit | Transformation | Labels |
|---|---|---|
| [Connectionist Bench (Sonar, Mines vs. Rocks)](https://doi.org/10.24432/C5T01Q), T. Sejnowski and R. Gorman, 1988 | Take the square root of each of 60 spectral values. Group them as 1 × 15 × 4. | Rock 0, mine 1 |
| [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), E. Alpaydin and C. Kaynak, 1998 | Divide 8 × 8 pixel counts by 16. Pad the bottom and right with zeros to 9 × 9 × 1. | Digit 0–9 |
| [Ionosphere](https://doi.org/10.24432/C5W01B), V. Sigillito, S. Wing, L. Hutton and K. Baker, 1989 | Append eight zeros to each 34-feature record. Reshape to 3 × 7 × 2. | Bad 0, good 1 |
| [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K), E. Alpaydin and F. Alimoglu, 1996 | Divide eight pen coordinate pairs by 100. Form seven consecutive line segments, each with four coordinates, as 1 × 7 × 4. | Digit 0–9 |

Ionosphere uses input scale 1/127 and zero point 0.
The other three use scale 1/255 and zero point −128.
Each input rounds to the nearest code and clips to the INT8 range.
Each digit model uses its complete published test partition.
The binary tasks reserve approximately one quarter of each class with a fixed seed.
We exclude duplicate quantized inputs from the training pool, including any copy of an evaluation input.
Calibration draws equal counts from each class before training. It sets activation ranges for quantization.

Each model directory contains the TFLite file and two compressed NumPy archives.
The archives contain signed INT8 `inputs` in batch, height, width, channel order, integer `labels` and string `ids`.
The ID uses the source filename and one-based row number.
[The manifest](manifest.json) records the source, archive, model and output digests, training seed,
architecture, versions and counts. A zero in `widths` means a 3 × 3 depthwise convolution.
Each other entry gives the output width of the first spatial convolution or a later 1 × 1 convolution.

`tools.phase16.models.load_examples(name, part="evaluation")` returns the full partition in saved order.
Pass `limit=32` for a deterministic sample with interleaved classes and distinct tensors.
Only full partitions support the counts above.

## Reproduce the models

Run these commands from the repository root. The checked-in examples work offline.
Training requires the five package versions in [the manifest](manifest.json) and a CPU.
The first run downloads four hash-checked archives into `work/phase16/models_data`.

```sh
python -m tools.phase16.models_train
diff benchmarks/phase16/manifest.json work/phase16/models_rebuilt/manifest.json
python -m unittest discover -s test/phase16 -p 'test_models*.py'
```

The training script fixes the random seeds and uses one PyTorch thread.
It trains each network with AdamW and cosine learning-rate decay.
It folds batch normalization into the convolutions and exports an integer TFLite graph.
Training on another platform can change floating-point rounding. Use the checked-in exports for direct compiler comparisons.

## Optional extra KWS and VWW inputs

[The original input manifest](original_inputs.json) pins 12 calibration and 36 evaluation cases per task.
These balanced samples test the compiler. They are separate from the eight Phase 7 timing inputs.
They cannot replace the complete accuracy sets. Use these commands to fetch and verify them.

```sh
python -m tools.phase16.original_examples
python -m tools.phase16.original_examples --offline
```

The downloader keeps raw data in `work/phase16/models_original`. It checks SHA-256 digests for the
two label files, all source files, and the transformed VWW tensors.
It uses the [EEMBC EnergyRunner labels and formats](https://github.com/eembc/energyrunner/blob/cf7c2f2634608a7c0ea7458ab7cb3379f2863424/datasets/README.md).
It takes consecutive rounds of one item per class in source order. The first 12 form the calibration partition.
KWS skips the first five fixtures and duplicate features. It reads Speech Commands v2 INT8 features as 49 × 10 × 1.
VWW uses the labeled [COCO](https://cocodataset.org/#termsofuse) validation 2017 images.
Pillow 12.1.0 decodes each JPEG to RGB, resizes it to 96 × 96 with bilinear interpolation and subtracts 128.
The resulting VWW samples use this preprocessing recipe. The repository includes only file references and hashes for these two tasks.
