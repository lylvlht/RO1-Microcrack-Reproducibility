# Corrected-manifest RO1 five-seed reproducibility package

This package accompanies *Visibility and Source-Aware Evaluation of Selective
Supervision for Thin Microcrack Segmentation in Photovoltaic
Electroluminescence Images*.

## Scope

The experiment retrained 15 models: matched U-Net, uniformly enhanced (UE) and
selective-reweighting (SR) arms across five paired training seeds. The corrected
manifest conservatively excludes both members of one contradictory
pixel-identical pair (`CFVS_00015_r7_c4`, `CFVS_00016_r7_c4`) and all six derived
augmentations. Neither label was selected or merged.

The supported endpoint-specific result is that SR increased low-visibility
recall relative to UE. Average precision did not improve; validation precision
decreased and false-positive pixels increased. This package does **not** support
a claim of universal SR superiority.

## Contents

- `protocol/PROTOCOL_FROZEN_ARCHIVAL.json`: frozen protocol with local path redacted.
- `protocol/PROTOCOL_PORTABLE.json`: executable path-portable copy.
- `manifests/corrected_manifest_path_portable.csv`: record-level split manifest.
- `src/`: matched training and one-time formal-evaluation code.
- `results/`: aggregate, detailed and per-seed JSON/Markdown records.
- `MANIFEST_METADATA.json`: archival-to-portable manifest hash mapping.
- `SHA256SUMS`: checksums for every released file.

Raw images, masks, checkpoints and dense probability maps are not redistributed
because of source licensing and storage constraints.

## Manifest provenance

- Frozen archival manifest SHA-256: `e768e5c0e7078f5c94f17955677c5f8950bdb0c935bad4f96fbca11b4aa9f927`
- Path-portable manifest SHA-256: `470e1b3acd78c05266ab598e7fe0fa5b9883940db1928fb8260a2bb2c9f71cca`

Only `image_path` and `mask_path` were converted from machine-specific absolute
paths to paths relative to the `dataset_20221008` release. Row order, record
identifiers, split assignments, labels and all other fields are unchanged.

## Data setup

Obtain the BenchmarkELimages `dataset_20221008` release under its source licence.
Set `BENCHMARK_EL_ROOT` either to the directory containing `dataset_20221008` or
to the release directory itself. The portable manifest does not include or
redistribute image content.

## Reproduction

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export BENCHMARK_EL_ROOT=/path/to/BenchmarkELimages-main
python src/run_training.py --preflight-only
python src/run_training.py --all
python src/run_formal_evaluation.py
```

The original training was performed on Apple MPS. The public script preserves
the frozen refusal to run the full training on CPU. Thresholds are selected on
validation Dice over 0.10--0.95 in 0.05 increments; test images and masks are
not opened until all 15 runs and validation threshold selections are complete.

## Statistical unit

The five seeds are repeated optimisation runs under one frozen split, not five
independent test cohorts. Reported paired 95% confidence intervals therefore
describe training-seed variability and do not establish population-level
external validity.
