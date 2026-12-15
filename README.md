# PMF-Net | Multisensor sea surface temperature reconstruction

Reproduce the four-member PMF-Net experiment in the Kuroshio Extension, 140–150°E and 30–40°N, during 2024. The workflow combines nighttime infrared (IR) and microwave (MW) observations on their native grids. It evaluates daily circular holdouts and independent Argo profiles.

| Goal | Start here | Additional inputs |
|---|---|---|
| Verify masks, annual scores, seasonal coverage and Argo confidence intervals | [Quick checks](#quick-checks) | None |
| Predict SST and a 95% interval at 60 locations | [Notebook](notebooks/PMF_Net.ipynb) or [model demo](#model-demo) | None |
| Score the frozen model on all 4,322,729 withheld observations | [Satellite workflow](#satellite-workflow) | 362 daily IR files |
| Train a new four-member model | [Retraining](#retraining) | 362 daily IR and 362 daily MW files |
| Rebuild independent profile matchups | [Argo instructions](docs/ARGO.md) | Argo profiles |
| Interpret the tables, diagnostics and numerical differences | [Reproduction notes](docs/PROTOCOL.md) | None |

## Quick checks

Extract the folder and open a terminal in the directory containing this README. Use an isolated Python 3.11 environment. The first command uses the standard library alone. All commands run locally.

```bash
python verify.py
python -m pip install -r requirements-core.txt
python -m unittest discover -s tests -v
python -m masks.disk15
python -m masks.disk15 --reselect
python -m pmf.metrics --reference --output work/reference
python -m pmf.argo --reference --output work/argo_reference
```

The two mask checks recover 362 daily splits. The second regenerates the centers from the date and the archived validity and ocean masks. The reference commands pool archived daily statistics and float totals. They allow an independent check of aggregation without access to individual observed temperatures. Compare `work/reference/annual.csv`, `work/reference/season_distance.csv` and `work/argo_reference/scores.csv` with the corresponding [archived summaries](docs/PROTOCOL.md#reference-files). Use a new output name when repeating a command.

| Evaluation | N | RMSE (°C) | MAE (°C) | SSIM | PSNR (dB) | PICP₉₅ (%) | MPIW₉₅ (°C) | CRPS (°C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Withheld IR | 4,322,729 | 0.4956 | 0.3287 | 0.9161 | 38.14 | 91.22 | 1.4845 | 0.2447 |

Argo validation contains 692 profiles from 50 floats on 316 dates. The RMSE is 0.6905 °C, with a 95% float-block bootstrap interval of 0.5349–0.8264 °C.

## Model demo

Install the model dependencies in the same environment. The supplied NPZ checkpoint is the original four-member fit. The small demonstration runs on a CPU.

```bash
python -m pip install -r requirements.txt
python -m pmf.predict examples/coordinates.csv work/demo.csv
```

Compare the three new columns with [expected CPU output](examples/expected_cpu.csv). They contain the ensemble mean and the 2.5th and 97.5th percentiles in °C. Supply any in-domain CSV with `time,latitude,longitude` and use the daily nominal time of 12:00 UTC. Preserve the date order for evaluation.

For an optional training and reload check, use the 256 **synthetic** training rows. This is a software check only.

```bash
python -m pmf.train examples/synthetic_train.csv work/smoke.npz --smoke
python -m pmf.predict examples/coordinates.csv work/smoke.csv --checkpoint work/smoke.npz --native
```

The [notebook](notebooks/PMF_Net.ipynb) offers the same workflows. Open it with Jupyter in the configured environment. For a hosted notebook, copy the entire directory and set `ROOT` in its first code cell. Matplotlib is optional for the interval plot. Data preparation, fitting and raw Argo processing are off by default.

## Satellite workflow

Download the exact files in [sources.csv](reference/sources.csv) from the product providers. Keep the original filenames anywhere below `data/satellite/`. Each basename must be unique. The command scans subdirectories. The manifest also gives the expected valid count for each product and date.

| Product | Version and native grid | Access |
|---|---|---|
| ACSPO LEO PM nighttime L3S SST | v2.81, 0.02°, 500 × 500 regional cells | [NASA PO.DAAC](https://doi.org/10.5067/GHLPM-3S281) |
| REMSS MW-OI L4 foundation SST | v5.1, 0.25°, 40 × 40 regional cells | [NASA PO.DAAC](https://doi.org/10.5067/GHMWO-4FR51) |
| Argo daily multi-profile data | 2024 near-surface temperature | [Argo GDAC](https://doi.org/10.17882/42182) |

The first two rows of the manifest give the inputs for the one-day check. Expect 65,076 retained IR, 1,406 MW and 11,487 withheld IR observations.

```bash
python -m pmf.prepare --raw data/satellite --days 2024-01-01 --output work/jan01
python -m pmf.predict work/jan01/validation.csv work/jan01_predictions.csv
python -m pmf.metrics --predictions work/jan01_predictions.csv --output work/jan01_scores
```

To evaluate the supplied model across the entire year, use only the IR files. The MW observations were already incorporated during the original fit.

```bash
python -m pmf.prepare --raw data/satellite --validation-only --output work/heldout
python -m pmf.predict work/heldout/validation.csv work/predictions.csv
python -m pmf.metrics --predictions work/predictions.csv --output work/scores
python -m pmf.spatial work/predictions.csv work/spatial
```

The metrics command writes daily, annual and season-by-distance tables. The optional spatial command calculates gradients and frontal geometry from complete withheld grids and writes its results to `work/spatial/`. See [mask generation](masks/README.md) and [evaluation conventions](docs/PROTOCOL.md).

## Retraining

Use both satellite products to generate the complete tables. The annual training CSV contains 25,004,645 records and requires several GB of local storage. Fitting loads the feature and target columns into memory. Set up a compatible single-device accelerator environment before a full run.

```bash
python -m pmf.prepare --raw data/satellite --output work/year
python -m pmf.train work/year/train.csv work/retrained.npz
python -m pmf.predict work/year/validation.csv work/retrained_predictions.csv --checkpoint work/retrained.npz --native
python -m pmf.metrics --predictions work/retrained_predictions.csv --output work/retrained_scores
```

The [main configuration](configs/disk15.json) specifies four members, 2,000 epochs, a batch size of 32,768 and seed 0. Each fit creates a numeric checkpoint and a JSON run record. Hardware and library differences can change fitted values. For the original paper scores, use the supplied checkpoint and compare with the archived summaries.

On a single NVIDIA GPU with GPU-enabled JAX and `nvidia-smi`, the following optional command records a separate ten-epoch profile.

```bash
python -m pmf.train work/year/train.csv work/profile10.npz --epochs 10 --profile
```

## Scope and attribution

This release contains the main model, preprocessing, split generation, prediction, evaluation and Argo workflows. The auxiliary observed-pattern split can be regenerated with `python -m masks.real_mask`. The [seven reference files](docs/PROTOCOL.md#reference-files) cover the satellite inventory, four-member model and Argo validation. Comparisons with other models and ensemble sizes are reported separately in the manuscript and supplementary material.

Original satellite and Argo files, full observation tables and per-profile matchups are excluded. Acquire the products via the links above, following the providers' terms and citation guidance. All generated files can remain under `work/`.

The model uses the [BayesNF implementation](https://github.com/google/bayesnf) through `bayesnf==0.1.3` and its JAX, Flax and TensorFlow Probability dependencies. The PMF-Net configuration, native-grid preparation, numerical replay, masks and scoring code are provided here. See [reproduction notes](docs/PROTOCOL.md) for the precise scope of the checks and the distinction between published and newly calculated values.
