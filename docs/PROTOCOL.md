# Experiment and verification notes

## Inputs and split

Use cell centers in the half-open intervals [30, 40)°N and [140, 150)°E, with axes increasing northward and eastward. Use nominal 12:00 UTC for both sources. The original inventory lacked IR on 4 April, 30 September, 8 October and 11 October 2024. Both sources omit these four dates.

[Preparation](../pmf/prepare.py) slices the packed NetCDF4 products, screens fill, missing and out-of-range values, applies scale and offset, and converts kelvin to °C. IR requires quality level 5 and the accepted L2P flag combination. For MW, use valid water cells and exclude known positive ice fractions. The full bit tests, daily center search and closest whole-ring rule are documented in [masks](../masks/README.md) and implemented in [disk15.py](../masks/disk15.py).

The IR disk hides about 15% of **valid IR observations** each day. MW is retained on its original grid. Rows are ordered by date, then retained IR followed by MW, each in increasing row and column order. Validation contains only withheld IR.

| File from preparation | Rows | Contents |
|---|---:|---|
| train.csv | 25,004,645 | 24,495,674 retained IR and 508,971 MW |
| validation.csv | 4,322,729 | Withheld IR and distance to retained IR |
| counts.csv | 362 | Daily counts for checking the split |

Both observation tables contain `time,latitude,longitude,sst,source,native_grid_y,native_grid_x`. Each grid index is zero based within the corresponding regional grid. The validation table adds `distance_px`. If a product revision changes counts or split membership, preparation raises an error. Check the version, date and product filename before proceeding.

The optional `--cache` source accepts daily, decoded arrays named `YYYY-MM-DD_IR.npz` and `YYYY-MM-DD_MW.npz`. Both contain increasing `latitude` and `longitude` vectors. IR supplies `ir_sst`, `ir_quality_level`, `ir_l2p_flags`, `land_mask` and `ice_mask`. MW supplies `mw_native_sst`, `mw_native_mask` and `mw_native_sea_ice_fraction`. Temperatures are in °C with NaN for invalid values.

## Configuration and checkpoint

The [configuration](../configs/disk15.json) is the executable counterpart of the model settings. Time uses a daily index. Latitude and longitude are standardized using the training data. Fourier degrees are 5 on all three coordinates, with the three pairwise interactions and no seasonal harmonics. The model uses two hidden layers of width 256, a Gaussian observation model and the BayesNF MAP fitting routine. The original four-member run used seed 0, learning rate 0.001, 2,000 epochs, batch size 32,768 and one split.

The [numeric checkpoint](../checkpoints/pmf_disk15_m4.npz) stores all 19 parameter tensors, parameter names, training losses, preprocessing state and model specification. These arrays and normalization values were checked against the original four-member checkpoint. The source pickle's SHA-256 is `322953509c8821258bea05df97a468d37ea535f7bdf8112afc029dbd3663ec12`. The supplied file loads with `allow_pickle=False`. Its own digest is in the root SHA256SUMS.

[Model code](../pmf/model.py) uses version-specific BayesNF and TensorFlow Probability functions. The default prediction path approximates archived arithmetic by retaining ten fraction bits in each float32 operand for the two hidden-layer matrix multiplications. The change is scoped to compilation of the prediction function. The output layer and training use the original operators. Use `--native` for unmodified arithmetic when evaluating a new fit. The CSV read batch is 65,536 and the compiled prediction tile holds 2,048 points.

## Scores and supplementary analyses

- The point prediction is the equally weighted mean of member locations. The prediction limits are numerical 0.025 and 0.975 quantiles of the equally weighted normal mixture. Coverage is inclusive at both endpoints.
- Pool all withheld pixel-days for RMSE, MAE, coverage, mean width and CRPS. PSNR is 20 log₁₀(40 / RMSE) in dB. The main CRPS calculation uses a normal distribution centered on the mixture mean with standard deviation equal to interval width divided by 2Φ⁻¹(0.975).
- SSIM uses one global paired statistic per day, population variances and covariance, and constants (0.01L)² and (0.03L)². The published evaluation uses the fixed range L = 28.50999883 °C. Average daily SSIM with equal weight over days with at least four observations in the group. A range computed from only the withheld observations changes the statistic.
- For Table S3, use Euclidean distance in native IR pixels to the nearest same-day retained IR observation. Near is d < 25, middle is 25 ≤ d < 75 and far is d ≥ 75. DJF combines January, February and December of 2024. MAM, JJA and SON use the other three-month groups. The four groups contain 91, 91, 92 and 88 dates. All four seasons use the original intervals.

## Gradients and fronts

Run `python -m pmf.spatial work/predictions.csv work/spatial`. It checks the complete native withheld set on each supplied date. Use all 362 dates for the annual results.

1. Central differences use the center and its four immediate neighbors, all withheld. Convert 0.02° spacing to km with Earth radius 6,371.0088 km and the cosine of central latitude for longitude. Of 3,238,278 eligible pixel-days, the upper decile of pooled IR gradient magnitudes contains 323,828. Its threshold is approximately 0.08581 °C/km. Bias is predicted minus observed magnitude.
2. A separate ridge analysis requires complete 13 × 13 withheld windows. Smooth with a Gaussian filter of standard deviation 1.5 pixels and radius 4. Retain local maxima along the gradient direction above or at the daily 90th percentile, in eight-connected components of at least five pixels. The relative threshold uses each field's own percentile. The IR threshold applies the reference percentile to both fields.
3. Match ridge pixels in both directions within the same connected region of valid support. Pool counts for recall, precision and F1 at 5, 10 and 20 km. Angular errors account for the 180° ambiguity of line orientation. A blank median distance indicates an undefined or non-finite median. Small changes in SST may change threshold crossings.

## What was checked

| Check | Evidence |
|---|---|
| Raw satellite input | Both products on 1 January matched the archived 66,482 training and 11,487 validation rows. |
| Full preparation | From decoded daily native arrays, all seven shared fields and the order of all training and validation rows matched the archive. |
| Masks | Regenerated all 362 circular and observed-pattern splits. |
| Inference | CPU replay covered all 4,322,729 evaluation locations. All seven annual results agree at the displayed precision. |
| Argo | The archived quality-controlled table reproduced all 692 matchups. Float totals reproduced the reference intervals. See [Argo](ARGO.md). |
| Training | A one-epoch synthetic fit, checkpoint reload and prediction were checked. The complete 2,000-epoch fit was not rerun. |

The tested environment used Python 3.11.7, NumPy 1.26.4, pandas 2.1.4, SciPy 1.11.4, h5py 3.7.0, netCDF4 1.6.2, JAX and jaxlib 0.4.25, Flax 0.8.2, BayesNF 0.1.3 and TensorFlow Probability 0.24.0. The requirements files target a CPU environment. GPU builds depend on the host driver and accelerator runtime. A fresh download and installation of all packages was not tested.

Small numerical differences between devices can change which observations fall exactly at a prediction limit or which pixels cross a frontal threshold. The [annual results](../reference/disk15_annual.csv) and [seasonal results](../reference/season_distance.csv) use the original interval endpoints. The separately calculated [reliability curve](../reference/reliability.csv) counts three fewer covered observations at the 95% level. Both calculations give 91.22% at the reported precision.

## Reference files

All seven files are part of the four-member PMF-Net and Argo workflow. The input inventory and two sets of aggregated data support the commands below. The remaining four tables provide published values for comparison.

| File | Purpose |
|---|---|
| [sources.csv](../reference/sources.csv) | Exact IR and MW filenames and valid counts for `pmf.prepare`, with two files per study date |
| [disk15_daily.csv](../reference/disk15_daily.csv) | Daily and distance-group statistics read by `pmf.metrics --reference` |
| [disk15_annual.csv](../reference/disk15_annual.csv) | Expected annual results, overall and by distance |
| [season_distance.csv](../reference/season_distance.csv) | Expected seasonal and distance-group results for Table S3 |
| [reliability.csv](../reference/reliability.csv) | Observed coverage at the nominal levels used for the reliability curve |
| [argo_float_totals.csv](../reference/argo_float_totals.csv) | Aggregated statistics for the 50 float blocks read by `pmf.argo --reference` |
| [argo_scores.csv](../reference/argo_scores.csv) | Expected pooled Argo estimates and 95% bootstrap bounds |

To generate additional diagnostics locally, use `pmf.spatial` on the prediction table or run `pmf.train` with `--profile` on a single NVIDIA GPU. Spatial outputs and profiling logs are created in your working directory. The ten-epoch profiling example measures that fit only. It cannot establish the duration of the full 2,000-epoch training run.
