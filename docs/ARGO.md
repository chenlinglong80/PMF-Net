# Independent Argo validation

The evaluation pairs independent near-surface temperatures with the four-member model at the nearest cell of the 0.02° IR grid. Argo does not enter the fit.

## Recalculate the published statistics

```bash
python -m pmf.argo --reference --output work/argo_reference
```

The command reads [per-float totals](../reference/argo_float_totals.csv). Each row contains the count and sums of observations, predictions, squares, cross-products and errors for one float. The file omits float identifiers, times and coordinates. Preserve its row order to reproduce the random draws. This route checks scoring and confidence intervals. The full matchup calculation requires profile data.

## From daily NetCDF files

Obtain the 2024 daily multi-profile NetCDF files for the Pacific from the [Argo Global Data Assembly Centres](https://doi.org/10.17882/42182). Place the daily files, typically named `YYYYMMDD_prof.nc`, under `data/argo/`. The program reads every `.nc` file below this folder. Keep satellite and unrelated files elsewhere. Record the download date or archive version because delayed-mode updates can change profiles.

```bash
python -m pmf.argo --raw data/argo --output work/argo
```

To use another fit, append `--checkpoint work/retrained.npz --native`. The output includes `matches.csv` with per-profile model predictions and `scores.csv` with pooled metrics and uncertainty bounds. These files stay in the local work directory.

### Selection

1. Use 2024 profiles with 30 ≤ latitude < 40°N and 140 ≤ longitude < 150°E. Require JULD and POSITION quality flags 1 or 2.
2. Select adjusted pressure and temperature in adjusted or delayed mode (A or D) and raw values in real-time mode (R). Use the parameter-specific mode when supplied, otherwise the profile mode. Accept flags 1 or 2 for both variables at the same level.
3. Keep the shallowest qualifying level in 0–5 dbar with temperature from −2.5 to 40 °C. Treat these observations as a near-surface reference.
4. Identify duplicates by platform, cycle, direction and UTC time rounded to a second. Prefer D, then A, then R, then lower pressure.
5. Match by UTC calendar day to the nominal 12:00 UTC field. Select the nearest latitude and longitude indices, require a great-circle distance ≤2 km and check the ocean mask. Keep only cells with no retained IR that day. These comprise original gaps (role 0) and deliberately withheld observations (role 2). The fixed circular masks define this test.

### From an existing quality-controlled table

Supply one candidate per qualifying profile before duplicate removal and collocation. The file must include a header with these columns.

```csv
platform,cycle,direction,data_mode,profile_time_utc,latitude,longitude,pressure_dbar,reference_temperature_C
```

Use a persistent float identifier, an ISO 8601 timestamp with UTC offset, degrees north/east, dbar and °C. The table must already satisfy the quality flags and shallowest-level rules.

```bash
python -m pmf.argo --profiles data/profiles.csv --output work/argo_from_table
```

## Reference checks

The archived quality-controlled input comprised 1,013 candidates. Matching recovered all 692 published pairs, from 50 floats and 316 dates. Of these, 641 were in original IR gaps and 51 were under the artificial disk.

For bias, the error is PMF-Net minus Argo. The 95% confidence intervals resample entire floats with replacement, using 20,000 draws, NumPy seed 20261213 and platform identifiers in sorted order. Each draw pools all observations from the sampled floats, including repeats. Bounds are the 2.5th and 97.5th percentiles. They describe uncertainty in a performance statistic, distinct from prediction intervals for individual SSTs.

| Statistic | Estimate | Lower 95% | Upper 95% |
|---|---:|---:|---:|
| RMSE (°C) | 0.69049 | 0.53494 | 0.82639 |
| MAE (°C) | 0.43826 | 0.35316 | 0.52622 |
| Bias (°C) | 0.02431 | −0.10409 | 0.17212 |
| Pearson r | 0.98794 | 0.98137 | 0.99307 |

The archive check began with the quality-controlled table. The raw reader was tested with a synthetic NetCDF fixture that exercises parameter-specific modes, QC rejection and shallow-level selection. A fresh download of the entire GDAC archive was outside this check.
