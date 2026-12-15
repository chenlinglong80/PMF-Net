# PMF-Net | 2024 circular-mask experiment

Rebuild and check the daily 15% IR holdout on the native 0.02° grid for 140–150°E, 30–40°N. This module covers the observation validity rules and the train/validation split. Use the main README for model fitting and prediction. The optional observed-pattern split is described below.

## Run the two checks

Use Python 3.11 in a clean environment. The reference environment used Python 3.11.7, NumPy 1.26.4 and SciPy 1.11.4. Run the following commands in this directory.

```bash
python -m pip install -r requirements.txt
python disk15.py
python disk15.py --reselect
```

The first command after installation uses the recorded centers and recalculates the 15% radius and split. The second also regenerates each center from the IR-validity mask, the ocean mask and the date. Both check all 362 daily grids pixel by pixel and should print

```text
PASS | 362 days | 24,495,674 retained IR | 4,322,729 withheld IR
```

## Files

- `daily_mask_geometry.csv` records the date, zero-based center row and column, squared radius in native pixel units, number of valid IR pixels and number withheld.
- `fixed_masks.npz` stores dates and increasing latitude and longitude vectors and the archived 362 × 500 × 500 split_role array. Code 0 means no valid IR, 1 means retained IR and 2 means withheld IR. Both checks first collapse codes 1 and 2 into a single valid flag. The held-out labels are used only to check the generated result.
- `ocean_packed.npz` stores one bit per pixel for the ocean indicator, excluding land and ice, in the same date order. Decode each day with `np.unpackbits(packed[i], axis=1, count=500)`. Ocean membership is independent of SST availability.
- `disk15.py` contains the validity functions for decoded arrays, the center selection algorithm, the split function and both checks. The standalone checks start from archived validity indicators. They do not download or decode raw satellite products.

## From satellite products to masks

Use ACSPO L3S nighttime IR SST v2.81 and REMSS MW-OI v5.1 on their native grids. Select centers within 140 ≤ longitude < 150 and 30 ≤ latitude < 40. Sort both axes in increasing order. The IR and MW domains have sizes 500 × 500 and 40 × 40. Exclude 4 April, 30 September, 8 October and 11 October 2024 for both sources because the corresponding IR files were unavailable. Retain the nominal daily timestamp, 12:00 UTC. Apply fill, missing-value and valid-range checks before scale and offset conversion and convert kelvin to °C. Mark invalid SST as NaN.

1. For IR, use finite sea_surface_temperature with quality_level equal to 5. Apply valid_ir to exclude the specified l2p_flags bits for clouds, land, ice, daytime and other invalid retrievals. Exclude land and ice when building the independent ocean mask.
2. For MW, use finite analysed_sst over water. Exclude fill codes, land, lakes, ice, rivers and known positive sea_ice_fraction. Missing ice fractions alone do not exclude a water pixel. The valid_mw helper expects integer mask codes and NaN for missing ice fractions.
3. For each date pass the resulting IR validity and ocean masks to select_center, or use the archived center. Pass the IR validity mask and center to generate_split. Do not use the MW availability mask to choose IR validation points.
4. Pool retained IR and all valid native MW observations without resampling. The four-member training set contains 24,495,674 IR and 508,971 MW observations, for a total of 25,004,645 rows. Keep the 4,322,729 withheld IR observations separate.

## Geometry and seed

The original design reused daily centers from an earlier placement experiment. The search uses a NumPy SeedSequence with [20261114, YYYYMMDD], a fixed lattice and 192 random candidate centers. The implementation filters for ocean and boundary constraints, tests integer radii targeting 27%, 30% and 33% of the valid IR count at each candidate, and favors disks with at least 95% ocean. These fractions belong only to the historical center-selection step. Neither SST values nor model scores enter this search.

For the final validation disk, group valid IR pixels by squared Euclidean distance from the chosen center. Accumulate counts in ascending order and select the entire radial ring that minimizes the absolute deviation from 15% of that day's valid IR count. Break ties toward the smaller radius. The squared radius is an integer. Its square root need not be an integer. Withhold every valid pixel on or inside the selected boundary. The recorded geometry provides a fixed reference even when random number generators differ across software versions.

## Observed-pattern split

Run python -m masks.real_mask from the repository root. For each target date, use NumPy PCG64 with SeedSequence([20261127, YYYYMMDD]) and draw a donor uniformly from the other 361 dates in chronological order. Transfer the donor's ocean pixels without valid IR to the target grid. Withhold only the valid target IR pixels under that pattern. The program checks the donor and counts in real_mask_pairs.csv for every day. The result contains 18,682,463 withheld observations. Add --output work/donor.npz to save the split. This separate diagnostic has its own mask and would require a separate model fit.
