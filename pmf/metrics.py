"""Seven published metrics, with equal-day SSIM and pixel-weighted error/PI scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parents[1]
EVAL = json.loads((ROOT / "configs/disk15.json").read_text())["evaluation"]
COLUMNS = ["n", "sum_sq", "sum_abs", "ssim", "covered", "sum_width", "sum_crps"]
GROUPS = ["all", "near", "middle", "far"]


def daily_row(day, group, y, pred, lower, upper, covered=None):
    y, pred, lower, upper = [np.asarray(a, dtype=np.float64) for a in (y, pred, lower, upper)]
    if not all(np.isfinite(x).all() and x.shape == y.shape for x in (y, pred, lower, upper)):
        raise ValueError(f"{day}: missing or misaligned values")
    if not len(y) or np.any(upper <= lower):
        raise ValueError(f"{day}: missing data or nonpositive interval widths")
    u, v = y.mean(), pred.mean()
    a, b = y-u, pred-v
    span = EVAL["ssim_range_C"]
    c1, c2 = (.01 * span)**2, (.03 * span)**2
    # The distance-stratified tables require at least four pairs for a day.
    ssim = ((2*u*v+c1)*(2*np.mean(a*b)+c2) /
            ((u*u+v*v+c1)*(np.mean(a*a)+np.mean(b*b)+c2))) if len(y) >= 4 else np.nan
    e = y - pred
    width = upper - lower
    sd = width / (2 * ndtri(.975))
    z = e/sd
    crps = sd * (z*(2*ndtr(z)-1) + np.sqrt(2/np.pi)*np.exp(-z*z/2) - 1/np.sqrt(np.pi))
    hits = ((lower <= y) & (y <= upper)) if covered is None else np.asarray(covered, dtype=bool)
    return dict(date=day, group=group, n=len(y), sum_sq=e@e, sum_abs=np.abs(e).sum(),
                ssim=ssim, covered=int(hits.sum()), sum_width=width.sum(), sum_crps=crps.sum())


def summarize(daily):
    totals = []
    for group, rows in daily.groupby("group", sort=False):
        n = int(rows.n.sum())
        rmse = np.sqrt(rows.sum_sq.sum()/n)
        totals.append(dict(group=group, n=n, days=len(rows), RMSE_C=rmse,
                           MAE_C=rows.sum_abs.sum()/n, SSIM=rows.ssim.mean(),
                           PSNR_dB=20*np.log10(EVAL["psnr_range_C"]/rmse) if rmse else np.inf,
                           PICP95_pct=100*rows.covered.sum()/n,
                           MPIW95_C=rows.sum_width.sum()/n, CRPS_C=rows.sum_crps.sum()/n))
    return pd.DataFrame(totals)


def seasonal(daily):
    """Return pooled, observation-weighted statistics by season and distance."""
    months = pd.to_datetime(daily.date).dt.month
    parts = []
    for tag, values in (("DJF", [12, 1, 2]), ("MAM", [3, 4, 5]),
                        ("JJA", [6, 7, 8]), ("SON", [9, 10, 11])):
        rows = daily[months.isin(values)]
        if len(rows):
            block = summarize(rows)
            block.insert(0, "season", tag)
            parts.append(block)
    return pd.concat(parts, ignore_index=True)


def collect(day, data):
    args = [data[k].to_numpy() for k in ("sst", "mean_C", "lower_C", "upper_C")]
    yield daily_row(day, "all", *args)
    if "distance_px" in data:
        distance = data.distance_px.to_numpy()
        if not np.isfinite(distance).all() or (distance < 0).any():
            raise ValueError("Invalid distances")
        bins = np.digitize(distance, EVAL["distance_edges_px"])
        for i, group in enumerate(GROUPS[1:]):
            ix = bins == i
            if ix.any():
                yield daily_row(day, group, *(a[ix] for a in args))


def evaluate(file):
    # Stream a date-sorted file and carry the last date across chunk boundaries.
    tail, rows = None, []
    wanted = {"time", "sst", "mean_C", "lower_C", "upper_C", "distance_px"}
    for block in pd.read_csv(file, chunksize=200000, float_precision="round_trip",
                             usecols=lambda x: x in wanted):
        frame = pd.concat([tail, block], ignore_index=True) if tail is not None else block
        dates = pd.to_datetime(frame.time, utc=True).dt.floor("D")
        if not dates.is_monotonic_increasing:
            raise ValueError("Sort records by date before scoring.")
        final = dates.iloc[-1]
        for date, data in frame.groupby(dates, sort=False):
            if date == final:
                tail = data.copy()
            else:
                rows.extend(collect(str(date.date()), data))
    if tail is None:
        raise ValueError("No validation rows")
    rows.extend(collect(str(final.date()), tail))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", help="Output from pmf.predict, with sst and time")
    group.add_argument("--reference", action="store_true", help="Use archived daily statistics")
    parser.add_argument("--output", help="New directory for daily and annual CSVs")
    args = parser.parse_args()
    daily = (pd.read_csv(ROOT / "reference/disk15_daily.csv", float_precision="round_trip")
             if args.reference else evaluate(args.predictions))
    totals = summarize(daily)
    print(totals.round(6).to_string(index=False))
    if args.output:
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=False)
        daily.to_csv(out / "daily.csv", index=False)
        totals.to_csv(out / "annual.csv", index=False)
        seasonal(daily).to_csv(out / "season_distance.csv", index=False)


if __name__ == "__main__":
    main()
