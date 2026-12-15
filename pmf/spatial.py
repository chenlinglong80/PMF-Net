"""Evaluate the main model on complete withheld stencils and frontal ridges."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .prepare import grid

R = 6371.0088
SIGMA = 1.5
RADIUS = 4
CONN = np.ones((3, 3), bool)


def ridge_data(sst, lat, lon):
    # Locations eligible for comparison must have a complete 13 x 13 window.
    sm = ndi.gaussian_filter(np.nan_to_num(sst), SIGMA, radius=RADIUS)
    plane = np.deg2rad
    gy, gx = np.gradient(sm, plane(lat), plane(lon))
    gy /= R
    gx /= R*np.cos(plane(lat[:, None]))
    mag = np.hypot(gy, gx)
    dx = R*np.cos(plane(lat[:, None]))*np.gradient(plane(lon))[None, :]
    dy = R*np.gradient(plane(lat))[:, None]
    ex, ey = gx/dx, gy/dy
    scale = np.maximum(np.maximum(np.abs(ex), np.abs(ey)), 1e-20)
    ex, ey = ex/scale, ey/scale
    yy, xx = np.indices(mag.shape)
    v1 = ndi.map_coordinates(mag, [yy+ey, xx+ex], order=1, mode='nearest')
    v2 = ndi.map_coordinates(mag, [yy-ey, xx-ex], order=1, mode='nearest')
    peaks = (mag >= v1) & (mag >= v2) & ((mag > v1) | (mag > v2))
    return mag, peaks, np.mod(np.arctan2(gy, gx) + np.pi/2, np.pi)


def trace(data, support, threshold):
    mag, peaks, _ = data
    labels, _ = ndi.label(support & peaks & (mag >= threshold), CONN)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return counts[labels] >= 5, counts.max()


def spatial_coords(line, lat, lon, component, angle):
    y, x = np.nonzero(line)
    phi, lam = np.deg2rad(lat[y]), np.deg2rad(lon[x])
    pts = R*np.stack([np.cos(phi)*np.cos(lam),np.cos(phi)*np.sin(lam),np.sin(phi)],axis=1)
    return pts, component[y, x], angle[y, x]


def match(source, target):
    p, region, orient = source
    q, other_region, other_orient = target
    dist = np.full(len(p), np.inf)
    angle = np.full(len(p), np.nan)
    for k in np.intersect1d(region, other_region):
        s, d = region==k, other_region==k
        chord, ind = cKDTree(q[d]).query(p[s])
        dist[s] = 2*R*np.arcsin(np.clip(chord/(2*R),0,1))
        diff = np.abs(orient[s] - other_orient[d][ind])
        angle[s] = np.rad2deg(np.minimum(diff,np.pi-diff))
    return dist, angle


def gradient(field, latitude):
    # Physical distance between opposite neighbors, at the central latitude.
    span = 2 * R * np.deg2rad(.02)
    gx = (field[1:-1, 2:] - field[1:-1, :-2]) / (span*np.cos(np.deg2rad(latitude[1:-1, None])))
    gy = (field[2:, 1:-1] - field[:-2, 1:-1]) / span
    magnitude = np.hypot(gx, gy)
    return magnitude[np.isfinite(magnitude) & np.isfinite(field[1:-1, 1:-1])]


def evaluate(table):
    dates, latitude, longitude, roles = grid()
    lookup = {date: i for i, date in enumerate(dates)}
    pooled = {"Relative": [], "IR threshold": []}
    gradients, daily = [], []
    if not np.isfinite(table[["sst", "mean_C"]]).all().all():
        raise ValueError("Supply finite SSTs and predictions.")
    for date, frame in table.groupby(pd.to_datetime(table.time, utc=True).dt.strftime("%Y-%m-%d")):
        y, x = np.where(roles[lookup[date]] == 2)
        frame = frame.sort_values(["native_grid_y", "native_grid_x"])
        np.testing.assert_array_equal(frame.native_grid_y.to_numpy(), y, err_msg=date)
        np.testing.assert_array_equal(frame.native_grid_x.to_numpy(), x, err_msg=date)
        lat = latitude[y.min():y.max()+1].astype(float)
        lon = longitude[x.min():x.max()+1].astype(float)
        local = y-y.min(), x-x.min()
        fields = np.full((2, len(lat), len(lon)), np.nan)
        for a, col in zip(fields, ("sst", "mean_C")):
            a[local] = frame[col].to_numpy()
        gradients.append(np.stack([gradient(a, lat) for a in fields]))
        valid = np.isfinite(fields[0])
        support = ndi.minimum_filter(valid.astype("u1"), size=13, mode="constant", cval=0).astype(bool)
        if not support.any():
            continue
        comp, _ = ndi.label(support, CONN)
        ir, model = [ridge_data(a, lat, lon) for a in fields]
        cutoff = np.quantile(ir[0][support], .9)
        line, _ = trace(ir, support, cutoff)
        ref = spatial_coords(line, lat, lon, comp, ir[2])
        for scheme, limit in [("Relative", np.quantile(model[0][support], .9)), ("IR threshold", cutoff)]:
            detected, _ = trace(model, support, limit)
            pred = spatial_coords(detected, lat, lon, comp, model[2])
            dr, ar = match(ref, pred)
            dp, _ = match(pred, ref)
            pooled[scheme].append((dr, dp, ar[dr <= 10]))
            daily.append(dict(date=date, threshold=scheme, support=int(support.sum()),
                              ref_pixels=len(dr), model_pixels=len(dp),
                              ref_hit_10=int((dr <= 10).sum()), pred_hit_10=int((dp <= 10).sum())))
    if not gradients or not any(v.shape[1] for v in gradients):
        raise ValueError("No complete withheld stencils.")
    y, p = np.concatenate(gradients, axis=1)
    limit = np.quantile(y, .9)
    strong = y >= limit
    result = dict(n=len(y), strong_n=int(strong.sum()), threshold=limit,
                  MAE=np.abs(y-p).mean(), strong_MAE=np.abs(y-p)[strong].mean(),
                  strong_reference=y[strong].mean(), strong_prediction=p[strong].mean(),
                  strong_bias=(p-y)[strong].mean())
    rows = []
    for scheme, blocks in pooled.items():
        if not blocks:
            continue
        dr, dp, ang = [np.concatenate(v) for v in zip(*blocks)]
        result_row = dict(threshold=scheme, ref_pixels=len(dr), model_pixels=len(dp))
        for tol in (5, 10, 20):
            r = (dr <= tol).mean() if len(dr) else np.nan
            precision = (dp <= tol).mean() if len(dp) else np.nan
            f1 = 2*r*precision / (r+precision) if r+precision else 0.
            result_row[f"recall_{tol}km_pct"] = 100*r
            result_row[f"precision_{tol}km_pct"] = 100*precision
            result_row[f"F1_{tol}km_pct"] = 100*f1
        median = np.median(dr) if len(dr) else np.nan
        result_row.update(median_angle_at_10km_deg=np.median(ang) if len(ang) else np.nan,
                          recall_10km_30deg_pct=100*(ang <= 30).sum()/len(dr) if len(dr) else np.nan,
                          median_reference_distance_km=median if np.isfinite(median) else np.nan)
        rows.append(result_row)
    return pd.DataFrame([result]), pd.DataFrame(rows), pd.DataFrame(daily)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions", help="Output from pmf.predict with complete withheld days")
    ap.add_argument("output", type=Path, help="New directory")
    args = ap.parse_args()
    columns = ["time", "native_grid_y", "native_grid_x", "sst", "mean_C"]
    tab = pd.read_csv(args.predictions, usecols=columns, float_precision="round_trip")
    grad, fronts, daily = evaluate(tab)
    args.output.mkdir(exist_ok=False, parents=True)
    grad.to_csv(args.output/"gradients.csv", index=False)
    fronts.to_csv(args.output/"fronts.csv", index=False)
    daily.to_csv(args.output/"fronts_daily.csv", index=False)
    print(grad.round(6).to_string(index=False))
    print(fronts.round(5).to_string(index=False))
