"""Reproduce the 2024 circular holdout from IR validity and ocean masks."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
SEED = 20261114


def valid_ir(sst, quality_level, l2p_flags):
    """Inputs are already decoded, with missing/invalid SST values set to NaN."""
    flags = np.asarray(l2p_flags).astype(np.uint16)
    exclude = 49152 | 2 | 1024 | 4 | 8192 | 512 | 256
    return np.isfinite(sst) & (quality_level == 5) & ((flags & exclude) == 0)


def valid_mw(sst, mask, sea_ice_fraction):
    """Use decoded SST and ice fraction, with missing values set to NaN."""
    m = np.asarray(mask).astype(np.int32)
    water = (m != -128) & ((m & 1) != 0) & ((m & 30) == 0)
    ice = np.isfinite(sea_ice_fraction) & (sea_ice_fraction > 0)
    return np.isfinite(sst) & water & ~ice


def select_center(valid, ocean, day):
    """Reconstruct the parent design's center using only masks and the date.

    The historical center search used target fractions 0.27, 0.30 and 0.33.
    No SST values, model scores or training data from another experiment are needed.
    """
    if valid.shape != (500, 500) or ocean.shape != valid.shape:
        raise ValueError("Expected two 500 by 500 grids")
    n = int(valid.sum())
    tree = cKDTree(np.argwhere(valid))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(day.replace("-", ""))]))
    anchors = [100, 140, 180, 210, 235, 249, 250, 265, 290, 320, 360, 400]
    regular = np.array([(r, c) for r in anchors for c in anchors])
    centers = np.unique(np.vstack((regular, rng.integers(40, 460, (192, 2)))), axis=0)
    centers = centers[ocean[centers[:, 0], centers[:, 1]]]
    radius_max = np.minimum(centers, 499 - centers).min(axis=1)
    capacity = tree.query_ball_point(centers, radius_max, return_length=True)
    wanted = np.floor(n * np.array([0.27, 0.30, 0.33]) + 0.5).astype(int)
    feasible = np.flatnonzero(capacity >= wanted.max())
    order = rng.permutation(feasible) if feasible.size else np.argsort(-capacity, kind="stable")
    best = None
    for idx in order[:80]:
        cy, cx = map(int, centers[idx])
        low = np.zeros(3, dtype=int)
        high = np.full(3, radius_max[idx], dtype=int)
        repeated = np.repeat([[cy, cx]], 3, axis=0)
        for _ in range(9):
            mid = (low + high) // 2
            too_small = tree.query_ball_point(repeated, mid, return_length=True) < wanted
            low, high = np.where(too_small, mid, low), np.where(too_small, high, mid)
        a = tree.query_ball_point(repeated, low, return_length=True)
        b = tree.query_ball_point(repeated, high, return_length=True)
        radii = np.where(abs(a-wanted) <= abs(b-wanted), low, high)
        counts, water = [], []
        for r in radii:
            y, x = np.ogrid[-r:r+1, -r:r+1]
            disk = y*y + x*x <= r*r
            window = np.s_[cy-r:cy+r+1, cx-r:cx+r+1]
            counts.append(int((valid[window] & disk).sum()))
            water.append((ocean[window] & disk).sum() / disk.sum())
        if min(counts) < 4 or max(counts) >= n:
            continue
        rank = (max(abs(count/n - 0.30) for count in counts), -min(water))
        if best is None or rank < best[0]:
            best = (rank, (cy, cx))
        if min(water) >= 0.95 and rank[0] <= 0.03 + 0.001:
            return cy, cx
    if best is None:
        raise ValueError(f"No admissible center on {day}")
    return best[1]


def generate_split(valid, cy, cx):
    """Use whole rings. Sorted squared distances break ties toward smaller disks."""
    y, x = np.ogrid[:valid.shape[0], :valid.shape[1]]
    d2 = (y - cy)**2 + (x - cx)**2
    rings, counts = np.unique(d2[valid], return_counts=True)
    r2 = int(rings[np.argmin(abs(counts.cumsum() * 100 - valid.sum() * 15))])
    role = np.where(valid, np.where(d2 <= r2, 2, 1), 0).astype(np.uint8)
    return r2, role


def verify(reselect=False):
    with (HERE / "daily_mask_geometry.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with np.load(HERE / "fixed_masks.npz", allow_pickle=False) as f:
        days, ref = f["dates"].astype(str), f["split_role"]
    if ref.shape != (362, 500, 500) or len(rows) != 362:
        raise ValueError("Unexpected dataset dimensions")
    if reselect:
        with np.load(HERE / "ocean_packed.npz", allow_pickle=False) as f:
            packed = f["packed"]
    totals = np.zeros(3, dtype=np.int64)
    for i, (day, row) in enumerate(zip(days, rows)):
        # Collapse both valid classes into one indicator before recreating the split.
        valid = ref[i] > 0
        expected = (int(row["center_row"]), int(row["center_column"]))
        if reselect:
            ocean = np.unpackbits(packed[i], axis=1, count=500).astype(bool)
            center = select_center(valid, ocean, day)
        else:
            center = expected
        if center != expected or day != row["date"]:
            raise ValueError(f"{day}: center or date mismatch")
        r2, roles = generate_split(valid, *center)
        if r2 != int(row["radius_squared_px2"]) or not np.array_equal(roles, ref[i]):
            raise ValueError(f"{day}: disk geometry or split mismatch")
        counts = np.bincount(roles.ravel(), minlength=3)
        if counts[2] != int(row["n_withheld_ir"]) or counts[1:].sum() != int(row["n_valid_native_ir"]):
            raise ValueError(f"{day}: sample count mismatch")
        totals += counts
    if list(totals[1:]) != [24495674, 4322729]:
        raise ValueError("Annual counts differ from the reference")
    print(f"PASS | {len(days)} days | {totals[1]:,} retained IR | {totals[2]:,} withheld IR")
    print("Centers:", "regenerated from date and masks" if reselect else "fixed daily ledger")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reselect", action="store_true", help="Also rerun the seeded center search.")
    verify(parser.parse_args().reselect)
