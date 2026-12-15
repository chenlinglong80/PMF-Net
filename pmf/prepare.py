"""Build joint training and held-out tables from the original daily GHRSST products."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from masks.disk15 import generate_split, valid_ir, valid_mw

ROOT = Path(__file__).resolve().parents[1]


def grid():
    with np.load(ROOT / "masks/fixed_masks.npz", allow_pickle=False) as f:
        return f["dates"].astype(str), f["latitude"], f["longitude"], f["split_role"]


def oceans():
    with np.load(ROOT / "masks/ocean_packed.npz", allow_pickle=False) as f:
        return np.unpackbits(f["packed"], axis=2, count=500).astype(bool)


def region(file, product, day):
    """Read just the study rectangle, checking integer validity before unpacking."""
    with h5py.File(file, "r") as ds:
        axes, slices, flips = [], [], []
        for dim, (axis, low, high) in enumerate((("lat", 30, 40), ("lon", 140, 150))):
            vec = ds[axis][:]
            ix = np.flatnonzero((vec >= low) & (vec < high))
            if len(ix) != (500 if product == "IR" else 40) or not np.all(np.diff(ix) == 1):
                raise ValueError(f"Unexpected grid for {file}")
            slices.append(slice(ix[0], ix[-1] + 1))
            if vec[ix[0]] > vec[ix[-1]]:
                flips.append(dim)
                ix = ix[::-1]
            axes.append(vec[ix].astype("float32"))
        def get(name, unpack=False):
            var = ds[name]
            key = tuple(slices) if var.ndim == 2 else (0, *slices)
            x = np.flip(var[key], axis=tuple(flips))
            if not unpack:
                return x
            attrs = var.attrs
            def val(k, default):
                return float(np.asarray(attrs.get(k, default)).reshape(-1)[0])
            valid = (x >= val("valid_min", -np.inf)) & (x <= val("valid_max", np.inf))
            if "valid_range" in attrs:
                a, b = attrs["valid_range"]
                valid &= (x >= a) & (x <= b)
            for k in ("_FillValue", "missing_value"):
                if k in attrs:
                    valid &= ~np.isin(x, attrs[k])
            decoded = x.astype("float64") * val("scale_factor", 1) + val("add_offset", 0)
            if name in ("sea_surface_temperature", "analysed_sst"):
                unit = np.asarray(attrs["units"]).reshape(-1)[0]
                unit = unit.decode() if isinstance(unit, bytes) else str(unit)
                if unit.lower().strip() not in ("k", "kelvin"):
                    raise ValueError(f"Expected kelvin in {file}")
                decoded -= 273.15
            return np.where(valid, decoded, np.nan).astype("float32")

        from netCDF4 import num2date
        units = np.asarray(ds["time"].attrs["units"]).reshape(-1)[0]
        when = num2date(ds["time"][0], units.decode() if isinstance(units, bytes) else str(units))
        if when.strftime("%Y-%m-%d %H:%M:%S") != day + " 12:00:00":
            raise ValueError(f"Nominal time does not match {day} noon UTC: {file}")
        if product == "IR":
            sst = get("sea_surface_temperature", True)
            flags = get("l2p_flags")
            valid = valid_ir(sst, get("quality_level"), flags)
            ocean = (flags.astype(np.uint16) & (2 | 1024 | 4 | 8192)) == 0
        else:
            sst = get("analysed_sst", True)
            valid = valid_mw(sst, get("mask"), get("sea_ice_fraction", True))
            ocean = None
    return (*axes, sst, valid, ocean)


def cached(directory, product, day):
    """Optional interface for a local cache of the decoded native arrays."""
    with np.load(Path(directory) / f"{day}_{product}.npz", allow_pickle=False) as f:
        if product == "IR":
            sst = f["ir_sst"]
            valid = valid_ir(sst, f["ir_quality_level"], f["ir_l2p_flags"])
            ocean = ~(f["land_mask"].astype(bool) | f["ice_mask"].astype(bool))
        else:
            sst = f["mw_native_sst"]
            valid = valid_mw(sst, f["mw_native_mask"], f["mw_native_sea_ice_fraction"])
            ocean = None
        return f["latitude"], f["longitude"], sst, valid, ocean


def frame(day, arrays, select, src):
    lat, lon, sst = arrays[:3]
    y, x = np.where(select)
    return pd.DataFrame(dict(time=day + " 12:00:00", latitude=lat[y], longitude=lon[x],
                             sst=sst[y, x], source=src, native_grid_y=y, native_grid_x=x))


def prepare(output, raw=None, cache=None, days=None, validation_only=False):
    dates, lat, lon, archive = grid()
    ocean = oceans()
    meta = pd.read_csv(ROOT / "reference/sources.csv").set_index(["date", "product"])
    geo = pd.read_csv(ROOT / "masks/daily_mask_geometry.csv").set_index("date")
    if days is not None and not set(days).issubset(dates):
        raise ValueError("Use dates from reference/sources.csv")
    paths = {}
    if raw:
        wanted = set(meta.file)
        for f in Path(raw).rglob("*.nc"):
            if f.name in wanted:
                if f.name in paths:
                    raise ValueError(f"Ambiguous input file: {f.name}")
                paths[f.name] = f
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    counts = []
    for i, day in enumerate(dates):
        if days is not None and day not in days:
            continue
        def read(kind):
            r = meta.loc[(day, kind)]
            if raw and r.file not in paths:
                raise FileNotFoundError(r.file)
            a = region(paths[r.file], kind, day) if raw else cached(cache, kind, day)
            if a[3].sum() != r.valid:
                raise ValueError(f"{day} {kind} validity differs from the archived product")
            return a

        ir = read("IR")
        np.testing.assert_allclose(ir[0], lat, rtol=0, atol=1e-5)
        np.testing.assert_allclose(ir[1], lon, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(ir[4], ocean[i])
        g = geo.loc[day]
        r2, role = generate_split(ir[3], g.center_row, g.center_column)
        np.testing.assert_array_equal(role, archive[i], err_msg=day)
        if r2 != g.radius_squared_px2:
            raise ValueError(f"Radius mismatch on {day}")
        val = frame(day, ir, role == 2, "IR_ACSPO")
        y, x = val.native_grid_y, val.native_grid_x
        val["distance_px"] = distance_transform_edt(role != 1)[y, x]
        def append(table, name, header):
            table.to_csv(output / name, mode="a", index=False, header=header,
                         float_format="%.9g", lineterminator="\n")
        append(val, "validation.csv", not counts)
        if not validation_only:
            mw = read("MW")
            np.testing.assert_allclose(mw[0], 30.125 + np.arange(40) * .25)
            np.testing.assert_allclose(mw[1], 140.125 + np.arange(40) * .25)
            append(frame(day, ir, role == 1, "IR_ACSPO"), "train.csv", not counts)
            append(frame(day, mw, mw[3], "MW_OI"), "train.csv", False)
        counts.append(dict(day=day, retained_ir=int((role == 1).sum()), withheld=len(val),
                           mw=None if validation_only else int(mw[3].sum())))
    daily = pd.DataFrame(counts)
    daily.to_csv(output / "counts.csv", index=False)
    print(daily[["retained_ir", "withheld", "mw"]].sum().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--raw", help="Root of original IR and MW NetCDF files")
    src.add_argument("--cache", help="Alternative native array directory")
    p.add_argument("--days", nargs="+", help="Optional subset, YYYY-MM-DD")
    p.add_argument("--output", required=True, help="New output directory")
    p.add_argument("--validation-only", action="store_true", help="Skip MW and training table")
    prepare(**vars(p.parse_args()))
