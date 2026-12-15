"""From GDAC daily multi-profile NetCDF to PMF-Net scores and float-block intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .prepare import ROOT, grid, oceans


def text(x):
    chars = np.ma.filled(np.ma.asarray(x), b" ")
    return chars.tobytes().decode("ascii", "replace").strip(" \x00")


def number(x):
    return float(np.ma.filled(np.ma.asarray(x).astype(float), np.nan))


def read_profiles(folder):
    """Extract the shallowest valid measurement in each regional profile."""
    from netCDF4 import Dataset, num2date
    files = sorted(Path(folder).rglob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No Argo .nc files in {folder}")
    for path in files:
        # Reading bytes also supports Unicode paths with older netCDF4 builds.
        with Dataset("profiles", memory=path.read_bytes()) as ds:
            ds.set_auto_chartostring(False)
            lat = ds["LATITUDE"][:].astype(float).filled(np.nan)
            lon = (ds["LONGITUDE"][:].astype(float).filled(np.nan) + 180) % 360 - 180
            for j in np.flatnonzero((lat >= 30) & (lat < 40) & (lon >= 140) & (lon < 150)):
                if any(text(ds[k][j]) not in ("1", "2") for k in ("JULD_QC", "POSITION_QC")):
                    continue
                jd = ds["JULD"]
                t = number(jd[j])
                if not np.isfinite(t):
                    continue
                stamp = pd.Timestamp(num2date(t, jd.units, calendar=getattr(jd, "calendar", "standard"),
                                               only_use_cftime_datetimes=False).isoformat(), tz="UTC")
                if stamp.year != 2024:
                    continue
                mode = text(ds["DATA_MODE"][j])
                modes = {}
                if "PARAMETER_DATA_MODE" in ds.variables and "STATION_PARAMETERS" in ds.variables:
                    for param, m in zip(ds["STATION_PARAMETERS"][j], ds["PARAMETER_DATA_MODE"][j]):
                        modes.setdefault(text(param), text(m))
                arrays = {}
                for k in ("PRES", "TEMP"):
                    key = k + ("_ADJUSTED" if modes.get(k, mode) in ("A", "D") else "")
                    if key not in ds.variables or key+"_QC" not in ds.variables:
                        raise KeyError(f"Missing {key} data or QC flags in {path.name}")
                    v = ds[key][j, :].astype(float).filled(np.nan)
                    qc = np.ma.filled(ds[key+"_QC"][j, :], b" ")
                    arrays[k] = np.where(np.isin(qc, [b"1", b"2"]), v, np.nan)
                pres, temp = arrays["PRES"], arrays["TEMP"]
                ok = np.flatnonzero((pres >= 0) & (pres <= 5) & (temp >= -2.5) & (temp <= 40))
                if not len(ok):
                    continue
                level = ok[np.argmin(pres[ok])]
                cycle = number(ds["CYCLE_NUMBER"][j])
                yield dict(platform=text(ds["PLATFORM_NUMBER"][j]), cycle=int(cycle) if np.isfinite(cycle) else -1,
                           direction=text(ds["DIRECTION"][j]), data_mode=mode, profile_time_utc=stamp,
                           latitude=lat[j], longitude=lon[j], pressure_dbar=float(pres[level]),
                           reference_temperature_C=float(temp[level]))


def match(profiles):
    """Input must already pass position, time and measurement QC."""
    x = profiles.copy()
    if not len(x):
        raise ValueError("No qualifying regional profiles")
    x["profile_time_utc"] = pd.to_datetime(x.profile_time_utc, utc=True, format="mixed")
    x = x.loc[x.profile_time_utc.dt.year.eq(2024) & x.pressure_dbar.between(0, 5) &
              x.reference_temperature_C.between(-2.5, 40) & x.latitude.between(30, 40, inclusive="left") &
              x.longitude.between(140, 150, inclusive="left")].copy()
    x["rounded_time"] = x.profile_time_utc.dt.round("s")
    x["priority"] = x.data_mode.map({"D": 0, "A": 1, "R": 2}).fillna(3)
    x = x.sort_values(["priority", "pressure_dbar"]).drop_duplicates(
        ["platform", "cycle", "direction", "rounded_time"])
    days, lat, lon, role = grid()
    ocean = oceans()
    x["match_date"] = x.profile_time_utc.dt.strftime("%Y-%m-%d")
    x = x[x.match_date.isin(days)].sort_values("profile_time_utc").reset_index(drop=True)
    if not len(x):
        raise ValueError("No matching 2024 dates")
    t = pd.Index(days).get_indexer(x.match_date)
    a, b = x.latitude.to_numpy(), x.longitude.to_numpy()
    y = abs(lat.astype(float)[None, :] - a[:, None]).argmin(1)
    z = abs(lon.astype(float)[None, :] - b[:, None]).argmin(1)
    p, q, u, v = map(np.deg2rad, (a, b, lat[y].astype(float), lon[z].astype(float)))
    h = np.sin((p-u)/2)**2 + np.cos(p)*np.cos(u)*np.sin((q-v)/2)**2
    distance = 2 * 6371.0088 * np.arcsin(np.sqrt(h))
    keep = ocean[t, y, z] & (distance <= 2.) & (role[t, y, z] != 1)
    out = pd.DataFrame(dict(platform=x.platform, cycle=x.cycle, direction=x.direction,
                            profile_time_utc=x.profile_time_utc, pressure_dbar=x.pressure_dbar,
                            argo_latitude=a, argo_longitude=b, match_date=x.match_date,
                            time=pd.to_datetime(x.match_date)+pd.Timedelta(hours=12),
                            grid_y=y, grid_x=z, latitude=lat[y], longitude=lon[z],
                            distance_km=distance, role=role[t, y, z],
                            reference_temperature_C=x.reference_temperature_C))
    return out.loc[keep].reset_index(drop=True)


STAT = ["n", "sum_y", "sum_y2", "sum_p", "sum_p2", "sum_yp", "sum_e", "sum_e2", "sum_ae"]


def float_totals(frame):
    y = frame.reference_temperature_C.to_numpy(float)
    p = frame.mean_C.to_numpy(float)
    if len(y) == 0 or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("No complete scores")
    err = p-y
    s = np.column_stack([np.ones_like(y), y, y*y, p, p*p, y*p, err, err*err, abs(err)])
    codes, keys = pd.factorize(frame.platform.astype(str), sort=True)
    totals = np.zeros((len(keys), s.shape[1]))
    np.add.at(totals, codes, s)
    return pd.DataFrame(totals, columns=STAT)


def scores(totals, draws=20000, seed=20261213):
    blocks = totals[STAT].to_numpy(float)
    def calc(tab):
        _, y, yy, p, pp, yp, bias, mse, mae = (tab/tab[:, :1]).T
        den = np.sqrt(np.maximum((yy-y*y)*(pp-p*p), 0))
        r = np.divide(yp-y*p, den, out=np.full_like(den, np.nan), where=den > 0)
        return np.column_stack((np.sqrt(mse), mae, bias, r))
    rng = np.random.default_rng(seed)
    k = len(blocks)
    point = calc(blocks.sum(0, keepdims=True))[0]
    out = pd.DataFrame({"metric":["RMSE_C", "MAE_C", "bias_C", "Pearson_r"], "estimate":point})
    if k > 1:
        boot = []
        for start in range(0, draws, 500):
            i = rng.integers(0, k, size=(min(draws-start, 500), k))
            freq = np.zeros_like(i, dtype=float)
            np.add.at(freq, (np.arange(len(i))[:, None], i), 1)
            boot.append(calc(freq @ blocks))
        out["low95"], out["high95"] = np.nanquantile(np.vstack(boot), [.025, .975], axis=0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--reference", action="store_true")
    g.add_argument("--raw", help="Directory of daily GDAC multi-profile .nc files")
    g.add_argument("--profiles", help="CSV after QC. See docs/ARGO.md for schema.")
    ap.add_argument("--output", help="New directory for matchups and scores")
    ap.add_argument("--checkpoint", help="Optional single-device NPZ model")
    ap.add_argument("--native", action="store_true")
    args = ap.parse_args()
    if args.reference:
        tab = pd.read_csv(ROOT / "reference/argo_float_totals.csv", float_precision="round_trip")
        print(f"{int(tab.n.sum())} profiles, {len(tab)} float blocks")
    else:
        from .model import load, predictor, CHECKPOINT
        frame = (pd.DataFrame(read_profiles(args.raw)) if args.raw else
                 pd.read_csv(args.profiles, dtype={"platform":str}, float_precision="round_trip"))
        sites = match(frame)
        print(len(sites), "profiles,", sites.platform.nunique(), "floats,", sites.match_date.nunique(), "days")
        sites["mean_C"] = predictor(load(args.checkpoint or CHECKPOINT), replay=not args.native)(sites)[:, 0]
        tab = float_totals(sites)
    summary = scores(tab)
    print(summary.round(6).to_string(index=False))
    if args.output:
        folder = Path(args.output)
        folder.mkdir(parents=True, exist_ok=False)
        if not args.reference:
            sites.to_csv(folder/"matches.csv", index=False)
        summary.to_csv(folder/"scores.csv", index=False)


if __name__ == "__main__":
    main()
