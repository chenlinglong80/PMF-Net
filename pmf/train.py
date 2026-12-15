"""Fit PMF-Net with the main model configuration and optional GPU profiling."""
import argparse
import json
import time
from pathlib import Path

import jax
import pandas as pd

from .model import CONFIG, FEATURES, build, save


def train(source, output, epochs=None, batch_size=None, profile=False, smoke=False):
    where = Path(output)
    if where.exists() or where.with_suffix(".json").exists():
        raise FileExistsError(f"Choose a new checkpoint filename: {where}")
    if jax.device_count() != 1:
        raise ValueError("Select one device to match the reference fit.")
    table = pd.read_csv(source, usecols=FEATURES+["sst"], parse_dates=["time"])
    table = table[FEATURES+["sst"]]
    if table.isna().any().any() or table.time.nunique() < 2:
        raise ValueError("Supply complete data spanning at least two dates.")
    settings = dict(CONFIG["training"])
    if smoke:
        if epochs is not None or batch_size is not None or profile:
            raise ValueError("Run the smoke test without other overrides.")
        settings.update(num_epochs=1, batch_size=32)
    if epochs is not None:
        settings["num_epochs"] = epochs
    if batch_size is not None:
        settings["batch_size"] = batch_size
    if settings["num_epochs"] < 1 or not 1 <= settings["batch_size"] <= len(table):
        raise ValueError("Require positive epoch count and batch size <= row count.")
    model = build()
    args = dict(settings, seed=jax.random.PRNGKey(settings["seed"]))
    print(f"Training on {len(table):,} observations. Settings: {settings}", flush=True)
    start = time.perf_counter()
    if profile:
        from .pmf_profile import fit_with_peak
        model = fit_with_peak(model, table, **args)
    else:
        model = model.fit(table, **args)
    jax.block_until_ready((model.params_, model.losses_))
    duration = time.perf_counter() - start
    save(model, where)
    details = dict(training=settings, rows=len(table), fit_seconds=duration, smoke=smoke,
                   device=str(jax.devices()[0].device_kind))
    where.with_suffix(".json").write_text(json.dumps(details, indent=2), encoding="utf8")
    print(f"Checkpoint: {where}. Elapsed: {duration:.2f} s")
    return model


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", help="Prepared joint training CSV")
    cli.add_argument("output", help="New .npz file")
    cli.add_argument("--epochs", type=int)
    cli.add_argument("--batch-size", type=int)
    cli.add_argument("--profile", action="store_true", help="Monitor a single NVIDIA GPU")
    cli.add_argument("--smoke", action="store_true", help="One epoch, 32 rows per batch")
    train(**vars(cli.parse_args()))
