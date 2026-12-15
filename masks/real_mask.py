"""Rebuild the separate observed-pattern holdout on the same 362 daily grids."""
from pathlib import Path
import argparse
import csv
import numpy as np

HERE = Path(__file__).resolve().parent


def donor_for(day, pool):
    choices = [x for x in pool if x != day]
    seq = np.random.SeedSequence([20261127, int(day.replace("-", ""))])
    rng = np.random.Generator(np.random.PCG64(seq))
    return choices[rng.integers(len(choices))]


def regenerate():
    with np.load(HERE/"fixed_masks.npz", allow_pickle=False) as f:
        dates, valid = f["dates"].astype(str), f["split_role"] > 0
    with np.load(HERE/"ocean_packed.npz", allow_pickle=False) as f:
        packed = f["packed"]
    with (HERE/"real_mask_pairs.csv").open(encoding="utf8") as f:
        ledger = list(csv.DictReader(f))
    if len(dates) != len(ledger):
        raise ValueError("Daily ledger length mismatch")
    days = list(dates)
    indices = {day: i for i, day in enumerate(days)}
    for i, (day, row) in enumerate(zip(days, ledger)):
        src = donor_for(day, days)
        if row["donor_date"] != src or row["target_date"] != day:
            raise ValueError(f"Date pairing mismatch on {day}")
        k = indices[src]
        ocean = np.unpackbits(packed[k], axis=1, count=500).astype(bool)
        hide = ocean & ~valid[k]
        role = np.where(valid[i], np.where(hide, 2, 1), 0).astype(np.uint8)
        if ((role == 2).sum() != int(row["withheld_ir"]) or
                (role == 1).sum() != int(row["retained_ir"])):
            raise ValueError(f"Mask count mismatch on {day}")
        yield day, src, role


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, help="Optional new .npz file")
    args = ap.parse_args()
    days, donors, roles = zip(*regenerate())
    print(f"PASS | {len(days)} pairs | {sum(int((r==2).sum()) for r in roles):,} withheld IR")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as f:
            np.savez_compressed(f, target_date=days, donor_date=donors, split_role=np.stack(roles))
