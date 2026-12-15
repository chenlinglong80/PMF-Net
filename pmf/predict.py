"""Run a frozen checkpoint at arbitrary native (time, latitude, longitude) positions."""
import argparse
from pathlib import Path

import pandas as pd

from .model import CHECKPOINT, CONFIG, load, predictor


def run(source, output, checkpoint=CHECKPOINT, native=False):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output file: {output}")
    output.parent.mkdir(exist_ok=True, parents=True)
    predict = predictor(load(checkpoint), replay=not native)
    count = 0
    tmp = output.with_suffix(output.suffix + ".part")
    with tmp.open("x", encoding="utf8", newline="") as f:
        for block in pd.read_csv(source, chunksize=CONFIG["evaluation"]["batch_size"],
                                 parse_dates=["time"], float_precision="round_trip"):
            block[["mean_C", "lower_C", "upper_C"]] = predict(block)
            block.to_csv(f, index=False, header=count == 0)
            count += len(block)
    if count == 0:
        raise ValueError("Empty input.")
    tmp.rename(output)
    print(f"Predicted {count:,} points -> {output}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source")
    cli.add_argument("output")
    cli.add_argument("--checkpoint", default=CHECKPOINT)
    cli.add_argument("--native", action="store_true", help="Use unmodified dense products.")
    run(**vars(cli.parse_args()))
