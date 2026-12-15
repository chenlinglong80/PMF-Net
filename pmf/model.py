"""Model construction, numeric checkpoint I/O and distributional prediction."""
import json
from pathlib import Path

import numpy as np
from bayesnf.spatiotemporal import BayesianNeuralFieldMAP
from tensorflow_probability.substrates.jax.internal.structural_tuple import structtuple

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/disk15.json").read_text(encoding="utf8"))
CHECKPOINT = ROOT / "checkpoints/pmf_disk15_m4.npz"
FEATURES = CONFIG["model"]["feature_cols"]


def build(settings=None):
    spec = dict(settings or CONFIG["model"])
    spec["interactions"] = [tuple(pair) for pair in spec["interactions"]]
    return BayesianNeuralFieldMAP(**spec)


def save(model, path):
    """Only arrays and plain JSON are serialized. Device and ensemble axes are preserved."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = {k: getattr(model, k) for k in CONFIG["model"]}
    handler = model.data_handler
    data = {f"param_{i}": np.asarray(v) for i, v in enumerate(model.params_)}
    for name in ("mu_", "std_", "time_min_", "time_scale_"):
        data[name] = np.asarray(getattr(handler, name))
    data.update(settings=json.dumps(spec), fields=np.asarray(model.params_._fields),
                loss=np.asarray(model.losses_))
    with path.open("xb") as f:
        np.savez_compressed(f, **data)


def load(path=CHECKPOINT):
    with np.load(path, allow_pickle=False) as z:
        model = build(json.loads(z["settings"].item()))
        names = z["fields"].tolist()
        params = [z[f"param_{i}"] for i in range(len(names))]
        if any(p.shape[0] != 1 or not np.isfinite(p).all() for p in params):
            raise ValueError("Use a single-device, finite checkpoint.")
        model.params_ = structtuple(names)(*params)
        model.losses_ = z["loss"]
        for name in ("mu_", "std_", "time_min_", "time_scale_"):
            val = z[name]
            setattr(model.data_handler, name, val.item() if val.ndim == 0 else val)
    return model


def predictor(model, replay=True):
    """Compile once. The CPU replay path approximates the archived numerical precision.

    Only the operands of the two hidden-layer products are truncated. The native
    path leaves Flax unchanged. Both compute equal-weight Gaussian mixtures.
    """
    from contextlib import nullcontext
    from functools import partial
    from unittest.mock import patch
    import jax
    import jax.numpy as jnp
    from bayesnf import inference

    def hidden_dot(lhs, rhs, *args, **kwargs):
        if rhs.shape[-1] != 1:
            bits = jnp.uint32(0xffffe000)
            lhs = (lhs.view(jnp.uint32) & bits).view(jnp.float32)
            rhs = (rhs.view(jnp.uint32) & bits).view(jnp.float32)
        return jax.lax.dot_general(lhs, rhs, *args, **kwargs)

    size = 2048
    nn = inference.models.nn
    replacement = patch.object(nn, "Dense", partial(nn.Dense, dot_general=hidden_dot))
    with replacement if replay else nullcontext():
        args = model._model_args((size, len(FEATURES)))
        inner = inference._make_forecast_inner(args, inference.models.LikelihoodDist.NORMAL)
        members = jax.vmap(inner, in_axes=(0, None))
        parameters = jax.tree_util.tree_map(lambda leaf: leaf[0], model.params_)

        @jax.jit
        def tile(params, coords):
            mu, sigma = members(params, coords)
            lo, hi = inference._get_percentile_normal(
                mu, sigma, (.025, .975), (0,), approximate=False)
            return mu, lo, hi

        run = tile.lower(parameters, np.zeros((size, 3), np.float32)).compile()

    def predict(frame):
        if len(frame) == 0:
            raise ValueError("No coordinates supplied.")
        coords = model.data_handler.get_test(frame[FEATURES].copy()).astype(np.float32)
        if not np.isfinite(coords).all():
            raise ValueError("Check the time, latitude and longitude columns.")
        out = np.empty((len(frame), 3), dtype=np.float64)
        for i in range(0, len(frame), size):
            x = coords[i:i+size]
            n = len(x)
            mu, lo, hi = run(parameters, np.pad(x, ((0, size-n), (0, 0)), mode="edge"))
            out[i:i+n] = np.column_stack((np.asarray(mu)[:, :n].mean(0, dtype=float),
                                           np.asarray(lo)[:n], np.asarray(hi)[:n]))
        if not np.isfinite(out).all() or np.any(out[:, 2] < out[:, 1]):
            raise ArithmeticError("Invalid predictive distribution.")
        return out
    return predict
