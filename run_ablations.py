"""Paired, single-device byte-language-model pilot on the bundled Panchatantra."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import flax.nnx as nnx
import jax
import numpy as np
import optax

from config import ABLATIONS, Config
from utils import compute_val_loss, create_sharded_model, step_fn, training_transform


CORPUS = (
    Path(__file__).resolve().parent
    / "datasets/panchatantra-ryder/panchatantra-ryder-clean.txt"
)
BATCH = 4
LENGTH = 64
VAL_BATCHES = 32


def batches(data: np.ndarray, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample non-overlapping training windows and fixed held-out windows."""
    split = len(data) * 9 // 10
    size = BATCH * LENGTH
    n_train = (split - 1) // size
    n_val = (len(data) - split - 1) // size
    if not 1 <= steps <= n_train or n_val < VAL_BATCHES:
        raise ValueError(
            f"Need {VAL_BATCHES} validation batches and 1..{n_train} updates"
        )
    starts = np.random.default_rng(seed).permutation(n_train)[:steps] * size
    held_out = split + np.linspace(0, n_val - 1, VAL_BATCHES, dtype=int) * size

    def windows(offsets: np.ndarray) -> np.ndarray:
        return data[offsets[:, None] + np.arange(size + 1)]

    return windows(starts), windows(held_out)


def pair(window: np.ndarray) -> tuple[jax.Array, jax.Array]:
    return (
        jax.device_put(window[:-1].reshape(BATCH, LENGTH).copy()),
        jax.device_put(window[1:].reshape(BATCH, LENGTH).copy()),
    )


def trial(
    config: Config,
    mesh: jax.sharding.Mesh,
    tx: optax.GradientTransformation,
    data: np.ndarray,
    steps: int,
    seed: int,
) -> dict:
    model = create_sharded_model(config, mesh, nnx.Rngs(default=seed, gate_noise=42))
    model.train(add_noise=False, load_balance_loss=True, z_loss=True)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    train, val = batches(data, steps, seed)
    stats = []
    for window in train:
        loss, ce, _, _, routing = step_fn(
            model, optimizer, *pair(window), return_routing=True
        )
        stats.append((loss, ce, routing["overflow"], routing["unrouted"]))

    model.train(add_noise=False, load_balance_loss=False, z_loss=False)
    validation = [compute_val_loss(model, *pair(window))[1] for window in val]
    stats, validation, lambdas = jax.device_get(
        (stats, validation, model.value_residual_lambdas.value)
    )
    losses, train_ce, overflow, unrouted = map(np.asarray, zip(*stats))
    if not np.isfinite(losses).all() or not np.isfinite(validation).all():
        raise FloatingPointError(f"Non-finite loss for seed {seed}")

    return dict(
        seed=seed,
        steps=steps,
        train_bytes=steps * BATCH * LENGTH,
        val_bytes=VAL_BATCHES * BATCH * LENGTH,
        balance_coeff=config.load_balance_loss_coeff,
        z_coeff=config.z_loss_coeff,
        reduction=config.aux_loss_reduction,
        value_mode=config.value_residual_mode,
        val_ce=float(np.mean(validation)),
        train_ce=float(train_ce.mean()),
        overflow=float(overflow.mean()),
        unrouted=float(unrouted.mean()),
        # The first layer supplies the reference values and never uses a lambda.
        lambda_mean=(
            None
            if config.value_residual_mode == "none"
            else float(np.asarray(lambdas[1:], dtype=float).mean())
        ),
    )


def run(output: Path, steps: int, seeds: list[int], variants: list[str]) -> None:
    variants = list(dict.fromkeys(["baseline", *variants]))
    data = np.frombuffer(CORPUS.read_bytes(), dtype=np.uint8).astype(np.uint16)
    mesh = jax.sharding.Mesh(jax.devices()[:1], ["devices"])
    base = dict(
        vocab_size=256,
        block_size=LENGTH,
        n_layer=3,
        n_embed=32,
        n_glu_hidden=64,
        n_head=4,
        n_kv_head=2,
        moe_bias=True,
        expert_load_factor=1.25,
    )
    batches(data, steps, seeds[0])
    with mesh, output.open("x", newline="", encoding="utf-8") as f:
        template = create_sharded_model(
            Config(**base), mesh, nnx.Rngs(default=0, gate_noise=42)
        )
        tx, _ = training_transform(
            template, max_lr=0.008, warmup_steps=max(1, steps // 100)
        )
        writer = None
        baseline = {}
        for name in variants:
            config = Config(**base, **ABLATIONS[name])
            rows = []
            for seed in seeds:
                row = {"variant": name, **trial(config, mesh, tx, data, steps, seed)}
                if name == "baseline":
                    baseline[seed] = row["val_ce"]
                row["delta_val_ce"] = row["val_ce"] - baseline[seed]
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                rows.append(row)
            print(
                f"{name:16} val CE {mean(r['val_ce'] for r in rows):.5f}  "
                f"paired delta {mean(r['delta_val_ce'] for r in rows):+.5f}  "
                f"overflow {mean(r['overflow'] for r in rows):.2%}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New CSV file")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    parser.add_argument(
        "--variants", nargs="+", choices=ABLATIONS, default=list(ABLATIONS)
    )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    if any(seed < 0 or seed > 2**32 - 1 for seed in args.seeds):
        parser.error("Seeds must be unsigned 32-bit integers")
    run(args.output, args.steps, args.seeds, args.variants)
