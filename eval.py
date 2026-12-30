"""Evaluate a Tiny MoE checkpoint on the FineWeb validation shard."""

import argparse
import csv
import math
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import flax.nnx as nnx
import jax
import numpy as np

from dataloader import HuggingfaceDataLoader
from inference import load_model_with_step, model_mesh
from tiny_moe import Tiny_MoE
from utils import loss_fn


DATA_DIR = Path("datasets/fineweb-edu/fineweb100B")


@partial(jax.jit, static_argnums=0)
def _score_batch(
    graph: nnx.GraphDef, state: nnx.State, x: jax.Array, y: jax.Array
) -> dict:
    model = nnx.merge(graph, state)
    model.eval(add_noise=False, load_balance_loss=False, z_loss=False)
    _, (ce, _, _, routing) = loss_fn(model, x, y, return_routing=True)
    return {"cross_entropy": ce, **routing}


@jax.jit
def _accumulate(totals: dict, batch: dict) -> dict:
    return jax.tree.map(jax.numpy.add, totals, batch)


def _routing_summary(
    requested: np.ndarray,
    accepted: np.ndarray,
    unrouted: float,
    entropy: float,
    top_k_mass: float,
) -> dict:
    # A route and a token have different denominators for top-k > 1.
    total = int(accepted.sum())
    return {
        "overflow": 1 - total / int(requested.sum()),
        "unrouted": float(unrouted),
        "entropy": float(entropy),
        "top_k_mass": float(top_k_mass),
        "requested": requested.tolist(),
        "accepted": accepted.tolist(),
        "utilization": (accepted / max(total, 1)).tolist(),
    }


def evaluate(
    model: Tiny_MoE,
    *,
    data_dir: Path = DATA_DIR,
    num_batches: int = 50,
    batch_size: int = 8,
    download: bool = True,
) -> dict:
    """Score fixed-size batches from offset zero, independent of training cursors."""
    if num_batches < 1 or batch_size < 1:
        raise ValueError("num_batches and batch_size must be positive")
    length = model.config.block_size
    loader = HuggingfaceDataLoader(
        dirpath=str(data_dir),
        batch_size=batch_size,
        block_size=length,
        device_rank=1,
        label="val",
        quiet=True,
        download=download,
    )
    # Adjacent batches share one token. Only the final target needs extra space.
    stride = batch_size * length
    available = (loader.shard_size - 1) // stride
    if num_batches > available:
        raise ValueError(
            f"Requested {num_batches} batches, but only {available} fit before "
            "the validation shard wraps. Reduce --num-batches or --batch-size."
        )
    if loader.shard[: num_batches * stride + 1].max() >= model.config.vocab_size:
        raise ValueError("Validation tokens exceed the model vocabulary")

    mesh = model_mesh(model)
    spec = (
        jax.sharding.PartitionSpec("devices")
        if batch_size % mesh.size == 0
        else jax.sharding.PartitionSpec()
    )
    sharding = jax.sharding.NamedSharding(mesh, spec)
    graph, state = nnx.split(model)
    totals = None
    with mesh, jax.default_matmul_precision("BF16_BF16_F32"):
        for _ in range(num_batches):
            x, y = loader()
            # Remove only the loader's leading device dimension, even for B=1.
            batch = _score_batch(
                graph,
                state,
                jax.device_put(x[0], sharding),
                jax.device_put(y[0], sharding),
            )
            totals = batch if totals is None else _accumulate(totals, batch)

    totals = jax.device_get(totals)
    ce = float(totals["cross_entropy"]) / num_batches
    if not math.isfinite(ce):
        raise ValueError("Non-finite validation cross-entropy")
    requested = totals["requested"].astype(np.int64)
    accepted = totals["accepted"].astype(np.int64)
    means = [totals[k] / num_batches for k in ("unrouted", "entropy", "top_k_mass")]
    return {
        "tokens": num_batches * batch_size * length,
        "cross_entropy": ce,
        "perplexity": math.exp(ce),
        **_routing_summary(
            requested.sum(axis=0), accepted.sum(axis=0), *(v.mean() for v in means)
        ),
        "layers": [
            _routing_summary(requested[i], accepted[i], *(v[i] for v in means))
            for i in range(model.config.n_layer)
        ],
    }


def _write_csv(output: Path, metadata: dict, metrics: dict) -> None:
    counts = ("requested", "accepted", "utilization")
    fields = [
        *metadata,
        "layer",
        "tokens",
        "cross_entropy",
        "perplexity",
        "overflow",
        "unrouted",
        "entropy",
        "top_k_mass",
        *(f"{name}_{i}" for name in counts for i in range(len(metrics["requested"]))),
    ]
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for layer, stats in [("all", metrics), *enumerate(metrics["layers"])]:
            row = {**metadata, "layer": layer, "tokens": metrics["tokens"]}
            for name, value in stats.items():
                if name in counts:
                    row.update({f"{name}_{i}": v for i, v in enumerate(value)})
                elif name != "layers":
                    row[name] = value
            writer.writerow(row)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Run checkpoint directory"
    )
    parser.add_argument(
        "--step", type=int, help="Retained step, otherwise latest complete"
    )
    parser.add_argument(
        "--num-batches", type=_positive, default=50, help="Validation batches"
    )
    parser.add_argument(
        "--batch-size",
        type=_positive,
        default=8,
        help="Sequences per batch across all devices",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="FineWeb shard directory"
    )
    parser.add_argument(
        "--no-download", action="store_true", help="Require a local validation shard"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New CSV path, otherwise a timestamped file in the current directory",
    )
    args = parser.parse_args()
    try:
        if args.output is not None:
            if args.output.exists():
                raise FileExistsError(f"Output already exists: {args.output}")
            if not args.output.parent.is_dir():
                raise FileNotFoundError(
                    f"Missing output directory: {args.output.parent}"
                )
        model, step = load_model_with_step(args.checkpoint, step=args.step)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = args.output or Path(f"eval_step_{step}_{stamp}.csv")
        metrics = evaluate(
            model,
            data_dir=args.data_dir,
            num_batches=args.num_batches,
            batch_size=args.batch_size,
            download=not args.no_download,
        )
        metadata = dict(
            checkpoint=args.checkpoint.expanduser().resolve(),
            step=step,
            data_dir=args.data_dir.resolve(),
            num_batches=args.num_batches,
            batch_size=args.batch_size,
            block_size=model.config.block_size,
        )
        _write_csv(output, metadata, metrics)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"Step {step} | {metrics['tokens']:,} validation tokens")
    print(
        f"Cross-entropy {metrics['cross_entropy']:.6f} nats/token | Perplexity {metrics['perplexity']:.4f}"
    )
    print(
        f"Overflow {metrics['overflow']:.2%} | Unrouted {metrics['unrouted']:.2%} | "
        f"Router entropy {metrics['entropy']:.4f} nats | Top-k mass {metrics['top_k_mass']:.2%}"
    )
    print(
        "Accepted route shares by expert",
        " ".join(f"{i}={share:.2%}" for i, share in enumerate(metrics["utilization"])),
    )
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
