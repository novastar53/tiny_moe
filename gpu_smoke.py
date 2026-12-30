#!/usr/bin/env python
"""Run two synthetic Tiny MoE training steps with GPU Flash Attention."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from utils import create_sharded_model, step_fn, training_transform


def _run_steps(config: Config, mesh: jax.sharding.Mesh) -> list[dict]:
    """Exercise the training path with one full sequence per device."""
    if config.n_experts % mesh.size:
        raise ValueError("The device count must divide the number of experts")
    model = create_sharded_model(config, mesh, nnx.Rngs(default=1337, gate_noise=42))
    model.train(add_noise=False, load_balance_loss=True, z_loss=True)
    tx, _ = training_transform(model, max_lr=8e-3, warmup_steps=100)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    sharding = jax.sharding.NamedSharding(mesh, config.expert_partition_spec)
    rng = np.random.default_rng(1337)
    metrics = []
    # Both output projections start at zero. The second step propagates
    # gradients through the projections updated on the first step.
    for step in (1, 2):
        tokens = rng.integers(
            config.vocab_size,
            size=(mesh.size, config.block_size + 1),
            dtype=np.uint16,
        )
        x = jax.device_put(tokens[:, :-1], sharding)
        y = jax.device_put(tokens[:, 1:], sharding)
        start = perf_counter()
        result = step_fn(model, optimizer, x, y, return_routing=True)
        jax.block_until_ready((result, nnx.state(model), nnx.state(optimizer)))
        seconds = perf_counter() - start
        loss, ce, balance, z_loss, routing = jax.device_get(result)
        row = {
            "step": step,
            "seconds": seconds,
            "loss": float(loss),
            "cross_entropy": float(ce),
            "load_balance_loss": float(balance),
            "z_loss": float(z_loss),
            "overflow": float(routing["overflow"].mean()),
        }
        if not all(math.isfinite(v) for v in row.values()):
            raise FloatingPointError(f"Non-finite metrics at step {step}: {row}")
        if int(optimizer.step.value) != step:
            raise RuntimeError(f"Optimizer did not advance to step {step}")
        print(json.dumps(row), flush=True)
        metrics.append(row)

    params = nnx.state(model, nnx.Param)
    if not _all_finite(params):
        raise FloatingPointError("Non-finite model parameters after update")
    block = model.h[0]
    if not jnp.any(block.attn.wproj.kernel.value) or not jnp.any(
        block.moe.w_proj.value
    ):
        raise RuntimeError("Attention or expert output projection did not update")
    return metrics


@jax.jit
def _all_finite(params: nnx.State) -> jax.Array:
    return jnp.stack([jnp.isfinite(p).all() for p in jax.tree.leaves(params)]).all()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--layers", type=int, default=2, help="Transformer layers (default 2)"
    )
    args = parser.parse_args()
    if not 1 <= args.layers <= Config.n_layer:
        parser.error(f"--layers must be between 1 and {Config.n_layer}")
    output = args.output_dir / "gpu_smoke.json"
    if output.exists():
        parser.error(f"Refusing to overwrite {output}")
    config = Config(n_layer=args.layers)
    if jax.default_backend() != "gpu" or config.sdpa_implementation != "flash_attn_jax":
        parser.error("GPU smoke test requires CUDA and Flash Attention")
    mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "run_id": os.environ.get("REX_RUN_ID"),
        "jax_version": jax.__version__,
        "devices": [d.device_kind for d in mesh.devices.flat],
        "attention": config.sdpa_implementation,
        "window_size": config.window_size,
        "dtype": jnp.dtype(config.dtype).name,
        "layers": config.n_layer,
        "head_dim": config.n_embed // config.n_head,
        "block_size": config.block_size,
        "batch_size": mesh.size,
        "vocab_size": config.vocab_size,
    }
    print(json.dumps(report), flush=True)
    with mesh, jax.default_matmul_precision("BF16_BF16_F32"):
        report["steps"] = _run_steps(config, mesh)
    report["status"] = "passed"
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"GPU smoke test passed. Report saved to {output}")


if __name__ == "__main__":
    main()
