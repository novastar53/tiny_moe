#!/usr/bin/env python
"""Smoke test or benchmark synthetic Tiny MoE training with GPU Flash Attention."""

import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from config import Config, TrainerConfig
from model_sharding import sharding_summary
from training_checks import all_finite
from utils import create_training_state, step_fn


WARMUP_STEPS = 2


def _run_steps(
    config: Config,
    mesh: jax.sharding.Mesh,
    *,
    remat: bool = Config.default_remat_experts,
    batch_per_device: int = 1,
    timed_steps: int = 0,
) -> dict:
    """Run the smoke test or warm up and time ordinary training updates."""
    smoke = timed_steps == 0
    trainer = TrainerConfig(mB=batch_per_device * mesh.size, T=config.block_size)
    optimizer_options = trainer.optimizer_options()
    if smoke:
        # Exercise the zero-initialized projections with a short LR warmup.
        optimizer_options["warmup_steps"] = 100
    model, optimizer, _ = create_training_state(
        config, mesh, seed=1337, **optimizer_options
    )
    model.train(
        add_noise=False, load_balance_loss=True, z_loss=True, remat_experts=remat
    )
    layout = sharding_summary(model, optimizer)
    print(json.dumps({"sharding": layout}), flush=True)
    sharding = jax.sharding.NamedSharding(mesh, config.expert_partition_spec)
    rng = np.random.default_rng(1337)
    metrics = []
    # Both output projections start at zero. The second step propagates
    # gradients through the projections updated on the first step.
    for step in range(1, WARMUP_STEPS + timed_steps + 1):
        tokens = rng.integers(
            config.vocab_size,
            size=(trainer.mB, trainer.T + 1),
            dtype=np.uint16,
        )
        x = jax.device_put(tokens[:, :-1], sharding)
        y = jax.device_put(tokens[:, 1:], sharding)
        # Exclude host-to-device transfer from the synchronized step time.
        jax.block_until_ready((x, y))
        start = perf_counter()
        # Warm up the same static JIT variant that the benchmark measures.
        result = step_fn(model, optimizer, x, y, return_routing=smoke)
        jax.block_until_ready((result, optimizer.step.value))
        seconds = perf_counter() - start
        values = jax.device_get(result)
        loss, ce, balance, z_loss = values[:4]
        row = {
            "step": step,
            "seconds": seconds,
            "loss": float(loss),
            "cross_entropy": float(ce),
            "load_balance_loss": float(balance),
            "z_loss": float(z_loss),
        }
        if smoke:
            row["overflow"] = float(values[4]["overflow"].mean())
        if not all(math.isfinite(v) for v in row.values()):
            raise FloatingPointError(f"Non-finite metrics at step {step}: {row}")
        if int(optimizer.step.value) != step:
            raise RuntimeError(f"Optimizer did not advance to step {step}")
        print(json.dumps(row), flush=True)
        metrics.append(row)

    report = {"steps": metrics, "sharding": layout}
    if timed_steps:
        # Capture the allocator peaks before checking the parameter arrays.
        report["benchmark"] = _summary(
            metrics, batch_per_device * config.block_size, mesh
        )
        report["benchmark"]["optimizer"] = optimizer_options
    params = nnx.state(model, nnx.Param)
    if not all_finite(params):
        raise FloatingPointError("Non-finite model parameters after update")
    block = model.h[0]
    if not jnp.any(block.attn.wproj.kernel.value) or not jnp.any(
        block.moe.w_proj.value
    ):
        raise RuntimeError("Attention or expert output projection did not update")
    return report


def _summary(
    steps: list[dict], tokens_per_device: int, mesh: jax.sharding.Mesh
) -> dict:
    measured = steps[WARMUP_STEPS:]
    seconds = sum(row["seconds"] for row in measured)
    return {
        "warmup_steps": WARMUP_STEPS,
        "timed_steps": len(measured),
        "mean_step_ms": 1000 * seconds / len(measured),
        "tokens_per_second": mesh.size * tokens_per_device * len(measured) / seconds,
        "peak_bytes_in_use": [
            (device.memory_stats() or {}).get("peak_bytes_in_use")
            for device in mesh.devices.flat
        ],
    }


def _run_gpu(output: Path, args: argparse.Namespace, remat: bool) -> None:
    config = Config(n_layer=args.layers)
    if jax.default_backend() != "gpu" or config.sdpa_implementation != "flash_attn_jax":
        raise SystemExit("GPU training checks require CUDA and Flash Attention")
    mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
    output.parent.mkdir(parents=True, exist_ok=True)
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
        "batch_size": args.batch_per_device * mesh.size,
        "vocab_size": config.vocab_size,
        "remat_experts": remat,
    }
    print(json.dumps(report), flush=True)
    with mesh, jax.default_matmul_precision("BF16_BF16_F32"):
        report.update(
            _run_steps(
                config,
                mesh,
                remat=remat,
                batch_per_device=args.batch_per_device,
                timed_steps=args.benchmark_steps or 0,
            )
        )
    if args.benchmark_steps:
        print(f"remat_experts={remat} {json.dumps(report['benchmark'])}", flush=True)
    report["status"] = "passed"
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"GPU training checks passed. Report saved to {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        help="Compare both modes with this many timed steps each after two warmups",
    )
    parser.add_argument(
        "--layers",
        type=int,
        help="Defaults to 2 for smoke, full depth for benchmarking",
    )
    parser.add_argument("--batch-per-device", type=int, default=1)
    args = parser.parse_args()
    if args.benchmark_steps is not None and args.benchmark_steps < 1:
        parser.error("--benchmark-steps must be positive")
    if args.batch_per_device < 1:
        parser.error("--batch-per-device must be positive")
    if args.layers is None:
        args.layers = Config.n_layer if args.benchmark_steps else 2
    if not 1 <= args.layers <= Config.n_layer:
        parser.error(f"--layers must be between 1 and {Config.n_layer}")

    if not args.benchmark_steps:
        output = args.output_dir / "gpu_smoke.json"
        if output.exists():
            parser.error(f"Refusing to overwrite {output}")
        _run_gpu(output, args, Config.default_remat_experts)
        return

    # Each JAX allocator records a process-lifetime high-water mark. Start
    # fresh and release the first process's GPU buffers before the next run.
    runs = [
        (True, args.output_dir / "remat_on.json"),
        (False, args.output_dir / "remat_off.json"),
    ]
    for _, output in runs:
        if output.exists():
            parser.error(f"Refusing to overwrite {output}")
    context = multiprocessing.get_context("spawn")
    for remat, output in runs:
        worker = context.Process(target=_run_gpu, args=(output, args, remat))
        worker.start()
        worker.join()
        if worker.exitcode != 0:
            raise SystemExit(f"remat_experts={remat} failed (exit {worker.exitcode})")


if __name__ == "__main__":
    main()
