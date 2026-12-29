"""Compare padded and grouped MoE forward/backward on a single device."""

import argparse
from statistics import median
from time import perf_counter

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from modules.moe import MoE


def grouped_forward(layer: MoE, x):
    """Benchmark only. Sort the same causal routes and retain their capacity mask."""
    b, t, width = x.shape
    cfg = layer.config
    probs = jax.nn.softmax(layer.router_gate(x))
    weights, positions, ids = jax.vmap(layer.route)(probs)
    valid = positions < layer.expert_capacity(t)
    flat = ids.ravel()
    order = jnp.argsort(flat)
    groups = jnp.bincount(flat, length=cfg.n_experts)
    experts = flat[order]
    # Keep a static B*T*K rows. Overflow rows are masked on return.
    tokens = x.reshape(-1, width)[order // cfg.expert_top_k]

    def linear(a, kernel, bias):
        out = jax.lax.ragged_dot(a, kernel.value.astype(x.dtype), groups)
        if bias is not None:
            out = out + bias.value[experts, 0].astype(x.dtype)
        return out

    g = linear(tokens, layer.w_gate, getattr(layer, "b_gate", None))
    h = linear(tokens, layer.w_fc, getattr(layer, "b_fc", None))
    y = linear(jax.nn.relu(g) ** 2 * h, layer.w_proj, getattr(layer, "b_proj", None))
    restored = jnp.zeros_like(y).at[order].set(y).reshape(b, t, cfg.expert_top_k, width)
    return (
        (jnp.where(valid, weights, 0)[..., None] * restored).sum(axis=2).astype(x.dtype)
    )


def make_step(forward):
    def objective(layer, inputs, cotangent):
        y = forward(layer, inputs)
        return (y.astype(jnp.float32) * cotangent).sum(), y

    return nnx.jit(nnx.value_and_grad(objective, argnums=(0, 1), has_aux=True))


def benchmark(steps: int, dtype):
    config = Config(
        dtype=dtype,
        n_embed=64,
        n_glu_hidden=192,
        block_size=128,
        expert_load_factor=1.25,
        moe_bias=True,
    )
    layer = MoE(config, nnx.Rngs(default=7))
    # Nonzero output weights exercise gradients throughout the expert and router.
    layer.w_proj.value = 0.02 * jax.random.normal(jax.random.key(2), layer.w_proj.shape)
    shape = (4, config.block_size, config.n_embed)
    inputs = jax.random.normal(jax.random.key(3), shape, dtype=config.dtype)
    cotangent = jax.random.normal(jax.random.key(4), shape)
    args = (layer, inputs, cotangent)
    functions = [make_step(lambda m, x: m(x)["y"]), make_step(grouped_forward)]
    outputs = [jax.block_until_ready(step(*args)) for step in functions]
    # The reductions accumulate in different orders. Check each tensor as a
    # whole so that individual near-zero gradients do not dominate the error.
    errors = []
    for a, b in zip(*(jax.tree.leaves(o) for o in outputs), strict=True):
        a, b = np.asarray(a, float), np.asarray(b, float)
        errors.append(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-8))
    limit = 0.02 if dtype == jnp.bfloat16 else 1e-5
    if not np.isfinite(errors).all() or max(errors) > limit:
        raise ValueError(f"Output or gradient mismatch: {errors}")
    print(f"Maximum per-tensor relative L2 error: {max(errors):.3g}")

    timings = [[], []]
    for i in range(steps):
        for index in (i % 2, 1 - i % 2):
            start = perf_counter()
            jax.block_until_ready(functions[index](*args))
            timings[index].append(1000 * (perf_counter() - start))
    print(
        f"{jax.default_backend()} single-device {jnp.dtype(dtype)}, input {shape}, {steps} samples"
    )
    for name, samples in zip(("padded", "grouped"), timings):
        print(f"{name} median forward + backward: {median(samples):.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--fp32", action="store_true", help="Run a higher-precision comparison"
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    with jax.sharding.Mesh(jax.devices()[:1], ["devices"]):
        benchmark(args.steps, jnp.float32 if args.fp32 else jnp.bfloat16)
