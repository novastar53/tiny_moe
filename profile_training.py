"""Compile a synthetic training step with and without expert rematerialization."""

import argparse
from collections import Counter
import re
from time import perf_counter

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax

from config import Config
from modules.moe import _expert_mlp, _remat_expert_mlp
from utils import create_sharded_model, make_weight_decay_mask, step_fn, token_loss


def profile_projection():
    """Compile identical single-device loss + gradients with both projection paths."""

    def loss(hidden, weights, labels, *, chunked):
        def project(x):
            return x @ weights.astype(x.dtype).T

        if chunked:
            return token_loss(hidden, labels, 30.0, project=project)
        return token_loss(project(hidden), labels, 30.0)

    inputs = (
        jax.ShapeDtypeStruct((2, 1024, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((8192, 64), jnp.float32),
        jax.ShapeDtypeStruct((2, 1024), jnp.int32),
    )
    grad = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)), static_argnames="chunked")
    for chunked in (False, True):
        compiled = grad.lower(*inputs, chunked=chunked).compile()
        stats = compiled.memory_analysis()
        if stats is not None:
            print(
                f"chunked={chunked}  projection + loss + backward temporary buffers: "
                f"{stats.temp_size_in_bytes / 2**20:.2f} MiB"
            )


def saved_hidden_bytes(config: Config, batch: int, remat: bool) -> int:
    """Logical hidden activations in the MLP backward pass before XLA optimizes."""
    experts = config.n_experts
    slots = int(
        config.expert_load_factor
        * config.expert_top_k
        * max(1, config.block_size / experts)
    )
    rows = batch * slots
    width, hidden = config.n_embed, config.n_glu_hidden

    def shape(i, j):
        return jax.ShapeDtypeStruct((experts, i, j), config.dtype)

    mlp = _remat_expert_mlp if remat else _expert_mlp
    backward = jax.eval_shape(
        lambda *args: jax.vjp(mlp, *args)[1],
        shape(rows, width),
        shape(width, hidden),
        shape(width, hidden),
        shape(hidden, width),
        shape(1, hidden),
        shape(1, hidden),
        shape(1, width),
    )
    return sum(
        leaf.size * leaf.dtype.itemsize
        for leaf in jax.tree.leaves(backward)
        if leaf.shape == (experts, rows, hidden)
    )


def profile(config: Config, mesh: jax.sharding.Mesh, remat: bool, steps: int):
    model = create_sharded_model(config, mesh, nnx.Rngs(default=1, gate_noise=2))
    model.train(
        add_noise=False, load_balance_loss=True, z_loss=True, remat_experts=remat
    )
    mask = make_weight_decay_mask(nnx.state(model, nnx.Param))
    opt = nnx.Optimizer(model, optax.adamw(0.001, mask=mask), wrt=nnx.Param)
    sharding = jax.sharding.NamedSharding(mesh, config.expert_partition_spec)
    shape = (8 * mesh.size, config.block_size)
    tokens = jax.random.randint(
        jax.random.key(0), shape, 0, config.vocab_size, dtype=jnp.uint16
    )
    x = jax.device_put(tokens, sharding)
    y = jax.device_put(jnp.roll(tokens, -1, axis=1), sharding)
    compiled = step_fn.lower(model, opt, x, y, return_routing=True).compile()
    memory = compiled.memory_analysis()
    exchanges = Counter()
    for line in compiled.as_text().splitlines():
        if re.search(r" all-to-all(?:-start)?[(]", line):
            match = re.search(r"([a-z]+[0-9]+)\[", line.split(" = ", 1)[1])
            exchanges[match[1] if match else "unknown"] += 1
    print(f"remat={remat}  all-to-all operations by payload dtype: {dict(exchanges)}")
    saved = saved_hidden_bytes(config, shape[0], remat) / mesh.size
    print(f"  saved expert hidden tensors per layer/device: {saved / 2**20:.2f} MiB")
    if memory is not None:
        print(
            f"  compiled temporary buffers: {memory.temp_size_in_bytes / 2**20:.2f} MiB"
        )
        print(f"  aliased buffers: {memory.alias_size_in_bytes / 2**20:.2f} MiB")
    if steps:

        def update():
            return step_fn(model, opt, x, y, return_routing=True)

        jax.block_until_ready(update())
        start = perf_counter()
        for _ in range(steps):
            result = update()
        jax.block_until_ready(result)
        print(f"  mean step: {(perf_counter() - start) * 1000 / steps:.2f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=0, help="Timed steps after warmup")
    args = parser.parse_args()
    profile_projection()
    config = Config(
        n_layer=2,
        n_embed=64,
        n_glu_hidden=192,
        n_head=4,
        n_kv_head=2,
        vocab_size=512,
        block_size=256,
        sdpa_implementation="xla",
    )
    mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
    print(f"{mesh.size} {jax.default_backend()} devices, synthetic XLA attention")
    with mesh:
        for remat in (False, True):
            profile(config, mesh, remat, args.steps)
