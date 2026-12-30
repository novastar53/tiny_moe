"""Device checks and storage estimates for Tiny MoE's expert-parallel mesh."""

import math

import flax.nnx as nnx
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from config import Config
from tiny_moe import Tiny_MoE


def validate_expert_mesh(config: Config, mesh: Mesh) -> None:
    """Reject incompatible meshes before JAX allocates expert weights."""
    count = mesh.size
    experts = config.n_experts
    if experts < 1:
        raise ValueError("The number of experts must be positive")
    if count < 1 or experts % count:
        valid = [n for n in range(1, experts + 1) if experts % n == 0]
        raise ValueError(
            f"Cannot evenly shard {experts} experts across {count} devices. "
            f"Use one of these device counts: {valid}."
        )
    if mesh.axis_names != ("devices",) or len(set(mesh.devices.flat)) != count:
        raise ValueError("Expected a 1D mesh of distinct devices named 'devices'")


def verify_expert_sharding(model: Tiny_MoE, mesh: Mesh) -> None:
    """Check the concrete arrays outside JIT, independently of their annotations."""
    expected = NamedSharding(mesh, PartitionSpec("devices"))
    names = ("w_fc", "w_gate", "w_proj")
    if model.config.moe_bias:
        names += ("b_fc", "b_gate", "b_proj")
    for index, block in enumerate(model.h):
        for name in names:
            value = getattr(block.moe, name).value
            correct_layout = value.sharding.is_equivalent_to(expected, value.ndim)
            if value.shape[0] != model.config.n_experts or not correct_layout:
                raise RuntimeError(
                    f"Invalid expert sharding for h[{index}].moe.{name}: expected "
                    f"{model.config.n_experts} experts split on axis 0 across "
                    f"{mesh.size} devices, got shape {value.shape} and {value.sharding}"
                )


def _shard_bytes(value: jax.Array) -> int:
    shape = value.sharding.shard_shape(value.shape)
    return math.prod(shape) * value.dtype.itemsize


def sharding_summary(model: Tiny_MoE, optimizer: nnx.Optimizer) -> dict[str, int]:
    """Count logical parameters and estimate storage without reading array data."""
    params = jax.tree.leaves(nnx.state(model, nnx.Param))
    total = sum(p.size for p in params)
    replicated = sum(p.size for p in params if p.sharding.is_fully_replicated)
    return {
        "total_params": total,
        "sharded_params": total - replicated,
        "replicated_params": replicated,
        "parameter_bytes_per_device": sum(map(_shard_bytes, params)),
        "optimizer_bytes_per_device": sum(
            map(_shard_bytes, jax.tree.leaves(nnx.state(optimizer)))
        ),
    }
