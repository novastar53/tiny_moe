"""Numerical checks at training synchronization points."""

import math
from typing import Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp


def checked_losses(
    step: int, phase: Literal["training", "validation"], losses: tuple
) -> tuple[float, ...]:
    """Read and validate the loss scalars when the training loop already waits."""
    names = ("loss", "logits_loss")
    if phase == "training":
        names += ("load_balance_loss", "z_loss")
    values = tuple(map(float, losses))
    for name, value in zip(names, values, strict=True):
        if not math.isfinite(value):
            raise FloatingPointError(
                f"Non-finite {phase} {name} at step {step}: {value}"
            )
    return values


def all_finite(state: nnx.State) -> jax.Array:
    # Skip RNG keys and counters, which may still be local to one device.
    arrays = tuple(
        x for x in jax.tree.leaves(state) if jax.dtypes.issubdtype(x.dtype, jnp.inexact)
    )
    return _all_finite(arrays)


@jax.jit
def _all_finite(arrays: tuple[jax.Array, ...]) -> jax.Array:
    if not arrays:
        return jnp.array(True)
    return jnp.stack([jnp.isfinite(x).all() for x in arrays]).all()
