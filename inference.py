"""Load Tiny MoE for inference from a complete training checkpoint."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import flax.nnx as nnx
import jax
import tiktoken

from config import Config
from tiny_moe import Tiny_MoE
from training_checkpoint import model_config_dict, open_checkpoint, restore_model_state


def get_tokenizer() -> tiktoken.Encoding:
    """Return the GPT-2 encoding used for FineWeb training."""
    return tiktoken.get_encoding("gpt2")


def _inference_config(config: Config, saved: dict) -> Config:
    # Accept the run's ablations without letting metadata redefine the architecture.
    settings = (
        "load_balance_loss_coeff",
        "aux_loss_coeff",
        "z_loss_coeff",
        "aux_loss_reduction",
        "value_residual_mode",
        "sdpa_implementation",
    )
    if saved.get("sdpa_implementation") not in (
        "xla",
        "flash_attn_jax",
        "cudnn",
        "slow",
    ):
        raise ValueError("Unsupported checkpoint attention implementation")
    config = replace(config, **{key: saved[key] for key in settings if key in saved})
    expected = model_config_dict(config)
    mismatches = sorted(
        key
        for key in expected.keys() | saved.keys()
        if key not in saved or key not in expected or expected[key] != saved[key]
    )
    if mismatches:
        raise ValueError(
            f"Checkpoint model configuration mismatch: {', '.join(mismatches)}"
        )
    return config


def load_model(
    checkpoint_dir: str | Path,
    step: int | None = None,
    *,
    config: Config | None = None,
    mesh: jax.sharding.Mesh | None = None,
) -> Tiny_MoE:
    """Load a retained step, defaulting to the latest complete step in a run.

    Config defaults to the production architecture. Pass an explicit expected
    config for a small test model. The mesh may differ from the training mesh.
    """
    model, _ = load_model_with_step(checkpoint_dir, step, config=config, mesh=mesh)
    return model


def load_model_with_step(
    checkpoint_dir: str | Path,
    step: int | None = None,
    *,
    config: Config | None = None,
    mesh: jax.sharding.Mesh | None = None,
) -> tuple[Tiny_MoE, int]:
    """Return the model and the exact step selected in the same read."""
    directory = Path(checkpoint_dir).expanduser().resolve()
    if mesh is None:
        mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
    with open_checkpoint(directory, step, model_only=True) as (manager, step, metadata):
        config = _inference_config(config or Config(), metadata["config"]["model"])
        if config.n_experts % mesh.size:
            raise ValueError("The inference device count must divide the expert count")
        model = nnx.eval_shape(
            lambda: Tiny_MoE(config, nnx.Rngs(default=0, gate_noise=42))
        )
        restore_model_state(manager, step, model, mesh)
    model.eval(add_noise=False, load_balance_loss=False, z_loss=False)
    return model, step


@partial(jax.jit, static_argnums=0)
def _forward(
    graph: nnx.GraphDef, state: nnx.State, tokens: jax.Array, position: int | None
) -> jax.Array:
    # Keep the restored state read-only, including its input shardings.
    model = nnx.merge(graph, state)
    if position is None:
        return model(tokens)[0]
    # Decoding needs only one vocabulary projection, even for a padded input.
    hidden, *_ = model.hidden_states(tokens)
    return model.embedding.attend(hidden[:, position, :])


def get_logits(
    model: Tiny_MoE, tokens: jax.Array, *, position: int | None = None
) -> jax.Array:
    """Return raw [batch, time, vocab] scores or [batch, vocab] at one position."""
    if (
        tokens.ndim != 2
        or tokens.shape[0] < 1
        or not 1 <= tokens.shape[1] <= model.config.block_size
    ):
        raise ValueError("Expected [batch, time] tokens within the model context")
    if position is not None and not 0 <= position < tokens.shape[1]:
        raise ValueError("Position outside the input sequence")
    with model_mesh(model):
        return _forward(*nnx.split(model), tokens, position)


def model_mesh(model: Tiny_MoE) -> jax.sharding.Mesh:
    """Use the devices where the inference weights were restored."""
    sharding = model.embedding.embedding.value.sharding
    if isinstance(sharding, jax.sharding.NamedSharding):
        return sharding.mesh
    return jax.sharding.Mesh(list(sharding.device_set), ["devices"])
