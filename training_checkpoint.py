"""Atomic training snapshots. Each writer owns a new run directory."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp

from checkpoint_upload import LOCAL_CHECKPOINTS, CheckpointUploads
from config import Config
from model_sharding import validate_expert_mesh, verify_expert_sharding
from training_checks import all_finite


def new_checkpoints(
    directory: Path, *, max_to_keep: int | None = LOCAL_CHECKPOINTS
) -> ocp.CheckpointManager:
    # Retention must never touch a previous run, including a resume source.
    directory.mkdir(parents=True, exist_ok=False)
    return ocp.CheckpointManager(
        directory,
        options=ocp.CheckpointManagerOptions(
            max_to_keep=max_to_keep, enable_async_checkpointing=False
        ),
    )


@contextmanager
def training_checkpoints(
    directory: Path,
    hf_repo: str | None,
    *,
    should_stop: Callable[[], bool] | None = None,
) -> Iterator[tuple[ocp.CheckpointManager, CheckpointUploads | None]]:
    if hf_repo is None:
        with new_checkpoints(directory) as manager:
            yield manager, None
    else:
        # Automatic eviction during save could race a queued upload.
        with new_checkpoints(directory, max_to_keep=None) as manager:
            with CheckpointUploads(
                manager, hf_repo, should_stop=should_stop
            ) as uploads:
                yield manager, uploads


def model_config_dict(config: Config) -> dict:
    """Use the same representation for metadata and compatibility checks."""
    return json.loads(json.dumps(asdict(config), default=str))


def _config(model, trainer) -> dict:
    return {
        "model": model_config_dict(model.config),
        "trainer": json.loads(json.dumps(asdict(trainer), default=str)),
    }


def _resume_config(config: dict) -> dict:
    """Save frequency can change without changing any optimizer updates."""
    trainer = config.get("trainer")
    if not isinstance(trainer, dict):
        return config
    trainer = trainer.copy()
    trainer.pop("checkpoint_interval", None)
    return {**config, "trainer": trainer}


def _encode_key(x):
    # Orbax 0.11 cannot restore key<fry> via StandardRestore's dtype cast.
    if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
        return jax.random.key_data(x)
    return x


def _decode_key(template, x):
    if jax.dtypes.issubdtype(template.dtype, jax.dtypes.prng_key):
        if isinstance(template, jax.ShapeDtypeStruct):
            template = jnp.empty((), dtype=template.dtype)
        return jax.random.wrap_key_data(x, impl=jax.random.key_impl(template))
    return x


def _state(model, optimizer) -> dict:
    # Includes the gate RNG keys/counters and the optimizer's update count.
    return {
        "model": jax.tree.map(_encode_key, nnx.state(model)),
        "optimizer": nnx.state(optimizer),
    }


def save_training(
    manager,
    model,
    optimizer,
    trainer,
    train_dl,
    val_dl,
    *,
    uploads: CheckpointUploads | None = None,
) -> None:
    step = int(optimizer.step.value)
    state = _state(model, optimizer)
    # Reject invalid snapshots before Orbax can publish them or apply retention.
    model_ok, optimizer_ok = jax.device_get(
        (all_finite(state["model"]), all_finite(state["optimizer"]))
    )
    if not model_ok:
        raise FloatingPointError(f"Non-finite model state at step {step}")
    if not optimizer_ok:
        raise FloatingPointError(f"Non-finite optimizer state at step {step}")

    metadata = {
        "version": 1,
        "config": _config(model, trainer),
        "train": train_dl.cursor(),
        "val": val_dl.cursor(),
    }
    if not manager.save(
        step,
        args=ocp.args.StandardSave(state),
        custom_metadata=metadata,
    ):
        raise RuntimeError(f"Checkpoint {step} was not saved")
    manager.wait_until_finished()
    if uploads is not None:
        uploads.submit(step)


@contextmanager
def open_checkpoint(
    directory: Path, step: int | None = None, *, model_only: bool = False
) -> Iterator[tuple[ocp.CheckpointManager, int, dict]]:
    """Open a completed snapshot read-only, including version-1 defaults."""
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError("Checkpoint step must be a nonnegative integer")
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    options = ocp.CheckpointManagerOptions(read_only=True, create=False)
    registry = ocp.DefaultCheckpointHandlerRegistry()
    if model_only:
        # StandardRestore cannot select a subtree of the combined snapshot.
        registry.add("default", ocp.args.PyTreeRestore, ocp.PyTreeCheckpointHandler)
    else:
        registry.add("default", ocp.args.StandardRestore, ocp.StandardCheckpointHandler)
    with ocp.CheckpointManager(
        directory, options=options, handler_registry=registry
    ) as manager:
        if step is None:
            step = manager.latest_step()
            if step is None:
                raise ValueError(f"No completed training checkpoint in {directory}")
        elif step not in manager.all_steps():
            raise FileNotFoundError(f"No completed step {step} in {directory}")
        metadata = manager.metadata(step).custom_metadata
        if not metadata or metadata.get("version") != 1:
            raise ValueError("Unsupported training checkpoint format")
        config = metadata.get("config")
        saved = config.get("model") if isinstance(config, dict) else None
        if not isinstance(saved, dict):
            raise ValueError("Missing checkpoint model configuration")
        # Older version-1 runs always used summed losses and additive values.
        saved.setdefault("aux_loss_reduction", "sum")
        saved.setdefault("value_residual_mode", "additive")
        yield manager, step, metadata


def _restore_target(
    model: nnx.Module, mesh: jax.sharding.Mesh, optimizer: nnx.Optimizer | None = None
) -> dict:
    """Derive Orbax array layouts from NNX metadata, including AdamW moments."""
    # Encode typed RNG keys by shape, without reading or creating model arrays.
    state = {
        "model": jax.eval_shape(
            lambda s: jax.tree.map(_encode_key, s), nnx.state(model)
        )
    }
    if optimizer is not None:
        state["optimizer"] = nnx.state(optimizer)
    shardings = nnx.get_named_sharding(state, mesh)
    return jax.tree.map(
        lambda x, sharding: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding),
        state,
        shardings,
    )


def restore_model_state(
    manager: ocp.CheckpointManager,
    step: int,
    model: nnx.Module,
    mesh: jax.sharding.Mesh,
) -> None:
    """Populate an abstract NNX model without reading optimizer arrays."""
    target = _restore_target(model, mesh)
    # Orbax matches partial restores by serialized paths, including NNX .value.
    item = ocp.tree.serialize_tree(target)
    restored = manager.restore(
        step,
        args=ocp.args.PyTreeRestore(
            item=item,
            restore_args=ocp.checkpoint_utils.construct_restore_args(item),
            partial_restore=True,
        ),
    )
    state = ocp.tree.deserialize_tree(restored["model"], target["model"])
    nnx.update(model, jax.tree.map(_decode_key, nnx.state(model), state))
    verify_expert_sharding(model, mesh)


def restore_training_with_loaders(
    directory: Path,
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    trainer,
    mesh: jax.sharding.Mesh,
    make_loaders: Callable[[dict, dict], tuple],
    *,
    step: int | None = None,
) -> tuple:
    """Restore arrays and build loaders from the same completed checkpoint."""
    validate_expert_mesh(model.config, mesh)
    with open_checkpoint(directory, step) as (manager, step, metadata):
        expected = _resume_config(_config(model, trainer))
        if _resume_config(metadata["config"]) != expected:
            raise ValueError("Checkpoint model or trainer configuration mismatch")

        if not all(isinstance(metadata.get(key), dict) for key in ("train", "val")):
            raise ValueError("Invalid checkpoint dataset cursors")
        target = _restore_target(model, mesh, optimizer)
        state = manager.restore(step, args=ocp.args.StandardRestore(target))

    if int(state["optimizer"]["step"].value) != step:
        raise ValueError("Checkpoint step disagrees with optimizer state")
    train_dl, val_dl = make_loaders(metadata["train"], metadata["val"])
    nnx.update(model, jax.tree.map(_decode_key, nnx.state(model), state["model"]))
    verify_expert_sharding(model, mesh)
    nnx.update(optimizer, state["optimizer"])
    return step, train_dl, val_dl


def restore_training(
    directory: Path,
    model,
    optimizer,
    trainer,
    train_dl,
    val_dl,
    mesh,
    *,
    step: int | None = None,
) -> int:
    """Restore into existing loaders for callers that already own them."""

    def restore_loaders(train_cursor: dict, val_cursor: dict) -> tuple:
        train_dl.restore_cursor(train_cursor)
        val_dl.restore_cursor(val_cursor)
        return train_dl, val_dl

    step, _, _ = restore_training_with_loaders(
        directory, model, optimizer, trainer, mesh, restore_loaders, step=step
    )
    return step
