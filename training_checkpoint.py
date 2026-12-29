"""Atomic training snapshots. Each writer owns a new run directory."""

import json
from dataclasses import asdict
from pathlib import Path

import flax.nnx as nnx
import jax
import orbax.checkpoint as ocp


def new_checkpoints(directory: Path) -> ocp.CheckpointManager:
    # Retention must never touch a previous run, including a resume source.
    directory.mkdir(parents=True, exist_ok=False)
    return ocp.CheckpointManager(
        directory,
        options=ocp.CheckpointManagerOptions(
            max_to_keep=2, enable_async_checkpointing=False
        ),
    )


def _config(model, trainer) -> dict:
    # Normalize tuples, dtype and PartitionSpec for JSON metadata comparisons.
    config = {"model": asdict(model.config), "trainer": asdict(trainer)}
    return json.loads(json.dumps(config, default=str))


def _encode_key(x):
    # Orbax 0.11 cannot restore key<fry> via StandardRestore's dtype cast.
    if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
        return jax.random.key_data(x)
    return x


def _decode_key(template, x):
    if jax.dtypes.issubdtype(template.dtype, jax.dtypes.prng_key):
        return jax.random.wrap_key_data(x, impl=jax.random.key_impl(template))
    return x


def _state(model, optimizer) -> dict:
    # Includes the gate RNG keys/counters and the optimizer's update count.
    return {
        "model": jax.tree.map(_encode_key, nnx.state(model)),
        "optimizer": nnx.state(optimizer),
    }


def save_training(manager, model, optimizer, trainer, train_dl, val_dl) -> None:
    step = int(optimizer.step.value)
    metadata = {
        "version": 1,
        "config": _config(model, trainer),
        "train": train_dl.cursor(),
        "val": val_dl.cursor(),
    }
    if not manager.save(
        step,
        args=ocp.args.StandardSave(_state(model, optimizer)),
        custom_metadata=metadata,
    ):
        raise RuntimeError(f"Checkpoint {step} was not saved")
    manager.wait_until_finished()


def restore_training(
    directory: Path, model, optimizer, trainer, train_dl, val_dl, mesh
) -> int:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    options = ocp.CheckpointManagerOptions(read_only=True, create=False)
    # Register before inspecting metadata, which runs before restore().
    registry = ocp.DefaultCheckpointHandlerRegistry()
    registry.add("default", ocp.args.StandardRestore, ocp.StandardCheckpointHandler)
    with ocp.CheckpointManager(
        directory, options=options, handler_registry=registry
    ) as manager:
        step = manager.latest_step()
        if step is None:
            raise ValueError(f"No completed training checkpoint in {directory}")
        metadata = manager.metadata(step).custom_metadata
        if not metadata or metadata.get("version") != 1:
            raise ValueError("Unsupported training checkpoint format")
        # Older version-1 runs always used summed losses and additive values.
        saved = metadata["config"]
        saved["model"].setdefault("aux_loss_reduction", "sum")
        saved["model"].setdefault("value_residual_mode", "additive")
        if saved != _config(model, trainer):
            raise ValueError("Checkpoint model or trainer configuration mismatch")

        def restore_target(x):
            # Fresh Optax counters can be local before the first sharded step.
            sharding = x.sharding
            if isinstance(sharding, jax.sharding.SingleDeviceSharding):
                sharding = jax.sharding.NamedSharding(
                    mesh, jax.sharding.PartitionSpec()
                )
            return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding)

        target = jax.tree.map(restore_target, _state(model, optimizer))
        state = manager.restore(step, args=ocp.args.StandardRestore(target))

    if int(state["optimizer"]["step"].value) != step:
        raise ValueError("Checkpoint step disagrees with optimizer state")
    train_dl.restore_cursor(metadata["train"])
    val_dl.restore_cursor(metadata["val"])
    nnx.update(model, jax.tree.map(_decode_key, nnx.state(model), state["model"]))
    nnx.update(optimizer, state["optimizer"])
    return step
