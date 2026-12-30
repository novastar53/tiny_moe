from collections.abc import Callable
from fractions import Fraction
import os
from typing import Optional
import random
import csv
from english_words import get_english_words_set

from google.cloud import storage

import jax
import jax.numpy as jnp
import flax.nnx as nnx
import optax
import orbax.checkpoint as ocp

from config import Config
from model_sharding import validate_expert_mesh, verify_expert_sharding
from modules.rope import calc_rope_omega_llama
from tiny_moe import Tiny_MoE


def append_to_csv(file_path, row):
    with open(file_path, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(row)


def append_routing_metrics(path, step: int, metrics: dict) -> None:
    """Write one row per layer from the sampled training batch."""
    requested, accepted = metrics["requested"], metrics["accepted"]
    fields = ("overflow", "unrouted", "entropy", "top_k_mass")
    with path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        if output.tell() == 0:
            columns = [
                f"{name}_{i}"
                for name in ("requested", "accepted")
                for i in range(requested.shape[1])
            ]
            writer.writerow(["step", "layer", *fields, *columns])
        for i in range(len(requested)):
            values = [metrics[field][i] for field in fields]
            writer.writerow([step, i, *values, *requested[i], *accepted[i]])


def generate_readable_code():
    words = [w.lower() for w in get_english_words_set(["web2"]) if 4 <= len(w) <= 8]
    return f"{random.choice(words)}_{random.choice(words)}"


def create_sharded_model(
    config: Config, mesh: jax.sharding.Mesh, rngs: nnx.Rngs
) -> Tiny_MoE:
    validate_expert_mesh(config, mesh)
    model = _initialize_sharded_model(config, mesh, rngs)
    verify_expert_sharding(model, mesh)
    return model


@nnx.jit(static_argnums=(0, 1))
def _initialize_sharded_model(config: Config, mesh: jax.sharding.Mesh, rngs: nnx.Rngs):
    with mesh:
        m = Tiny_MoE(config, rngs)
        state = nnx.state(m)
        pspecs = nnx.get_partition_spec(state)
        sharded_state = nnx.with_sharding_constraint(state, pspecs)
        nnx.update(m, sharded_state)
        return m


def _from_checkpoint(
    fpath: str,
    rngs: nnx.Rngs,
    config: Optional[Config] = None,
    sharding: Optional[jax.sharding.NamedSharding] = None,
):

    default = jax.random.key(1337)
    gate_noise = jax.random.key(42)
    rngs = nnx.Rngs(default=default, gate_noise=gate_noise)
    config = config if config else Config()
    abstract_model = nnx.eval_shape(
        lambda: Tiny_MoE(
            config=config, rngs=nnx.Rngs(default=default, gate_noise=gate_noise)
        )
    )
    graphdef, rngstate, other_state = nnx.split(abstract_model, nnx.RngState, ...)
    # pspecs = nnx.get_partition_spec(other_state)
    # sharded_state = nnx.with_sharding_constraint(other_state, pspecs)
    checkpointer = ocp.StandardCheckpointer()
    other_state = checkpointer.restore(fpath, target=other_state)
    model = nnx.merge(graphdef, rngstate, other_state)
    # Legacy model snapshots may contain angles already rounded to BF16.
    angles = calc_rope_omega_llama(
        config.n_embed // config.n_head, config.block_size, config.rope_theta
    )
    for i in range(len(model.h)):
        model.h[i].attn.rope_omega.value = angles
        if hasattr(model.h[i], "moe"):
            # model.h[i].moe.gate_noise_rngstream = rngs["gate_noise"].fork()
            model.h[i].moe.gate_noise_rngstream = (
                rngs.gate_noise
            )  # TODO: Temporary fix for backward compatibility with jax 0.5.2
    return model


def load_checkpoint(output_dir, config, run_dirname, step, rngs):
    checkpoint_path = (
        output_dir
        / config.name
        / "model_checkpoints"
        / run_dirname
        / f"checkpoint-{step}.pt"
    )
    m = _from_checkpoint(checkpoint_path, rngs, config)
    return m


def load_checkpoint_from_gcloud(
    model, config, output_dir, bucket_name, run_dirname, step, rngs
):
    try:
        return load_checkpoint(model, output_dir, config, run_dirname, step, rngs)
    except:
        client = storage.Client()
        prefix = f"{config.name}/model_checkpoints/{run_dirname}/checkpoint-{step}.pt/"
        checkpoint_path = (
            output_dir
            / config.name
            / "checkpoints"
            / run_dirname
            / f"checkpoint-{step}.pt/"
        )
        for blob in client.list_blobs(bucket_name, prefix=prefix):
            if blob.name.endswith("/"):
                continue
            rel_path = blob.name[len(prefix) :]
            dst_path = os.path.join(checkpoint_path, rel_path)
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            blob.download_to_filename(dst_path)
        m = _from_checkpoint(checkpoint_path, rngs, config)
        return m


def save_checkpoint(m, output_dir, run_dirname, step):
    checkpoint_dirpath = output_dir / m.config.name / "model_checkpoints" / run_dirname
    checkpoint_dirpath.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dirpath / f"checkpoint-{step}.pt"
    print(f"Saving model checkpoint to {checkpoint_path}")
    _, _, other_state = nnx.split(m, nnx.RngState, ...)
    ckptr = ocp.StandardCheckpointer()
    ckptr.save(checkpoint_path, other_state)
    ckptr.wait_until_finished()


def save_optimizer_state(m, output_dir, run_dirname, optimizer):
    state_dirpath = output_dir / m.config.name / "optimizer_checkpoints" / run_dirname
    state_dirpath.mkdir(parents=True, exist_ok=True)
    cp = ocp.StandardCheckpointer()
    print(
        f"Saving optimizer state to {state_dirpath}/step-{optimizer.step.value.item()}"
    )
    state = nnx.state(optimizer)
    cp.save(state_dirpath / f"step-{optimizer.step.value.item()}", state)
    cp.wait_until_finished()


def load_optimizer_state(model, optimizer, run_dirname, output_dir, step):
    cp = ocp.StandardCheckpointer()
    graphdef, state = nnx.split(optimizer)
    state = cp.restore(
        output_dir
        / model.config.name
        / "optimizer_checkpoints"
        / run_dirname
        / f"step-{step}",
        target=state,
    )
    optimizer = nnx.merge(graphdef, state)
    return optimizer


def count_params(m: nnx.Module, layer_type: str | None = None) -> int:
    def get_size(y):
        return y.size

    if layer_type is not None:

        def _filter(path, val):
            return issubclass(val.type, nnx.Param) and layer_type in path

        _, params, _ = nnx.split(m, _filter, nnx.Variable)
    else:
        _, params, _ = nnx.split(m, nnx.Param, nnx.Variable)
    param_counts = jax.tree_util.tree_map(get_size, params)
    total_params = jax.tree_util.tree_reduce(lambda x, y: x + y, param_counts, 0)

    return total_params


def token_loss(inputs, targets, cap: float, *, project=None):
    """Compute FP32 cross-entropy from logits or a chunked projection of features."""

    @jax.checkpoint
    def chunk_loss(chunk):
        features, labels = chunk
        scores = features if project is None else project(features)
        scores = scores.astype(jnp.float32)
        if cap > 0:
            scores = cap * jnp.tanh(scores / cap)
        return optax.softmax_cross_entropy_with_integer_labels(scores, labels).mean()

    # Chunk along time, preserving the leading data-parallel batch dimension.
    batch, length, channels = inputs.shape
    width = 128
    if length <= width:
        return chunk_loss((inputs, targets))
    end = length - length % width
    chunks = inputs[:, :end].reshape(batch, -1, width, channels).swapaxes(0, 1)
    labels = targets[:, :end].reshape(batch, -1, width).swapaxes(0, 1)
    mean = jax.lax.map(chunk_loss, (chunks, labels)).mean()
    if end == length:
        return mean
    tail = chunk_loss((inputs[:, end:], targets[:, end:]))
    return (end * mean + (length - end) * tail) / length


def loss_fn(model, x, y, *, return_routing=False):
    hidden, balance, z_loss, *routing = model.hidden_states(
        x, return_routing=return_routing
    )
    ce = token_loss(hidden, y, model.config.logit_softcap, project=model.embedding.attend)
    loss = (
        ce
        + model.config.load_balance_loss_coeff * balance
        + model.config.z_loss_coeff * z_loss
    )
    return loss, (ce, balance, z_loss, *routing)


@nnx.jit(donate_argnums=(0, 1), static_argnames=("return_routing",))
def step_fn(model: nnx.Module, optimizer: nnx.Optimizer, x, y, *, return_routing=False):
    """Donate model and optimizer arrays. Read updated values from the NNX objects."""

    def objective(m):
        return loss_fn(m, x, y, return_routing=return_routing)

    (loss, aux), grads = nnx.value_and_grad(objective, has_aux=True)(model)
    optimizer.update(model, grads)
    return loss, *aux


@nnx.jit
def compute_val_loss(model, x, y):
    loss, (ce, _, _) = loss_fn(model, x, y)
    return loss, ce


def run_validation(
    model,
    val_dataloader,
    data_sharding,
    num_batches: int = 50,
    *,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[float, float] | None:
    """Return mean losses, or roll back the validation cursor on interruption."""
    if num_batches < 1:
        raise ValueError("num_batches must be positive")
    if should_stop is not None and should_stop():
        return None
    cursor = val_dataloader.cursor() if should_stop is not None else None

    # NNX clones the module structure while sharing the immutable JAX arrays.
    eval_model = nnx.clone(model)
    eval_model.eval(add_noise=False, load_balance_loss=False, z_loss=False)
    totals = jnp.zeros(2, dtype=jnp.float32)
    previous = None
    for _ in range(num_batches):
        if should_stop is not None and should_stop():
            break
        batch, target = val_dataloader()
        if should_stop is not None and should_stop():
            break
        if batch.ndim == 3:
            batch, target = batch.squeeze(axis=0), target.squeeze(axis=0)
        batch = jax.device_put(batch, data_sharding)
        target = jax.device_put(target, data_sharding)
        totals += jnp.stack(compute_val_loss(eval_model, batch, target))
        if should_stop is not None:
            if should_stop():
                break
            # Bound GPU work already queued when preempted, without copying
            # per-batch losses to the host. Overlap two consecutive batches.
            if previous is not None:
                jax.block_until_ready(previous)
            previous = totals
    else:
        if should_stop is None or not should_stop():
            loss, logits_loss = jax.device_get(totals / num_batches)
            return float(loss), float(logits_loss)

    val_dataloader.restore_cursor(cursor)
    return None


def make_weight_decay_mask(params: nnx.State) -> nnx.State:
    """Decay matrix weights and stacked kernels, excluding all biases."""

    def should_decay(path, param: nnx.Param) -> bool:
        # Stacked expert biases have rank three, just like expert kernels.
        name = path[-1].key
        if isinstance(name, str) and (name == "bias" or name.startswith("b_")):
            return False
        return param.value.ndim > 1

    return jax.tree.map_with_path(
        should_decay, params, is_leaf=lambda node: isinstance(node, nnx.Param)
    )


def training_transform(
    model: nnx.Module,
    *,
    max_lr: float,
    warmup_steps: int,
    max_grad_norm: float = 1.0,
    adam_b1: float = 0.9,
    adam_b2: float = 0.95,
    weight_decay: float = 0.1,
) -> tuple[optax.GradientTransformation, int]:
    """Share the clipping, decay mask and AdamW schedule across training runs."""
    params = nnx.state(model, nnx.Param)
    mask = make_weight_decay_mask(params)
    tx = optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adamw(
            lambda step: inverse_sqrt_schedule(step, max_lr, warmup_steps),
            b1=adam_b1,
            b2=adam_b2,
            weight_decay=weight_decay,
            mask=mask,
        ),
    )
    sizes = jax.tree.map(lambda decay, p: p.size if decay else 0, mask, params)
    return tx, sum(jax.tree.leaves(sizes))


def create_training_state(
    config: Config,
    mesh: jax.sharding.Mesh,
    *,
    seed: int,
    abstract: bool = False,
    **optimizer_options: float,
) -> tuple[Tiny_MoE, nnx.Optimizer, int]:
    """Initialize a fresh run or build shape-only templates for checkpoint restore."""
    if abstract:
        validate_expert_mesh(config, mesh)
        model = nnx.eval_shape(
            lambda: Tiny_MoE(config, nnx.Rngs(default=0, gate_noise=0))
        )
    else:
        model = create_sharded_model(
            config, mesh, nnx.Rngs(default=seed, gate_noise=42)
        )

    tx, decay_count = training_transform(model, **optimizer_options)

    def make_optimizer(m: Tiny_MoE) -> nnx.Optimizer:
        return nnx.Optimizer(m, tx, wrt=nnx.Param)

    optimizer = (
        nnx.eval_shape(make_optimizer, model) if abstract else make_optimizer(model)
    )
    return model, optimizer, decay_count


def inverse_sqrt_schedule(step, max_lr, warmup_steps):
    """
    Inverse square root learning rate schedule.

    Args:
        step: Current training step
        max_lr: Maximum learning rate
        warmup_steps: Number of warmup steps

    Returns:
        Learning rate for the given step
    """
    warmup_lr = max_lr * (step + 1) / warmup_steps
    regular_lr = max_lr * jnp.sqrt(warmup_steps) / jnp.sqrt(step + 1)
    return jnp.where(step < warmup_steps, warmup_lr, regular_lr)


def plot_lr_schedule(
    max_steps: int,
    max_lr: float,
    warmup_ratio: float | Fraction,
    width: int = 80,
    height: int = 20,
) -> None:
    """
    Plot the inverse square root learning rate schedule using ASCII art.

    Args:
        max_steps: Total number of training steps
        max_lr: Maximum learning rate
        warmup_ratio: Fraction of training for warmup (default 0.01)
        width: Plot width in characters
        height: Plot height in characters
    """
    try:
        import plotext as plt
    except ImportError:
        print("plotext not found. Install with: uv add plotext")
        raise

    if max_steps < 1 or width < 1 or height < 1 or not 0 <= warmup_ratio <= 1:
        raise ValueError(
            "Expected positive steps and dimensions and a warmup ratio in [0, 1]"
        )
    warmup_steps = int(max_steps * warmup_ratio)

    # A run can have billions of updates. Sample one point per column and
    # retain both sides of the warmup boundary and the exact last update.
    stride = (max_steps + width - 1) // width
    samples = set(range(0, max_steps, stride))
    samples.add(max_steps - 1)
    if warmup_steps:
        samples.add(warmup_steps - 1)
    if warmup_steps < max_steps:
        samples.add(warmup_steps)
    steps = sorted(samples)
    rates = inverse_sqrt_schedule(
        jnp.asarray(steps, dtype=jnp.float32), max_lr, warmup_steps
    ).tolist()

    plt.clear_figure()
    plt.plot_size(width, height)
    plt.plot(steps, rates, color="white")
    plt.plot([warmup_steps, warmup_steps], [min(rates), max(rates)], color="white")

    # Completely black with white content
    plt.canvas_color("black")
    plt.axes_color("black")
    plt.ticks_color("white")

    # White grid
    plt.grid(True, "white")

    plt.title(f"Inverse Sqrt LR Schedule (max_lr={max_lr}, warmup={warmup_steps})")
    plt.xlabel(
        f"Training Step      ← Warmup End → Cooling Start (Step {warmup_steps:,})"
    )
    plt.ylabel("Learning Rate")

    plt.show()

    # The last warmup update is the peak. Cooling decreases to the final rate.
    max_lr_actual = max(rates)
    min_lr_actual = rates[-1]

    print(f"\n{'='*60}")
    print("Learning Rate Schedule Statistics:")
    print(f"{'='*60}")
    print(f"  Total steps:     {max_steps:,}")
    print(f"  Warmup phase:    0 → {warmup_steps:,} steps ({warmup_ratio*100:.1f}%)")
    print(
        f"  Cooling phase:   {warmup_steps:,} → {max_steps:,} steps ({(1-warmup_ratio)*100:.1f}%)"
    )
    print(f"  Max LR:          {max_lr_actual:.6f}")
    print(f"  Min LR:          {min_lr_actual:.6f}")
    print("  LR decay:        inverse sqrt (1/√step)")
    print(f"{'='*60}\n")
