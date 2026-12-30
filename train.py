#!/usr/bin/env python
# coding: utf-8
# Let's Train Tiny MoE
# Author: Vikram Pawar (pvikram035 [at] gmail [dot] com)

import argparse
import signal
from datetime import datetime
from pathlib import Path
from pprint import pformat
from dataclasses import dataclass

from matplotlib import pyplot as plt

import numpy as np
import jax
from jax.sharding import Mesh, PartitionSpec, NamedSharding
import flax
import flax.nnx as nnx
import optax

from logging_config import setup_logging
from model_sharding import sharding_summary, validate_expert_mesh
from config import ABLATIONS, Config
from training_checks import checked_losses
from training_timing import TrainingTimer
from training_checkpoint import new_checkpoints, restore_training, save_training
from dataloader import BlendedCloudDataLoader, DataLoader, HuggingfaceDataLoader
from utils import (
    generate_readable_code,
    create_sharded_model,
    step_fn,
    training_transform,
    append_to_csv,
    append_routing_metrics,
    run_validation,
    inverse_sqrt_schedule,
    plot_lr_schedule,
)


parser = argparse.ArgumentParser(description="Train Tiny MoE")
parser.add_argument(
    "--resume",
    type=Path,
    metavar="RUN_CHECKPOINT_DIR",
    help="Restore the latest complete step from a previous run's checkpoint directory",
)
parser.add_argument(
    "--remat-experts",
    action=argparse.BooleanOptionalAction,
    default=Config.default_remat_experts,
    help="Recompute expert MLP activations during backpropagation (default: on)",
)
parser.add_argument(
    "--no-prefetch",
    action="store_true",
    help="Read training shards synchronously instead of keeping one shard ahead",
)
parser.add_argument(
    "--ablation",
    choices=ABLATIONS,
    default="baseline",
    help="Change one auxiliary loss or value residual setting",
)
parser.add_argument("--seed", type=int, default=1337, help="Model initialization seed")
args = parser.parse_args()

print(f"Jax Version: {jax.__version__}")
print(f"Flax Version: {flax.__version__}")

config = Config(**ABLATIONS[args.ablation])
mesh = Mesh(jax.devices(), ["devices"])
num_devices = mesh.size
try:
    validate_expert_mesh(config, mesh)
except ValueError as error:
    parser.error(str(error))

# Set up logging
output_dir = Path("training_runs").absolute()
timestamp = datetime.now().strftime("%Y%m%d")
random_code = generate_readable_code()
run_name = f"run_{timestamp}_{random_code}"
log_dir = output_dir / config.name / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
train_logger = setup_logging(log_dir, f"output_{run_name}")
train_logger.info(f"Run: {run_name}")
train_logger.info(f"Log directory: {log_dir}")
train_logger.info(f"Output dir: {output_dir}")

jax.print_environment_info()
train_logger.info(f"Flax version: {flax.__version__}")
train_logger.info(f"Optax version: {optax.__version__}")
device = jax.default_backend()
train_logger.info(f"Platform: {device}")
train_logger.info(f"Devices ({num_devices}): {mesh.devices.tolist()}")


# Set the default precision for matrix multiplication
#####################################
##        jax.lax matmul presets   ##
#####################################
## 'ANY_F8_ANY_F8_F32',
## 'ANY_F8_ANY_F8_F32_FAST_ACCUM'
## 'ANY_F8_ANY_F8_ANY'
## 'ANY_F8_ANY_F8_ANY_FAST_ACCUM'
## 'F16_F16_F16'
## 'F16_F16_F32'
## 'BF16_BF16_BF16'
## 'BF16_BF16_F32'
## 'BF16_BF16_F32_X3'
## 'BF16_BF16_F32_X6'
## 'TF32_TF32_F32'
## 'TF32_TF32_F32_X3'
## 'F32_F32_F32'
## 'F64_F64_F64'
#####################################
jax.config.update("jax_default_matmul_precision", "BF16_BF16_F32")

# Create model

rngs = nnx.Rngs(default=jax.random.key(args.seed), gate_noise=jax.random.key(42))

train_logger.info(f"Ablation: {args.ablation} | initialization seed: {args.seed}")
train_logger.info(f"Model config:\n{pformat(config)}")

m = create_sharded_model(config, mesh, rngs)
train_logger.info(
    f"Verified {config.n_experts} experts per layer across {num_devices} devices "
    f"({config.n_experts // num_devices} per device) in all {config.n_layer} layers"
)

# Set up training config


@dataclass
class TrainerConfig:
    num_tokens: int = int(100e9)
    mB: int = 8 * num_devices
    T: int = config.block_size
    num_tokens_per_batch: int = mB * T
    max_steps: int = int(num_tokens // num_tokens_per_batch)
    max_lr: float = 8e-3
    min_lr: float = max_lr * 0.1
    max_grad_norm: float = 1.0  # Clip gradients to this norm
    weight_decay: float = 0.1  # Weight decay for adamw
    adam_b1: float = 0.9
    adam_b2: float = 0.95
    warmup_steps: int = max_steps // 100
    print_interval: int = 100
    val: bool = True
    val_interval: int = 5000
    val_batches: int = 50  # Number of batches to use for validation
    checkpoint_interval: int = 10000


trconf = TrainerConfig()


tx, weight_decay_param_count = training_transform(
    m,
    max_lr=trconf.max_lr,
    warmup_steps=trconf.warmup_steps,
    max_grad_norm=trconf.max_grad_norm,
    adam_b1=trconf.adam_b1,
    adam_b2=trconf.adam_b2,
    weight_decay=trconf.weight_decay,
)
optimizer = nnx.Optimizer(m, tx, wrt=nnx.Param)
layout = sharding_summary(m, optimizer)
train_logger.info(
    f"Parameters: {layout['total_params']:,} total | "
    f"{layout['sharded_params']:,} sharded | {layout['replicated_params']:,} replicated"
)
param_gib = layout["parameter_bytes_per_device"] / 2**30
adam_gib = layout["optimizer_bytes_per_device"] / 2**30
train_logger.info(
    f"Estimated storage per device: {param_gib:.2f} GiB parameters + "
    f"{adam_gib:.2f} GiB AdamW = {param_gib + adam_gib:.2f} GiB "
    "(excludes gradients, activations and temporary buffers)"
)
train_logger.info(f"Weight decay param count: {weight_decay_param_count:,}")
train_logger.info(f"Training config:\n{pformat(trconf)}")
train_logger.info(f"Effective batch size per device: {trconf.mB // num_devices}")
assert trconf.mB * trconf.T == trconf.num_tokens_per_batch

# Plot learning rate schedule before training
print("\n" + "="*60)
print("Learning Rate Schedule Visualization")
print("="*60 + "\n")

plot_lr_schedule(
    max_steps=trconf.max_steps,
    max_lr=trconf.max_lr,
    warmup_ratio=trconf.warmup_steps / trconf.max_steps,
    width=100,
    height=20,
)

# Set up Dataloader

#train_dl = DataLoader(dirpath="datasets/panchatantra-ryder/processed",
#                      batch_size=trconf.mB,
#                      block_size=trconf.T,
#                      device_rank=1,
#                      label="train")


train_dl = HuggingfaceDataLoader(dirpath="datasets/fineweb-edu/fineweb100B",
                                 batch_size=trconf.mB,
                                 block_size=trconf.T,
                                 device_rank=1,
                                 label="train")

val_dl = HuggingfaceDataLoader(dirpath="datasets/fineweb-edu/fineweb100B",
                               batch_size=trconf.mB,
                               block_size=trconf.T,
                               device_rank=1,
                               label="val",
                               quiet=True)

if args.resume is not None:
    step = restore_training(
        args.resume.resolve(), m, optimizer, trconf, train_dl, val_dl, mesh
    )
    train_logger.info(f"Restored step {step} from {args.resume}")

# Defer termination until the optimizer and both data cursors agree.
stop_requested = False


def request_stop(signum, frame):
    global stop_requested
    stop_requested = True


timing_path = log_dir / f"{run_name}_timing.csv"


def record_duration(step: int, event: str, seconds: float) -> None:
    train_logger.info(f"{event} | step: {step} | duration: {seconds:.3f}s")
    append_to_csv(timing_path, [step, event, seconds])


checkpoint_dir = output_dir / config.name / "checkpoints" / run_name
train_logger.info(f"Checkpoint directory: {checkpoint_dir}")
with (
    mesh,
    new_checkpoints(checkpoint_dir) as checkpoints,
    train_dl.prefetch(enabled=not args.no_prefetch),
):
    train_losses = []
    append_to_csv(timing_path, ["step", "event", "duration_seconds"])
    append_to_csv(
        log_dir / f"{run_name}_train.csv",
        [
            "step",
            "lr",
            "loss",
            "logits_loss",
            "load_balance_loss",
            "z_loss",
            "time",
            "tokens_processed",
            "tokens_per_sec",
            "elapsed_seconds",
            "eta_seconds",
        ],
    )
    if trconf.val:
        append_to_csv(
            log_dir / f"{run_name}_val.csv",
            ["step", "loss", "logits_loss"],
        )
    train_logger.info(f"Starting from step: {optimizer.step.value.item()}")
    data_sharding = NamedSharding(
        mesh,
        PartitionSpec(
            "devices",
        ),
    )
    m.train(
        add_noise=False,
        load_balance_loss=True,
        z_loss=True,
        remat_experts=args.remat_experts,
    )
    train_logger.info(f"Rematerialize expert MLPs: {args.remat_experts}")
    routing_path = log_dir / f"{run_name}_routing.csv"
    step = int(optimizer.step.value)  # Sync once at start
    initial_step = step
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    timer = TrainingTimer(initial_step)
    try:
        while step < trconf.max_steps and not stop_requested:
            batch, target = train_dl()
            batch = jax.device_put(batch.squeeze(), data_sharding)
            target = jax.device_put(target.squeeze(), data_sharding)
            log_step = (step + 1) % trconf.print_interval == 0
            result = step_fn(m, optimizer, batch, target, return_routing=log_step)
            step += 1  # Python-side counter, no sync

            validate = trconf.val and step % trconf.val_interval == 0
            checkpoint = step % trconf.checkpoint_interval == 0
            if not (log_step or validate or checkpoint):
                continue

            # Finish queued updates before timing validation or checkpoint I/O.
            jax.block_until_ready((result, optimizer.step.value))
            if log_step:
                progress = timer.report(
                    step, trconf.max_steps, trconf.num_tokens_per_batch
                )
            with timer.exclude():
                losses = checked_losses(step, "training", result[:4])
                if log_step:
                    (
                        avg_loss_val,
                        logits_loss_val,
                        load_balance_loss_val,
                        z_loss_val,
                    ) = losses
                    iter_time = progress.seconds_per_step
                    tokens_per_sec = progress.tokens_per_second
                    tokens_processed = step * trconf.mB * trconf.T
                    lr = inverse_sqrt_schedule(
                        step - 1, trconf.max_lr, trconf.warmup_steps
                    )
                    routing = jax.device_get(result[4])
                    append_routing_metrics(routing_path, step, routing)

                    # Calculate elapsed and ETA
                    elapsed_seconds = progress.elapsed_seconds
                    elapsed_hours = int(elapsed_seconds // 3600)
                    elapsed_minutes = int((elapsed_seconds % 3600) // 60)
                    elapsed_secs = int(elapsed_seconds % 60)
                    elapsed_str = f"{elapsed_hours}h {elapsed_minutes}m {elapsed_secs}s"

                    eta_seconds = progress.eta_seconds
                    eta_hours = int(eta_seconds // 3600)
                    eta_minutes = int((eta_seconds % 3600) // 60)
                    eta_str = f"{eta_hours}h {eta_minutes}m"

                    train_losses.append((step, avg_loss_val))
                    append_to_csv(
                        log_dir / f"{run_name}_train.csv",
                        [
                            step,
                            lr,
                            avg_loss_val,
                            logits_loss_val,
                            load_balance_loss_val,
                            z_loss_val,
                            iter_time * 1000,
                            tokens_processed,
                            tokens_per_sec,
                            elapsed_seconds,
                            eta_seconds,
                        ],
                    )
                    train_logger.info(
                        f"{step} | lr: {lr:0.4f} | "
                        f"loss: {avg_loss_val:0.4f} | "
                        f"logits loss: {logits_loss_val:0.4f} | "
                        f"load balance loss: {load_balance_loss_val:0.4f} | "
                        f"z loss: {z_loss_val:0.4f} | "
                        f"overflow: {routing['overflow'].mean():.2%} | "
                        f"unrouted: {routing['unrouted'].mean():.2%} | "
                        f"avg iter time: {iter_time*1000:0.2f}ms | "
                        f"avg tok/sec: {tokens_per_sec:,.2f} | "
                        f"tokens processed: {tokens_processed:,} | "
                        f"elapsed: {elapsed_str} | "
                        f"ETA: {eta_str}"
                    )
                if validate:
                    train_logger.info(f"Running validation at step {step}...")
                    with timer.measure(step, "validation", record_duration):
                        val_loss, val_logits_loss = run_validation(
                            m, val_dl, data_sharding, num_batches=trconf.val_batches
                        )
                    checked_losses(step, "validation", (val_loss, val_logits_loss))
                    train_logger.info(
                        f"Validation | step: {step} | loss: {val_loss:.4f} | "
                        f"logits loss: {val_logits_loss:.4f}"
                    )
                    append_to_csv(
                        log_dir / f"{run_name}_val.csv",
                        [step, val_loss, val_logits_loss],
                    )
                if checkpoint:
                    train_logger.info(f"Saving training checkpoint at step {step}")
                    with timer.measure(step, "checkpoint", record_duration):
                        save_training(checkpoints, m, optimizer, trconf, train_dl, val_dl)

        if step > initial_step and checkpoints.latest_step() != step:
            jax.block_until_ready(optimizer.step.value)
            # A graceful stop or the last update can fall between logging steps.
            checked_losses(step, "training", result[:4])
            train_logger.info(f"Saving final training checkpoint at step {step}")
            with timer.measure(step, "checkpoint", record_duration):
                save_training(checkpoints, m, optimizer, trconf, train_dl, val_dl)
        if stop_requested:
            train_logger.warning(f"Training stopped at step {step}")
        else:
            train_logger.info("Training completed.")
    finally:
        plt.figure(figsize=(7, 5))
        plt.plot(
            [x[0] for x in train_losses],
            [x[1] for x in train_losses],
            label="train loss",
        )
        plt.yticks(ticks=np.arange(0, 12, 0.5))
        plt.grid()
        plt.legend()
        plt.savefig(
            log_dir / f"{run_name}_train.png",
            dpi=300,
            bbox_inches="tight",
            transparent=True,
        )
