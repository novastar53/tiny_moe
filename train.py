#!/usr/bin/env python
# coding: utf-8
# Let's Train Tiny MoE
# Author: Vikram Pawar (pvikram035 [at] gmail [dot] com)

import argparse
import json
import signal
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from pathlib import Path
from pprint import pformat
from time import perf_counter
from dataclasses import dataclass

from matplotlib import pyplot as plt

import numpy as np
import jax
from jax.sharding import Mesh, PartitionSpec, NamedSharding
import flax
import optax

from checkpoint_download import hf_run_name, remote_checkpoint
from logging_config import setup_logging
from model_sharding import sharding_summary, validate_expert_mesh
from config import ABLATIONS, Config
from training_checks import checked_losses
from training_timing import TrainingTimer
from training_checkpoint import (
    restore_training_with_loaders,
    save_training,
    training_checkpoints,
)
from dataloader import create_training_loaders
from utils import (
    generate_readable_code,
    create_training_state,
    step_fn,
    append_to_csv,
    append_routing_metrics,
    run_validation,
    inverse_sqrt_schedule,
    plot_lr_schedule,
)


parser = argparse.ArgumentParser(description="Train Tiny MoE")
source = parser.add_mutually_exclusive_group()
source.add_argument(
    "--resume",
    type=Path,
    metavar="RUN_CHECKPOINT_DIR",
    help="Restore a local run's checkpoint directory",
)
source.add_argument(
    "--resume-hf",
    type=hf_run_name,
    metavar="RUN_NAME",
    help="Restore a training run from --hf-repo",
)
parser.add_argument(
    "--resume-step",
    type=int,
    metavar="STEP",
    help="Select a checkpoint for --resume or --resume-hf (default: latest complete)",
)
parser.add_argument(
    "--stop-after-steps",
    type=int,
    metavar="N",
    help="Stop after N additional updates, preserving the full learning-rate schedule",
)
parser.add_argument(
    "--checkpoint-interval",
    type=int,
    metavar="N",
    help="Save at multiples of N global updates (default: 10000)",
)
parser.add_argument(
    "--remat-experts",
    action=argparse.BooleanOptionalAction,
    default=Config.default_remat_experts,
    help="Recompute expert MLP activations during backpropagation (default: on)",
)
parser.add_argument(
    "--hf-repo",
    metavar="OWNER/NAME",
    help="Upload completed training checkpoints to an existing Hugging Face model repo",
)
parser.add_argument(
    "--log-dir",
    type=Path,
    help="Directory for logs, metrics and plots (checkpoints stay in training_runs)",
)
parser.add_argument(
    "--max-cached-shards",
    type=int,
    metavar="N",
    help=(
        "Keep at most N downloaded training shards "
        "(default: unlimited, 1 disables prefetch)"
    ),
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
if args.stop_after_steps is not None and args.stop_after_steps < 1:
    parser.error("--stop-after-steps must be a positive integer")
if args.checkpoint_interval is not None and args.checkpoint_interval < 1:
    parser.error("--checkpoint-interval must be a positive integer")
resuming = args.resume is not None or args.resume_hf is not None
if args.resume_hf is not None and args.hf_repo is None:
    parser.error("--resume-hf requires --hf-repo OWNER/NAME")
if args.resume_step is not None:
    if not resuming:
        parser.error("--resume-step requires --resume or --resume-hf")
    if args.resume_step < 0:
        parser.error("--resume-step must be nonnegative")
if args.hf_repo is not None:
    from huggingface_hub import get_token
    from huggingface_hub.utils import validate_repo_id

    try:
        validate_repo_id(args.hf_repo)
    except ValueError as error:
        parser.error(str(error))
    if "/" not in args.hf_repo:
        parser.error("--hf-repo requires OWNER/NAME")
    if not get_token():
        parser.error("--hf-repo requires HF_TOKEN or a Hugging Face login")
if args.max_cached_shards is not None and args.max_cached_shards < 1:
    parser.error("--max-cached-shards must be a positive integer")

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
log_dir = args.log_dir or output_dir / config.name / "logs"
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

train_logger.info(f"Ablation: {args.ablation}")
train_logger.info(f"Model config:\n{pformat(config)}")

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
if args.checkpoint_interval is not None:
    trconf.checkpoint_interval = args.checkpoint_interval


if resuming:
    train_logger.info(
        f"Preparing checkpoint restore from {args.resume or args.resume_hf}"
    )
else:
    train_logger.info(f"Initialization seed: {args.seed}")

m, optimizer, weight_decay_param_count = create_training_state(
    config,
    mesh,
    seed=args.seed,
    abstract=resuming,
    max_lr=trconf.max_lr,
    warmup_steps=trconf.warmup_steps,
    max_grad_norm=trconf.max_grad_norm,
    adam_b1=trconf.adam_b1,
    adam_b2=trconf.adam_b2,
    weight_decay=trconf.weight_decay,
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


make_loaders = partial(
    create_training_loaders,
    dirpath="datasets/fineweb-edu/fineweb100B",
    batch_size=trconf.mB,
    block_size=trconf.T,
    max_cached_shards=args.max_cached_shards,
)
if args.max_cached_shards is not None:
    train_logger.info(f"Training shard cache limit: {args.max_cached_shards}")
if resuming:
    checkpoint_source = (
        remote_checkpoint(
            args.hf_repo, args.resume_hf, args.resume_step, staging_dir=output_dir
        )
        if args.resume_hf is not None
        else nullcontext((args.resume.resolve(), args.resume_step))
    )
    with checkpoint_source as (directory, selected):
        step, train_dl, val_dl = restore_training_with_loaders(
            directory, m, optimizer, trconf, mesh, make_loaders, step=selected
        )
    train_logger.info(f"Restored step {step} from {args.resume or args.resume_hf}")
else:
    train_dl, val_dl = make_loaders()

train_logger.info(
    f"Verified {config.n_experts} experts per layer across {num_devices} devices "
    f"({config.n_experts // num_devices} per device) in all {config.n_layer} layers"
)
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

# Defer termination until the optimizer and both data cursors agree.
stop_time = None


def request_stop(signum, frame):
    global stop_time
    if stop_time is None:
        stop_time = perf_counter()


def stop_requested() -> bool:
    return stop_time is not None


timing_path = log_dir / f"{run_name}_timing.csv"


def record_duration(step: int, event: str, seconds: float) -> None:
    train_logger.info(f"{event} | step: {step} | duration: {seconds:.3f}s")
    append_to_csv(timing_path, [step, event, seconds])


checkpoint_dir = output_dir / config.name / "checkpoints" / run_name
train_logger.info(f"Checkpoint directory: {checkpoint_dir}")
if args.hf_repo:
    train_logger.info(f"Uploading checkpoints to {args.hf_repo}/checkpoints/{run_name}")
with (
    mesh,
    train_dl.prefetch(enabled=not args.no_prefetch),
    training_checkpoints(
        checkpoint_dir, args.hf_repo, should_stop=stop_requested
    ) as (checkpoints, uploads),
):
    save_checkpoint = partial(
        save_training,
        checkpoints,
        m,
        optimizer,
        trconf,
        train_dl,
        val_dl,
        uploads=uploads,
    )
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
    stop_step = trconf.max_steps
    if args.stop_after_steps is not None:
        stop_step = min(stop_step, initial_step + args.stop_after_steps)
        initial_cursors = {"train": train_dl.cursor(), "val": val_dl.cursor()}
    train_logger.info(f"Starting from step: {initial_step} | target: {stop_step}")
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    timer = TrainingTimer(initial_step)
    try:
        while step < stop_step and not stop_requested():
            batch, target = train_dl()
            batch = jax.device_put(batch.squeeze(), data_sharding)
            target = jax.device_put(target.squeeze(), data_sharding)
            log_step = (step + 1) % trconf.print_interval == 0
            result = step_fn(m, optimizer, batch, target, return_routing=log_step)
            step += 1  # Python-side counter, no sync
            if stop_requested():
                break

            validate = trconf.val and step % trconf.val_interval == 0
            checkpoint = step % trconf.checkpoint_interval == 0
            if not (log_step or validate or checkpoint):
                continue

            # Finish queued updates before timing validation or checkpoint I/O.
            jax.block_until_ready((result, optimizer.step.value))
            if stop_requested():
                break
            if log_step:
                progress = timer.report(step, stop_step, trconf.num_tokens_per_batch)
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
                if stop_requested():
                    break
                if validate:
                    train_logger.info(f"Running validation at step {step}...")
                    with timer.measure(step, "validation", record_duration):
                        metrics = run_validation(
                            m,
                            val_dl,
                            data_sharding,
                            num_batches=trconf.val_batches,
                            should_stop=stop_requested,
                        )
                    if metrics is None:
                        train_logger.info(f"Interrupted validation at step {step}")
                        break
                    val_loss, val_logits_loss = metrics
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
                        save_checkpoint()

        if stop_requested():
            train_logger.warning(f"Stop requested at step {step}, finalizing checkpoints")
        if step > initial_step and checkpoints.latest_step() != step:
            jax.block_until_ready(optimizer.step.value)
            # A graceful stop or the last update can fall between logging steps.
            checked_losses(step, "training", result[:4])
            train_logger.info(f"Saving final training checkpoint at step {step}")
            with timer.measure(step, "checkpoint", record_duration):
                save_checkpoint()
        if args.stop_after_steps is not None:
            checkpoint_step = checkpoints.latest_step()
    finally:
        if train_losses and not stop_requested():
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

if stop_requested():
    record_duration(step, "shutdown", perf_counter() - stop_time)
    train_logger.warning(f"Training stopped at step {step}")
else:
    if args.stop_after_steps is not None:
        # Publish only after all checkpoint writes and uploads have succeeded.
        summary = {
            "run_name": run_name,
            "hf_repo": args.hf_repo,
            "resume_hf": args.resume_hf,
            "initial_step": initial_step,
            "final_step": int(optimizer.step.value),
            "checkpoint_step": checkpoint_step,
            "initial_cursors": initial_cursors,
            "final_cursors": {"train": train_dl.cursor(), "val": val_dl.cursor()},
        }
        with (log_dir / f"{run_name}_summary.json").open("x") as stream:
            json.dump(summary, stream, indent=2)
    train_logger.info(f"Training completed at step {step}.")
