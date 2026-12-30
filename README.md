# Tiny MoE

<img src="assets/tiny_moe.png" style="width: 50%; height: auto;" />

Tiny MoE is a decoder-only language model built with JAX and Flax NNX.
You can [run the tests](#tests) or [compare training settings on CPU](#auxiliary-loss-and-value-residual-ablations)
using local data. The [full training script](#training) targets 100 billion FineWeb tokens.

## Installation

Use Python 3.13.1. The project pins JAX 0.7.1 and Flax 0.11.1 in
[pyproject.toml](pyproject.toml). Run `make uv` if you need to install uv.
Choose `make cpu` for CPU or `make cuda` for NVIDIA GPUs with CUDA 12.

```bash
git clone https://github.com/novastar53/tiny_moe.git
cd tiny_moe
make cpu
source .venv/bin/activate
```

## Model architecture

Every [transformer block](tiny_moe.py) applies causal grouped-query attention
followed by a mixture of experts. Both sublayers use pre-RMSNorm and residual
connections. The input embedding also serves as the output projection.

- [Attention](modules/attn.py) uses the same causal sliding window in all 30
  layers. With `window_size=(512, 0)`, each token attends to itself and up to
  512 previous tokens on every backend. A negative left radius allows all
  earlier tokens. Attention uses rotary position embeddings and normalizes
  queries and keys. RoPE angles are computed in FP32 so adjacent positions
  remain distinct in long sequences. Later layers can reuse first-layer values.
- [Routing](modules/moe.py) selects two of eight experts per token by default.
  Each sequence gets a fixed budget per expert based on `block_size`. The
  router assigns slots in token order, so extending a prompt preserves earlier
  routing decisions. With the 4,096-token training configuration, each expert
  can accept 1,280 tokens per sequence. Short prompts allocate at most one
  slot per input token per expert.
  Dropped routes contribute zero. Surviving routes retain their router weights.
- Each expert applies a gated MLP with a squared ReLU activation. The model
  shards experts across devices and distributes sequences across the batch.

## Tests

Run the regression suite from the repository root. It uses synthetic inputs and
temporary checkpoints. It covers causal routing, overflow gradients, RoPE,
value residuals, loss computation, prefetching and checkpoint recovery.

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 python -m unittest discover -s tests -v
```

The suite also runs with one or eight virtual CPU devices. Set the device count
before Python starts.

### Local rex regression tests

With rex 0.2.0, Git and rsync 3 on your PATH, run both workflows locally
from the activated CPU environment.

```bash
python -m unittest tests.test_rex_local -v
```

Test discovery also runs these tests when rex is installed. Each test creates
a temporary Git repository from selected current source files, including
uncommitted edits, and runs rex with `--host local`. The tests reuse the
active Python interpreter and isolate the rex registry, worker and snapshots.
They exercise hardware matching, dry run, checkout, preflight, execution,
streaming and a verified artifact pull. No SSH, GPU, Hub login or external
dataset is required.

- The CPU smoke test runs two synthetic optimizer updates with XLA attention.
- Recovery uploads a tiny Orbax checkpoint to an offline fixture at step 2.
  A separate process downloads it and saves step 3. The test compares model
  and optimizer state and both dataset cursors with uninterrupted training.
  The real learning-rate chart renders a bounded sample of the full schedule,
  including the warmup peak and final update.

The [GPU smoke test](#gpu-smoke-test-with-rex) and
[Hub recovery workload](#checkpoint-recovery-with-rex) still require a CUDA
worker to verify Flash Attention and the live transfer path.

## Training

[config.py](config.py) defines the architecture shared by training, evaluation
and generation. The production model has 30 layers, width 672, 12 query heads,
four key/value heads and a context length of 4,096. It uses Flash Attention
on GPU and XLA elsewhere. Training presets override only the selected experiment
settings.

The eight experts per layer support **1, 2, 4 or 8 devices**. Training uses
all devices visible to JAX. Set `CUDA_VISIBLE_DEVICES` before starting Python
to select a compatible subset. For example, on a host with three GPUs, use
`CUDA_VISIBLE_DEVICES=0,1 python train.py` to train on two.

[Device validation](model_sharding.py) rejects incompatible device counts
before model allocation. After initialization or checkpoint restoration,
it checks that every expert kernel and enabled bias is split along the expert
axis. A single device holds all eight experts. The startup log reports
sharded and replicated parameter counts from the actual arrays, including
replicated routers. Per-device storage estimates cover parameters and AdamW
state. Gradients, activations and temporary buffers require additional memory.
The rex GPU reports include the same counts and byte estimates under `sharding`.

[train.py](train.py) downloads missing GPT-2 tokenized shards from `kjj0/fineweb100B-gpt2` into
`datasets/fineweb-edu/fineweb100B`. For a short local run, use the
[byte-level pilot](#auxiliary-loss-and-value-residual-ablations).

```bash
python train.py
```

Use the same training checkpoint to [evaluate the model](#evaluate-a-checkpoint)
or [generate text](#generate-text).

### Training time and ETA

In `*_train.csv`, `time` is milliseconds per update and `tokens_per_sec` is
training throughput over the latest logging interval. Both include batch
loading and JAX compilation, and exclude logging, validation and checkpoint
writes. The first interval may be slower while JAX compiles.

`elapsed_seconds` includes all time since the training loop started or resumed.
`eta_seconds` multiplies the remaining steps by the average wall time per
completed step in this process. The log and `*_timing.csv` record validation
and checkpoint durations separately, including the final save.

### Losses and routing diagnostics

Routing probabilities, router z-loss, and cross-entropy use FP32. Training and
validation project at most 128 positions per sequence at a time and recompute
the projection during backpropagation. Calling the model directly still returns
the full logits. By default, training sums the auxiliary losses across layers
and weights them with
`load_balance_loss_coeff` and `z_loss_coeff`.

At each print interval, the training CSV includes `logits_loss` for the
sampled batch. The corresponding `*_routing.csv` has one row per layer.
Layer and expert indices start at zero.

| Field | Meaning |
| --- | --- |
| `requested_i`, `accepted_i` | Routes to expert i before and after capacity limits |
| `overflow` | Fraction of all requested routes dropped |
| `unrouted` | Fraction of tokens with no surviving route |
| `entropy` | Mean router entropy in nats before top-k selection |
| `top_k_mass` | Mean probability assigned to the selected experts before capacity limits |

### Auxiliary loss and value residual ablations

Run a small, single-device byte-level experiment on the bundled
[Panchatantra text](datasets/panchatantra-ryder/panchatantra-ryder-clean.txt).
Choose a fresh output path. Each trial appends one row to the new CSV.

```bash
JAX_PLATFORMS=cpu python run_ablations.py --output panchatantra.csv
```

The pilot uses three layers, width 32, eight experts, top-2 routing and capacity
factor 1.25. Each seed (1337, 1338, 1339) fixes initialization and the order of
128 training batches of 4 × 64 bytes from the first 90% of the text. All trials
score the same 8,192 target bytes from the last 10%. Use `--steps`, `--seeds`
and `--variants` to narrow the comparison. The baseline always runs first.

The baseline sums auxiliary losses over layers with a balance weight of 0.01
and a z-loss weight of 0.0005. The first layer supplies V₁. Later layers use
`V + (1 − λ) V₁` by default. The interpolation preset uses
`λ V + (1 − λ) V₁` with λ clipped to [0, 1]. Each learned λ starts at 0.5.

#### CPU pilot results

Each row averages three seeds. Validation cross-entropy (CE) is measured in
nats per byte and excludes auxiliary penalties. Lower is better. The Δ column
compares each trial with the baseline for the same seed. Overflow and unrouted
fractions average over training steps and layers.

| Preset | Setting | Validation CE | Δ CE | Overflow | Unrouted |
| --- | --- | ---: | ---: | ---: | ---: |
| `baseline` | Additive values, summed losses | 3.0637 | — | 31.1% | 19.5% |
| `no-balance` | Balance weight 0 | 3.0961 | +0.0324 | 66.2% | 64.7% |
| `double-balance` | Balance weight 0.02 | 3.0390 | -0.0247 | 28.1% | 17.2% |
| `no-z` | Z-loss weight 0 | 3.0399 | -0.0238 | 30.6% | 19.4% |
| `double-z` | Z-loss weight 0.001 | 3.0523 | -0.0114 | 30.7% | 18.3% |
| `mean-aux` | Average both penalties over layers | 3.0804 | +0.0166 | 36.5% | 24.5% |
| `no-value` | Use only the current layer’s values | 3.0655 | +0.0017 | 31.9% | 20.3% |
| `interpolate` | Mix current and first-layer values | 3.0321 | -0.0316 | 30.4% | 18.8% |

Removing load balancing more than doubled overflow and raised validation CE
on all three seeds. Interpolation had the lowest mean CE, but most of its
gain came from seed 1339 and it performed worse on seed 1337. These short
byte-level runs leave the best settings for the 30-layer model uncertain.
The training defaults remain unchanged.

For the full FineWeb training schedule, `train.py` accepts the same presets
via `--ablation` and an initialization seed via `--seed`. Resume with the
original preset. Checkpoints created before these options use summed losses
and additive residuals.

### GPU smoke test with rex

[remote.toml](remote.toml) runs [gpu_smoke.py](gpu_smoke.py) by default.
It requests one idle CUDA GPU and uses the locked CUDA dependencies. The
resource thresholds are initial estimates for this test. A passing result
does not establish that the full 30-layer training batch fits.

The test uses two layers and one synthetic 4,096-token sequence per GPU.
It keeps the production BF16 compute, 56-dimensional heads, Flash Attention
window, experts and vocabulary. Two forward and backward passes exercise
the training loss and AdamW updates with a short warmup. The test fails on
CPU fallback, invalid expert partition counts, non-finite losses or weights,
a stalled optimizer, or unchanged first-layer output projections. It reads
no FineWeb shards and creates no checkpoints. No Hugging Face token is needed.

Use [rex 0.2.0](https://github.com/novastar53/remote-experiment-runner)
on the controller. Run `rex doctor` to check local tools. The x86-64 Linux
SSH worker needs Python 3.11+, uv, Git, tmux, rsync 3, `nvidia-smi` and a
driver compatible with CUDA 12. Replace `gpu-server` with the
SSH alias and choose a fresh run ID. Rex checks out the remote Git revision.
Ensure it contains the smoke test, model changes and `uv.lock`. The default
ref is `main`. Add `--ref COMMIT_SHA` to select a different pushed revision.

```bash
rex requirements --config remote.toml
rex start --config remote.toml --host gpu-server --run-id tiny-moe-smoke-001 --dry-run
rex match --config remote.toml --host gpu-server
rex start --config remote.toml --host gpu-server --run-id tiny-moe-smoke-001
rex stream tiny-moe-smoke-001
rex status tiny-moe-smoke-001 --json
rex pull tiny-moe-smoke-001 --json
```

Before releasing the worker, check the pull's `snapshot.run_id`,
`snapshot.state` (`completed`) and `snapshot.final` (`true`). Open
`artifacts/gpu_smoke.json` under the exact `directory` returned by the pull.
Check that the report has the same run ID and `"status": "passed"`.
The report includes devices, model settings, losses, overflow and step times.
Times include JAX compilation and are unsuitable for throughput comparisons.

To run directly on a CUDA worker after installing the CUDA dependencies,
use a fresh output directory. Adjust `--layers` to test a different depth.

```bash
python gpu_smoke.py --layers 2 --output-dir /tmp/tiny-moe-smoke-001
```

### Benchmarking expert rematerialization with rex

Training recomputes expert MLP activations during backpropagation by default.
Routing and communication stay outside the recomputed region. Use
`python train.py --no-remat-experts` to retain the activations instead.
The existing `--remat-experts` flag still explicitly enables recomputation.
Either mode can resume the same checkpoint.

Use the `benchmark` profile to compare both modes on the same worker.
It runs the full 30-layer model with eight synthetic 4,096-token sequences
per GPU, one GPU by default. The initial screen of 70 GiB free VRAM and
32 GiB free host RAM is an estimate. Either mode may run out of memory.
Use a fresh ID and a pushed revision containing the benchmark.

```bash
rex match --config remote.toml --profile benchmark --host gpu-server
rex start --config remote.toml --profile benchmark --host gpu-server --run-id tiny-moe-bench-001
rex stream tiny-moe-bench-001
rex pull tiny-moe-bench-001 --json
```

The two modes run sequentially in fresh processes with identical seeds and
inputs. Each performs two untimed updates and ten timed updates. All twelve
use the ordinary training step with routing diagnostics disabled. Only the
smoke test reports per-step overflow.

Both modes use the production AdamW settings and 100 billion token schedule.
Learning-rate warmup scales with the global batch size (30,517 steps with
one GPU at the default benchmark batch size). The two untimed updates count
toward that schedule. Each report records the settings in `benchmark.optimizer`.

The `benchmark` field reports mean synchronized step time in milliseconds and
total tokens per second across all GPUs. Timing excludes input transfer,
warmups and logging. `peak_bytes_in_use` lists JAX allocator peaks per GPU
from initialization through the final step, including warmup. A missing
counter appears as `null`. Other GPU allocations can increase total usage.

Check the pull's run ID and final state as above. Compare
`artifacts/remat_on.json` and `artifacts/remat_off.json` in the returned
snapshot. Rematerialization runs first. If the second process fails, rex
reports failure and the first report remains available to pull.

For a smaller comparison on a CUDA worker, reduce depth and batch size.

```bash
python gpu_smoke.py --benchmark-steps 10 --layers 4 --batch-per-device 2 \
    --output-dir /tmp/tiny-moe-bench-001
```

### Production training with rex

The `train` profile runs the full FineWeb schedule with the default model,
expert rematerialization and a three-shard training cache. It uses 16 sequences
per GPU and sets `XLA_CLIENT_MEM_FRACTION=0.95` with preallocation disabled.
Direct `python train.py` runs default to 8 sequences per device. Use
`--batch-per-device 16` to match the production batch size.

The profile requests one idle CUDA GPU with 70 GiB free VRAM, 32 GiB
available RAM and 80 GiB free disk. These are initial screening thresholds.
Check the
[benchmark](#benchmarking-expert-rematerialization-with-rex) on your hardware.
For multiple GPUs on one host, add `--set resources.gpu_count=2` (or 4 or 8)
to each command. Eight GPUs give one expert per GPU per layer and a global
batch of 128 sequences (524,288 tokens). Preview the plan offline with

```bash
rex start --config remote.toml --profile train --host gpu-server \
    --run-id tiny-moe-train-8gpu --set resources.gpu_count=8 \
    --set 'run.env.TINY_MOE_HF_REPO="OWNER/NAME"' --dry-run
```

Keep the same GPU count and batch size on resume. For checkpoints trained
with the old profile, add `--set 'run.env.TINY_MOE_BATCH_PER_DEVICE="8"'`
to the resume command.

Use a pushed revision containing the training changes. On the worker,
authenticate the SSH user with Hugging Face and grant read and write access
to an existing model repository. Keep tokens out of `remote.toml` and
`--set` because rex records the configuration. Replace `OWNER/NAME` below.
The inner quotes are required for TOML string values.

For RunPod, save a repo-scoped write token as a [RunPod secret](https://docs.runpod.io/pods/templates/secrets)
named `HF_TOKEN`. At Pod creation, bind it in the **Pod template** as
`RUNPOD_HF_TOKEN={{ RUNPOD_SECRET_HF_TOKEN }}`. Use the same binding for
`train` and `recovery`. Smoke tests and benchmarks need no token.

An existing `HF_TOKEN` or Hugging Face login takes precedence. If the SSH
session lacks credentials, Tiny MoE checks `RUNPOD_HF_TOKEN` and then the
literal `HF_TOKEN` or `RUNPOD_HF_TOKEN` assignment in
[`/etc/rp_environment`](https://github.com/runpod/containers/blob/main/container-template/start.sh).
It sets `HF_TOKEN` in the training process without sourcing shell code or
writing a token cache. If a custom image omits that file, expose the token
to the SSH user or run `hf auth login` on the worker.

```bash
rex match --config remote.toml --profile train --host gpu-server
rex start --config remote.toml --profile train --host gpu-server \
    --run-id tiny-moe-train-001 --set 'run.env.TINY_MOE_HF_REPO="OWNER/NAME"'
rex stream tiny-moe-train-001
```

Record the training run name from the `Run:` line in the stream. Each launch
gets its own checkpoint directory under `checkpoints/RUN_NAME/` on the Hub.
To resume on a new worker, use the previous training run name for `RUN_NAME`
and a fresh rex ID. The command below selects the latest complete checkpoint.
Append `--set 'run.env.TINY_MOE_RESUME_STEP="10000"'` to require an exact step.

```bash
rex start --config remote.toml --profile train --host gpu-server \
    --run-id tiny-moe-train-002 --set 'run.env.TINY_MOE_HF_REPO="OWNER/NAME"' \
    --set 'run.env.TINY_MOE_RESUME_HF="RUN_NAME"'
```

Add `--dry-run` to either start command to inspect the plan offline.
Before releasing the worker, confirm the latest checkpoint reached the Hub.
Use `rex pull tiny-moe-train-001 --json` with the appropriate rex ID to
retrieve the console logs, metric CSVs and any final loss plot. Checkpoints
and dataset shards stay out of the pull.

### Short training runs and checkpoint frequency

`--stop-after-steps N` limits the current process to N additional optimizer
updates, capped at the end of the full training schedule. Warmup and learning
rates still follow the 100 billion token schedule. ETA uses the current
process's target. `--checkpoint-interval N` saves at global step multiples
of N (default 10,000). Both flags take positive integers and can change on
resume. A final update between scheduled saves gets its own checkpoint.

```bash
python train.py --stop-after-steps 10 --checkpoint-interval 5
```

For example, resuming at step 7 with those flags saves at 10, 15 and 17.
A successful bounded run writes `*_summary.json` with the starting and ending
optimizer steps, dataset cursors and final checkpoint step. Runs shorter than
the logging interval may have no loss plot or routing CSV.

The rex `train` profile accepts the same controls. Append either or both
options to a fresh or resumed launch.

```bash
--set 'run.env.TINY_MOE_STOP_AFTER_STEPS="10"' \
--set 'run.env.TINY_MOE_CHECKPOINT_INTERVAL="5"'
```

### Checkpoint recovery with rex

The `recovery` profile runs three full-model updates on one worker with the
same GPU requirements and Hugging Face login as the `train` profile. It
downloads FineWeb data and **writes two real checkpoints** to the specified
model repository. Allow time and bandwidth for two uploads and one download.
Use a pushed revision containing [checkpoint_recovery.py](checkpoint_recovery.py).

```bash
rex start --config remote.toml --profile recovery --host gpu-server \
    --run-id tiny-moe-recovery-001 --set 'run.env.TINY_MOE_HF_REPO="OWNER/NAME"'
rex stream tiny-moe-recovery-001
rex status tiny-moe-recovery-001 --json
rex pull tiny-moe-recovery-001 --json
```

The first process trains through step 2 and uploads its scheduled checkpoint.
A separate process restores that exact step from the Hub using the default
save interval and runs one more update. It uploads step 3 under a new training
run name. The workload checks both optimizer steps, checkpoint steps and
dataset cursor continuity. A failure exits without a passing report.

After completion, check the final snapshot and open
`artifacts/checkpoint_recovery.json` under the directory returned by rex.
Verify the rex run ID and `"status": "passed"`. The report identifies both
Hub runs. To test replacement of the entire worker, use the `train` profile
on another instance with the same GPU count and `fresh.run_name` as the source.

### Profiling expert memory and communication

The following commands compare both modes with a small synthetic model,
XLA attention, and no dataset or checkpoint access. Omit `--steps` to compile
without timing updates. Use multiple devices to inspect all-to-all exchanges.

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 python profile_training.py --steps 5
python profile_training.py --steps 5
```

The profiler counts all-to-all operations by payload type in the compiled
training step. On CPU, `u16` carries BF16 bit patterns to avoid widening to
FP32. GPU execution uses native BF16. Check the compiled output on the target
hardware. A single device can report no exchanges.

Saved hidden tensor sizes come from the backward pass before compiler
optimization. Compiled temporary buffer sizes cover the entire step. Neither
measure is a runtime peak memory measurement.

The profiler also compares compiler temporary buffers for the full and chunked
vocabulary projections, including the loss and gradients. That comparison uses a
single device, two sequences of 1,024 tokens, width 64 and 8,192 vocabulary entries.

### Comparing expert implementations

`python benchmark_moe.py --steps 20` compares the padded training implementation
with a single-device prototype that sorts routes and uses `jax.lax.ragged_dot`.
Both apply the same per-sequence capacity limits. The prototype computes one
row per requested route and masks rejected rows. It includes sorting, dispatch,
the three expert projections, gathering, and backward computation in the timing.
It excludes compilation, the optimizer, and cross-device communication.
Use `--fp32` for a higher-precision check. The script checks the relative L2
error of outputs and gradients before timing. Training uses the padded path.

### Training shard prefetch

On resume, the training and validation loaders open the shards named by their
saved cursors and start at the saved token offsets. A later training shard can
be resumed without downloading the first shard. Once restoration succeeds,
the FineWeb loader reads or downloads one training shard ahead on a background
thread. This can use one additional shard of host memory. Use
`python train.py --no-prefetch` for synchronous reads.
For a batch of N inputs, the loader reads N + 1 tokens and advances by N.
The last target becomes the next batch's first input, including across shard
boundaries and dataset wraparound. Existing checkpoints resume at their exact
saved offsets and use this advancement rule from the first resumed batch.
Prefetching leaves the cursor unchanged. A failed shard read raises an
exception when the batch needs it and restores the previous cursor.
Shutdown waits for an active read or download to finish.

### Bounded training shard cache

On an ephemeral instance, use `python train.py --max-cached-shards 3` to
keep the previous, current and prefetched training shards during sequential
training. The limit counts completed training downloads. Allow extra space for
one incoming shard during download and validation. A limit of 1 disables
prefetch. Omitting the flag keeps the existing unlimited download behavior.

Each dataset repository has a dedicated `.tiny-moe-shards-*` cache inside the
dataset directory. The loader uses existing dataset files first. Validation
shards and files outside the managed cache are never evicted. The least
recently read managed shard is evicted after a replacement passes validation.
Resume with the same flag to reuse cached files. Evicted shards are downloaded
again at the saved cursor, so the cache limit can change between runs.

### Checkpoints and recovery

Training saves a complete Orbax checkpoint every 10,000 steps, on completion,
and after a graceful Ctrl+C or SIGTERM. Each run keeps its two newest
checkpoints. The log prints the checkpoint directory for that run.

On a stop request, training finishes the current optimizer update and skips
scheduled validation. If validation is running, it stops between batches,
restores the cursor to the start of the pass and discards partial metrics.
At most two validation batches can be in flight. The latest completed update
is checked and saved once. Shutdown skips the loss plot and records the time
from the first stop request through cleanup in `*_timing.csv`.

Training checks all four losses at logging, validation and checkpoint steps,
including a final save between log entries. It also checks both validation
averages after each validation pass. Before each save, the checkpoint writer
checks the model and optimizer arrays on-device. A NaN or infinity raises
`FloatingPointError` before the new checkpoint can replace a healthy one.

To resume, pass the run's checkpoint directory, replacing RUN_NAME below
with the name from the log.

```bash
python train.py --resume training_runs/Tiny_MoE/checkpoints/RUN_NAME
```

Use `--resume-step STEP` with either local or remote recovery to select an
exact step. By default the loader selects the latest completed step.

The checkpoint restores model parameters, router RNG state,
AdamW state, and both dataset cursors. On resume, `nnx.eval_shape()` builds
model and optimizer templates without allocating a fresh set of weights and
moments. Orbax restores the arrays directly into their target shardings.
Use the same model and trainer configuration, device count, and dataset shards.
A resumed run gets a fresh log and checkpoint directory. The source run stays
intact. Older standalone model or optimizer files do not contain enough state
for this command.

### Upload checkpoints to Hugging Face

For an ephemeral GPU instance, choose an existing Hugging Face model repository
and supply a write token through `HF_TOKEN` or a Hugging Face login. Use a
private repository if the training state should stay private.

```bash
python train.py --hf-repo OWNER/NAME --max-cached-shards 3
```

After Orbax finishes each local save, a single background worker uploads the
complete step to `checkpoints/RUN_NAME/STEP/` in one commit. This includes
the optimizer, router RNG state and dataset cursors. Remote steps are retained.
Omit `--hf-repo` to keep training local. The flag can change on resume.

Allow disk space for three snapshots. Training keeps the newest two locally.
When a third save completes, it waits for the oldest upload to succeed before
evicting that local step. Transient failures get up to three attempts with
one- and two-second delays. A permanent failure or exhausted retries leave
the snapshot on disk and fail the run at eviction or shutdown. Graceful
shutdown lets an active upload finish, then gives the newest queued step
priority over older queued steps. It drains the remaining uploads before exit.
Allow time for pending GPU work, the local save and the upload. A forced
termination can still lose updates since the last completed remote commit.

### Resume on a fresh GPU instance

Use the original run name from the log or the repository's `checkpoints/`
directory. The same Hugging Face repository receives new checkpoints under
a fresh run name, so the token needs read and write access.

```bash
python train.py --hf-repo OWNER/NAME --resume-hf RUN_NAME
python train.py --hf-repo OWNER/NAME --resume-hf RUN_NAME --resume-step 10000
```

The loader pins one Hub revision and selects the highest numeric step with
the required Orbax metadata, manifest and data files. An explicit step must
exist and be complete. Only the selected step downloads into a temporary
directory under `training_runs/`. Allow space for one snapshot during restore.
The loader verifies file paths, sizes and Hub checksums before opening Orbax.
An interrupted transfer or a failed check stops recovery and clears the
temporary files. The loader never silently switches steps after a download
has started. Use either `--resume` or `--resume-hf` for a given run.

### Load a trained model for inference

Pass a run's checkpoint directory to [inference.py](inference.py). The loader
opens the latest completed step read-only. Use `step=10000` to select a
specific retained step. Only model state is restored. The optimizer and
training data are unnecessary.

```python
import jax.numpy as jnp
from inference import get_logits, get_tokenizer, load_model

model = load_model("training_runs/Tiny_MoE/checkpoints/RUN_NAME")
tokenizer = get_tokenizer()
tokens = jnp.array([tokenizer.encode("A wise king")], dtype=jnp.int32)
logits = get_logits(model, tokens)
```

The loader checks the architecture against `Config()`, keeps the saved value
residual mode and disables router noise and auxiliary losses. The device count
may change if it divides the number of experts. Flash Attention checkpoints
use windowed XLA attention on CPU. `get_logits` returns raw scores for every
position and vocabulary entry, before softcapping or sampling. The GPT-2
tokenizer may download its encoding on first use.

### Evaluate a checkpoint

[eval.py](eval.py) scores the latest completed step on the FineWeb validation
shard. Replace `RUN_NAME` with the run directory printed during training.
Pass `--step` to select a specific retained step.

```bash
python eval.py \
    --checkpoint training_runs/Tiny_MoE/checkpoints/RUN_NAME \
    --num-batches 50 --batch-size 8 \
    --output validation.csv
```

Each run starts at token zero of `fineweb_val_000000.bin`. Use `--data-dir`
to change the default directory (`datasets/fineweb-edu/fineweb100B`) and
`--no-download` to require a local shard. Keep the global batch size and
batch count fixed when comparing steps. Scoring N targets requires N + 1
consecutive tokens across the entire evaluation. The evaluator rejects
requests that would wrap around the shard.

With the default context of 4,096 tokens, the command above scores 1,638,400
targets. The CSV records the restored step and validation settings. Its
`all` row reports mean cross-entropy in nats per token and perplexity
(`exp(mean cross-entropy)`). Scoring uses training's chunked, softcapped
vocabulary projection and excludes auxiliary losses.

The summary and per-layer rows include the
[routing diagnostics](#losses-and-routing-diagnostics) and `utilization_i`,
expert i's share of all accepted routes in that row. Choose a fresh output
path or omit `--output` for a timestamped CSV in the current directory.

### Generate text

Replace `RUN_NAME` with the run directory printed during training. This command
prints one sequence including the prompt. It stops at the GPT-2 end-of-text
token or after 128 new tokens, whichever comes first.

```bash
python generate.py \
    --checkpoint training_runs/Tiny_MoE/checkpoints/RUN_NAME \
    --prompt "A wise king" \
    --max-new-tokens 128 \
    --temperature 0.8 --top-k 50 --top-p 0.95 --seed 1337
```

Use `--step` to choose a retained step. Use `--temperature 0` for greedy
decoding. For sampling, top-k runs first and top-p uses the remaining
probability distribution. Use `--top-k 0` or `--top-p 1` to disable each
filter. Sampling excludes the 47 padded vocabulary entries.

In Python, reuse a model returned by `load_model` across prompts.

```python
from generate import generate_text

print(generate_text(model, "A wise king", max_new_tokens=64, temperature=0))
```

The prompt must be nonempty and fit within the model context together with
the requested new tokens. The decoder pads to this total length to reuse a
compiled forward pass. It projects only the current position to vocabulary
scores and recomputes hidden states each step. There is no KV cache yet.

### Learning Rate Schedule

The model uses an **inverse square root** learning rate schedule with linear warmup:
- Max LR: `8e-3`
- Warmup: 1% of total training steps
- Optimizer: AdamW (β₁=0.9, β₂=0.95)
- AdamW applies 0.1 weight decay to the token embedding and attention, router
  and expert kernels. It excludes all biases, including stacked expert biases,
  along with normalization scales and value residual coefficients.
- Gradient clipping: 1.0 (global norm)

### FineWeb-Edu training history

![Training curves for the earlier FineWeb-Edu run](tiny_moe_train_plot.png)

## License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please cite it as:

```bibtex
@software{tiny_moe2025,
  author = {Vikram Pawar},
  title = {Tiny MoE: A Minimal Mixture-of-Experts Language Model Implementation},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/novastar53/tiny_moe}
}
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

This implementation draws inspiration from and builds upon the work of several key projects:

- [Andrej Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT)
- [Keller Jordan's modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) - ReLU² activation, zero-init projections, QK RMSNorm
- [Huggingface SmolLM](https://huggingface.co/blogs/smollm)
- [Meta Mobile LLM](https://github.com/facebookresearch/mobile-llm)
- [Meta LLaMA](https://github.com/facebookresearch/llama)
- [Google DeepMind VMOE](https://github.com/google-deepmind/vmoe)

Additional acknowledgments:
- The JAX and Flax community for their excellent tools and support
- The authors of the original MoE papers that laid the groundwork for this field
