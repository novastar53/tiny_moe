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

- [Attention](modules/attn.py) uses rotary position embeddings and normalizes
  queries and keys. RoPE angles are computed in FP32 so adjacent positions
  remain distinct in long sequences. Later layers can reuse first-layer values.
- [Routing](modules/moe.py) selects two of eight experts per token by default.
  Each sequence has its own capacity per expert. Processing tokens in sequence
  order prevents later tokens from taking slots away from earlier ones.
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

## Training

[train.py](train.py) configures 30 layers, width 672, 12 query heads, four
key/value heads and a context length of 4,096. It downloads missing GPT-2
tokenized shards from `kjj0/fineweb100B-gpt2` into
`datasets/fineweb-edu/fineweb100B`. For a short local run, use the
[byte-level pilot](#auxiliary-loss-and-value-residual-ablations).

```bash
python train.py
```

For standalone evaluation and text generation, see [eval.py](eval.py) and
[generate.py](generate.py). These scripts have their own checkpoint settings.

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

### Profiling expert memory and communication

Use `python train.py --remat-experts` to recompute expert MLP activations
during backpropagation. This option leaves routing and communication outside
the recomputed region. It is off by default.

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

After any checkpoint restore, the FineWeb loader reads or downloads one
training shard ahead on a background thread. This can use one additional
shard of host memory. Use `python train.py --no-prefetch` for synchronous reads.
The cursor advances only when training consumes a batch. A failed shard read
raises an exception when the batch needs it and restores the previous cursor.
Shutdown waits for an active read or download to finish.

### Checkpoints and recovery

Training saves a complete Orbax checkpoint every 10,000 steps, on completion,
and after a graceful Ctrl+C or SIGTERM. Allow the current step, any scheduled
validation, and the save to finish. Each run keeps its two newest checkpoints.
The log prints the checkpoint directory for that run.

To resume, pass the run's checkpoint directory, replacing RUN_NAME below
with the name from the log.

```bash
python train.py --resume training_runs/Tiny_MoE/checkpoints/RUN_NAME
```

The latest completed step restores model parameters, router RNG state,
AdamW state, and both dataset cursors. Use the same model and trainer
configuration, device count, and dataset shards. A resumed run gets a fresh
log and checkpoint directory. The source run stays intact. Older standalone
model or optimizer files do not contain enough state for this command.

### Learning Rate Schedule

The model uses an **inverse square root** learning rate schedule with linear warmup:
- Max LR: `8e-3`
- Warmup: 1% of total training steps
- Optimizer: AdamW (β₁=0.9, β₂=0.95)
- Weight decay: 0.1 (applied only to 2D+ weight matrices)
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
