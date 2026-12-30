import math
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec


def _default_attention() -> Literal["flash_attn_jax", "xla"]:
    return "flash_attn_jax" if jax.default_backend() == "gpu" else "xla"


@dataclass(eq=True, unsafe_hash=True)
class Config:
    """Production architecture shared by training, evaluation and generation."""

    # Runtime default only. Keep it out of checkpoint architecture metadata.
    default_remat_experts: ClassVar[bool] = True

    name: str = "Tiny_MoE"
    dtype: jnp.dtype = jnp.bfloat16
    vocab_size: int = 50304
    block_size: int = 4096
    n_layer: int = 30
    n_embed: int = 672
    n_glu_hidden: int = 2048
    n_head: int = 12
    n_kv_head: int = 4
    n_experts: int = 8
    init_stddev: float = 0.02
    expert_load_factor: float = 1.25
    aux_loss_coeff: float = 0.01  # Legacy alias for load_balance_loss_coeff
    moe_bias: bool = True
    mlp_bias: bool = False
    attention_bias: bool = False
    load_balance_loss_coeff: float = 1e-2
    z_loss_coeff: float = 5e-4
    expert_top_k: int = 2
    ln_epsilon: float = 1e-5
    rope_theta: float = 1e-4  # base frequency for rope
    expert_partition_spec: PartitionSpec = PartitionSpec(
        "devices",
    )
    sdpa_implementation: Literal["xla", "cudnn", "flash_attn_jax", "slow"] = field(
        default_factory=_default_attention
    )
    window_size: tuple[int, int] = (512, 0)  # Past and future radii, always causal
    value_residual_init: float = 0.5  # Initial lambda for value residual
    logit_softcap: float = (
        30.0  # Softcap for logits before cross entropy (0 to disable)
    )

    aux_loss_reduction: Literal["sum", "mean"] = "sum"
    value_residual_mode: Literal["additive", "interpolate", "none"] = "additive"

    def __post_init__(self):
        if self.aux_loss_reduction not in ("sum", "mean"):
            raise ValueError("Unknown auxiliary loss reduction")
        if self.value_residual_mode not in ("additive", "interpolate", "none"):
            raise ValueError("Unknown value residual mode")
        if not math.isfinite(self.value_residual_init):
            raise ValueError("Value residual initialization must be finite")
        if (
            self.value_residual_mode == "interpolate"
            and not 0 <= self.value_residual_init <= 1
        ):
            raise ValueError("Interpolation must start in [0, 1]")
        for weight in (
            self.load_balance_loss_coeff,
            self.aux_loss_coeff,
            self.z_loss_coeff,
        ):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(
                    "Auxiliary loss weights must be finite and nonnegative"
                )
        if self.aux_loss_coeff != 0.01:
            if self.load_balance_loss_coeff not in (0.01, self.aux_loss_coeff):
                raise ValueError("Conflicting load balance loss coefficients")
            self.load_balance_loss_coeff = self.aux_loss_coeff


@dataclass
class TrainerConfig:
    """Training schedule and optimizer settings for a global batch of mB sequences."""

    mB: int
    T: int
    num_tokens: int = 100_000_000_000
    num_tokens_per_batch: int = field(init=False)
    max_steps: int = field(init=False)
    max_lr: float = 8e-3
    min_lr: float = field(init=False)
    max_grad_norm: float = 1.0
    weight_decay: float = 0.1
    adam_b1: float = 0.9
    adam_b2: float = 0.95
    warmup_steps: int = field(init=False)
    print_interval: int = 100
    val: bool = True
    val_interval: int = 5000
    val_batches: int = 50
    checkpoint_interval: int = 10000

    def __post_init__(self):
        # Keep derived fields in the serialized trainer configuration for resume.
        self.num_tokens_per_batch = self.mB * self.T
        self.max_steps = self.num_tokens // self.num_tokens_per_batch
        self.warmup_steps = self.max_steps // 100
        self.min_lr = self.max_lr * 0.1

    def optimizer_options(self) -> dict[str, float]:
        return {
            "max_lr": self.max_lr,
            "warmup_steps": self.warmup_steps,
            "max_grad_norm": self.max_grad_norm,
            "adam_b1": self.adam_b1,
            "adam_b2": self.adam_b2,
            "weight_decay": self.weight_decay,
        }


# Each preset changes one setting from the default training recipe.
ABLATIONS = {
    "baseline": {},
    "no-balance": {"load_balance_loss_coeff": 0.0},
    "double-balance": {"load_balance_loss_coeff": 0.02},
    "no-z": {"z_loss_coeff": 0.0},
    "double-z": {"z_loss_coeff": 0.001},
    "mean-aux": {"aux_loss_reduction": "mean"},
    "no-value": {"value_residual_mode": "none"},
    "interpolate": {"value_residual_mode": "interpolate"},
}
