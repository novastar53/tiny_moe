import math
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
from jax.sharding import PartitionSpec


@dataclass(eq=True, unsafe_hash=True)
class Config:
    name: str = "Tiny_MoE"
    dtype: jnp.dtype = jnp.bfloat16
    vocab_size: int = 50304
    block_size: int = 128
    n_layer: int = 4
    n_embed: int = 576
    n_glu_hidden: int = 1536
    n_head: int = 9
    n_kv_head: int = 3
    n_experts: int = 8
    init_stddev: float = 0.02
    expert_load_factor: float = 2.5
    aux_loss_coeff: float = 0.01  # Legacy alias for load_balance_loss_coeff
    moe_bias: bool = False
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
    sdpa_implementation: Literal["xla", "cudnn", "flash_attn_jax", "slow"] = (
        "xla"  # self-attention kernel implementation
    )
    window_size: tuple[int, int] = (
        -1,
        -1,
    )  # sliding window attention (-1, -1) = full attention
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
