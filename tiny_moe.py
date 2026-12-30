# ╔════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  File    : tiny_moe.py                                                                         ║
# ║  Author  : Vikram Pawar                                                                        ║
# ║  Email   : pvikram035@gmail.com                                                                ║
# ║  Desc    : Minimal Mixture of Experts (MoE) implementation in JAX and Flax NNX.                ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════╝

from typing import Optional

import jax
import jax.numpy as jnp
import flax.nnx as nnx
import orbax.checkpoint as ocp

from modules.attn import Attention
from modules.moe import MoE
from modules.rope import calc_rope_omega_llama

from config import Config


class Block(nnx.Module):
    def __init__(self, config: Config, layer_idx: int, rngs: nnx.Rngs):
        self.config = config
        self.layer_idx = layer_idx
        self.rms_n_1 = nnx.RMSNorm(
            config.n_embed,
            epsilon=config.ln_epsilon,
            scale_init=nnx.with_partitioning(nnx.initializers.ones, (None,)),
            dtype=config.dtype,
            rngs=rngs,
        )
        self.rms_n_2 = nnx.RMSNorm(
            config.n_embed,
            epsilon=config.ln_epsilon,
            scale_init=nnx.with_partitioning(nnx.initializers.ones, (None,)),
            dtype=config.dtype,
            rngs=rngs,
        )
        self.load_balance_loss = False
        self.z_loss = False
        self.attn = Attention(config, rngs)
        self.moe = MoE(config, rngs)

    def __call__(self, x, v1=None, value_lambda=None, *, return_routing=False):
        attn_out, v1 = self.attn(
            self.rms_n_1(x),
            v1=v1,
            value_lambda=value_lambda,
            layer_idx=self.layer_idx,
        )
        x = x + attn_out
        o = self.moe(self.rms_n_2(x), return_routing=return_routing)
        x = x + o["y"]
        o["y"] = x
        return o, v1


class Tiny_MoE(nnx.Module):
    def __init__(self, config: Config, rngs: nnx.Rngs):
        self.config = config
        self.load_balance_loss = False
        self.z_loss = False
        self.embedding = nnx.Embed(
            config.vocab_size,
            config.n_embed,
            embedding_init=nnx.with_partitioning(
                nnx.initializers.normal(stddev=0.02), (None,)
            ),
            dtype=config.dtype,
            rngs=rngs,
        )

        # Keep small optimizer updates in FP32. Attention casts to the value dtype.
        self.value_residual_lambdas = nnx.Param(
            jnp.full(config.n_layer, config.value_residual_init, dtype=jnp.float32)
        )

        self.h = [Block(config, layer_idx=i, rngs=rngs) for i in range(config.n_layer)]
        self.rms_n_f = nnx.RMSNorm(
            config.n_embed,
            dtype=config.dtype,
            scale_init=nnx.with_partitioning(nnx.initializers.ones, (None,)),
            rngs=rngs,
        )

    def __call__(self, x, *, return_routing=False):
        hidden, *aux = self.hidden_states(x, return_routing=return_routing)
        return self.embedding.attend(hidden), *aux

    def hidden_states(self, x, *, return_routing=False):
        """Return normalized features before the tied vocabulary projection."""
        routing = []
        x_embed = self.embedding(x)
        v1 = None  # Will be captured from first block

        total_load_balance_loss = 0
        total_z_loss = 0
        for i in range(self.config.n_layer):
            value_lambda = self.value_residual_lambdas[i]
            out, v1 = self.h[i](
                x_embed, v1=v1, value_lambda=value_lambda, return_routing=return_routing
            )
            if return_routing:
                routing.append(out["routing"])
            x_embed = out["y"]

            if self.load_balance_loss:
                total_load_balance_loss += out["load_balance_loss"]
            if self.z_loss:
                total_z_loss += out["z_loss"]

        if self.config.aux_loss_reduction == "mean":
            total_load_balance_loss /= self.config.n_layer
            total_z_loss /= self.config.n_layer

        x_embed = self.rms_n_f(x_embed)
        outputs = (x_embed, total_load_balance_loss, total_z_loss)
        if return_routing:
            return *outputs, jax.tree.map(lambda *xs: jnp.stack(xs), *routing)
        return outputs


if __name__ == "__main__":
    import os

    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

    config = Config(
        vocab_size=256,
        block_size=128,
        n_layer=2,
        n_embed=64,
        n_glu_hidden=128,
        n_head=4,
        n_kv_head=2,
        sdpa_implementation="xla",
    )
    mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
    sharding = jax.sharding.NamedSharding(mesh, config.expert_partition_spec)

    B = 16
    x = jax.random.randint(
        jax.random.key(0), (B, config.block_size), 0, config.vocab_size
    )
    rngs = nnx.Rngs(default=1)
    with mesh:
        m = Tiny_MoE(config, rngs)
        state = nnx.state(m)
        pspecs = nnx.get_partition_spec(state)
        sharded_state = nnx.with_sharding_constraint(state, pspecs)
        nnx.update(m, sharded_state)
        y = m(x)[0]
        assert y.shape == (B, config.block_size, config.vocab_size)
        assert 0 == jnp.count_nonzero(jnp.isnan(y))
        print("✓ Value residual implementation working!")
