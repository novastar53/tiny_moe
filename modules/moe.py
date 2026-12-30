from functools import partial

import jax
from flax.nnx.nn import dtypes
import jax.numpy as jnp
import flax.nnx as nnx


@partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _exchange(x, axis, spec):
    """Swap batch and expert partitions without widening BF16 collectives."""
    # XLA can promote floating-point all-to-all to FP32. Transport the exact bits.
    bits = jax.lax.bitcast_convert_type(x, jnp.uint16)
    bits = jax.lax.with_sharding_constraint(bits, spec)
    bits = jax.lax.with_sharding_constraint(bits.swapaxes(0, axis), spec)
    return jax.lax.bitcast_convert_type(bits, jnp.bfloat16)


def _exchange_fwd(x, axis, spec):
    return _exchange(x, axis, spec), ()


def _exchange_bwd(axis, spec, residual, dy):
    # The transpose of this permutation is the same swap in reverse.
    return (_exchange(dy, axis, spec),)


_exchange.defvjp(_exchange_fwd, _exchange_bwd)


def _expert_mlp(x, w_fc, w_gate, w_proj, b_fc, b_gate, b_proj):
    g = jnp.einsum("enc,ech->enh", x, w_gate)
    h = jnp.einsum("enc,ech->enh", x, w_fc)
    if b_gate is not None:
        g = g + b_gate
        h = h + b_fc
    h = jax.nn.relu(g) ** 2 * h
    o = jnp.einsum("enh,ehc->enc", h, w_proj)
    return o if b_proj is None else o + b_proj


_remat_expert_mlp = jax.checkpoint(_expert_mlp)


class MoE(nnx.Module):
    def __init__(self, config, rngs: nnx.Rngs):
        self.config = config
        self.add_noise = False
        self.remat_experts = config.default_remat_experts
        self.load_balance_loss = False
        self.z_loss = False
        self.gate_noise_rngstream = rngs.gate_noise

        self.router_gate = nnx.Linear(
            config.n_embed,
            config.n_experts,
            kernel_init=nnx.with_partitioning(
                nnx.initializers.normal(stddev=0.02), (None,)
            ),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros, sharding=(None,)),
            use_bias=True,  ## Always use bias for router gate
            dtype=jnp.float32,
            rngs=rngs,
        )

        w_fc_init = nnx.with_partitioning(
            nnx.initializers.normal(stddev=0.02),
            sharding=self.config.expert_partition_spec,
        )

        w_proj_init = nnx.with_partitioning(
            nnx.initializers.zeros,
            sharding=self.config.expert_partition_spec,
        )

        self.w_fc = nnx.Param(
            w_fc_init(
                rngs.default(),
                (config.n_experts, config.n_embed, config.n_glu_hidden),
            )
        )
        self.w_gate = nnx.Param(
            w_fc_init(
                rngs.default(), (config.n_experts, config.n_embed, config.n_glu_hidden)
            )
        )
        self.w_proj = nnx.Param(
            w_proj_init(
                rngs.default(), (config.n_experts, config.n_glu_hidden, config.n_embed)
            )
        )

        if config.moe_bias:
            b_init = nnx.with_partitioning(
                nnx.initializers.zeros, sharding=self.config.expert_partition_spec
            )

            self.b_proj = nnx.Param(
                b_init(
                    rngs.default(),
                    (config.n_experts, 1, config.n_embed),
                )
            )

            self.b_gate = nnx.Param(
                b_init(
                    rngs.default(),
                    (config.n_experts, 1, config.n_glu_hidden),
                )
            )

            self.b_fc = nnx.Param(
                b_init(
                    rngs.default(),
                    (config.n_experts, 1, config.n_glu_hidden),
                )
            )

    def _apply_experts(self, x):
        weights = (self.w_fc.value, self.w_gate.value, self.w_proj.value)
        biases = (None, None, None)
        if self.config.moe_bias:
            biases = (self.b_fc.value, self.b_gate.value, self.b_proj.value)
        args = dtypes.promote_dtype((x, *weights, *biases), dtype=self.config.dtype)
        mlp = _remat_expert_mlp if self.remat_experts else _expert_mlp
        return jax.lax.with_sharding_constraint(
            mlp(*args), self.config.expert_partition_spec
        )

    def _swap_partitions(self, x, axis):
        spec = self.config.expert_partition_spec
        # CPU XLA widens these exchanges. Leave native GPU BF16 lowering intact.
        if (
            x.dtype == jnp.bfloat16
            and jax.default_backend() == "cpu"
            and jax.device_count() > 1
        ):
            return _exchange(x, axis, spec)
        x = jax.lax.with_sharding_constraint(x, spec)
        return jax.lax.with_sharding_constraint(x.swapaxes(0, axis), spec)

    def expert_capacity(self, length: int) -> int:
        """Size the dispatch buffer without changing routing as a prefix grows."""
        # Growing the prefix must never revive previously dropped routes.
        capacity = int(
            self.config.expert_load_factor
            * self.config.expert_top_k
            * max(1, self.config.block_size / self.config.n_experts)
        )
        if capacity < 1:
            raise ValueError("Expert capacity must be at least one")
        # Top-k selects each expert at most once per token.
        return min(length, capacity)

    def route(self, gate_probs):
        top_k_probs, expert_indices = jax.lax.top_k(
            gate_probs, self.config.expert_top_k
        )  # T, K
        # Process all choices for each token before moving to the next token.
        # Ranking all first choices first would let future tokens consume capacity.
        flat_indices = expert_indices.ravel()
        one_hot = jax.nn.one_hot(flat_indices, self.config.n_experts, dtype=jnp.int32)
        counts = jnp.cumsum(one_hot, axis=0)
        positions = jnp.sum(counts * one_hot, axis=-1) - 1
        expert_positions = positions.reshape(expert_indices.shape)

        return top_k_probs, expert_positions, expert_indices

    def assign_per_batch_experts(self, x, gate_probs, expert_cap):
        top_k_probs, expert_positions, expert_indices = self.route(gate_probs)
        slots = jnp.zeros(
            (self.config.n_experts, expert_cap, x.shape[-1]), dtype=x.dtype
        )
        expert_inputs = slots.at[expert_indices.ravel(), expert_positions.ravel()].set(
            jnp.repeat(x, self.config.expert_top_k, axis=0), mode="drop"
        )

        return top_k_probs, expert_positions, expert_indices, expert_inputs

    def _collect_outputs(
        self, expert_outputs, expert_indices, expert_positions, top_k_probs
    ):
        # Match dropped writes with zero reads, including in the backward pass.
        selected = expert_outputs.at[expert_indices, expert_positions].get(
            mode="fill", fill_value=0
        )
        return jnp.sum(top_k_probs[..., None] * selected, axis=1).astype(selected.dtype)

    def __call__(self, x, *, return_routing=False):
        B, T, C = x.shape
        output = {}
        g = self.router_gate(x)
        if self.z_loss:
            output["z_loss"] = jnp.mean(jax.nn.logsumexp(g, axis=-1) ** 2)
        if self.add_noise:
            noise = jax.random.uniform(
                self.gate_noise_rngstream(),
                g.shape,
                g.dtype,
                1 - 1e-2,
                1 + 1e-2,
            )
            g *= noise
        gate_probs = jax.nn.softmax(g)
        expert_cap_per_batch = self.expert_capacity(T)
        (top_k_probs, expert_positions, expert_indices, expert_inputs) = jax.vmap(
            lambda x, p: self.assign_per_batch_experts(x, p, expert_cap_per_batch)
        )(x, gate_probs)  # B, n_experts, expert_cap, C

        top_k_probs = jax.lax.with_sharding_constraint(
            top_k_probs, self.config.expert_partition_spec
        )
        expert_positions = jax.lax.with_sharding_constraint(
            expert_positions, self.config.expert_partition_spec
        )
        expert_indices = jax.lax.with_sharding_constraint(
            expert_indices, self.config.expert_partition_spec
        )
        expert_inputs = jax.lax.with_sharding_constraint(
            expert_inputs, self.config.expert_partition_spec
        )  # B, n_experts, expert_cap, C

        # For divisible batches the two swaps use equal-sized outer axes.
        E = self.config.n_experts
        shape = expert_inputs.shape
        if B % E == 0:
            layout = (E, B // E, E, expert_cap_per_batch, C)
            axis = 2
        else:
            layout = shape
            axis = 1
        dispatched = self._swap_partitions(expert_inputs.reshape(layout), axis)
        results = self._apply_experts(
            dispatched.reshape(E, B * expert_cap_per_batch, C)
        )
        expert_outputs = self._swap_partitions(results.reshape(dispatched.shape), axis)
        expert_outputs = expert_outputs.reshape(shape)

        y = jax.vmap(lambda eo, ei, ep, topk: self._collect_outputs(eo, ei, ep, topk))(
            expert_outputs, expert_indices, expert_positions, top_k_probs
        )

        y = jax.lax.with_sharding_constraint(y, self.config.expert_partition_spec)
        output["y"] = y

        if self.load_balance_loss or return_routing:
            requested = jnp.bincount(expert_indices.ravel(), length=E)
        if self.load_balance_loss:
            fraction = requested / expert_indices.size
            output["load_balance_loss"] = E * jnp.sum(
                fraction * gate_probs.mean(axis=(0, 1))
            )
        if return_routing:
            valid = expert_positions < expert_cap_per_batch
            accepted = jnp.bincount(
                expert_indices.ravel(),
                weights=valid.ravel().astype(jnp.int32),
                length=E,
            )
            output["routing"] = {
                "requested": requested,
                "accepted": accepted,
                "overflow": 1.0 - valid.mean(),
                "unrouted": (~valid.any(axis=-1)).mean(),
                "entropy": jax.scipy.special.entr(gate_probs).sum(axis=-1).mean(),
                "top_k_mass": top_k_probs.sum(axis=-1).mean(),
            }

        return output


if __name__ == "__main__":
    import os

    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import sys

    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from config import Config

    config = Config(block_size=128, n_embed=64, n_glu_hidden=128)
    B, T = 16, config.block_size
    rngs = nnx.Rngs(default=0, gate_noise=1)

    x = jax.random.normal(jax.random.key(1), (B, T, config.n_embed))
    mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
    sharding = jax.sharding.NamedSharding(mesh, config.expert_partition_spec)
    with mesh:
        x = nnx.with_sharding_constraint(x, sharding)
        moe = MoE(config, rngs)
        moe.add_noise = True
        state = nnx.state(moe)
        pspecs = nnx.get_partition_spec(state)
        sharded_state = nnx.with_sharding_constraint(state, pspecs)
        nnx.update(moe, sharded_state)
        x = moe(x)
