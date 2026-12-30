"""Generate text from a Tiny MoE training checkpoint."""

import argparse
import math
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tiktoken

from inference import get_logits, get_tokenizer, load_model
from tiny_moe import Tiny_MoE


def _validate_sampling(temp: float, top_k: int, top_p: float) -> None:
    if not math.isfinite(temp) or temp < 0:
        raise ValueError("Temperature must be finite and nonnegative")
    if top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("top_k must be nonnegative and top_p must be in (0, 1]")


def _validate_request(prompt: str, max_new_tokens: int, seed: int) -> None:
    if not prompt:
        raise ValueError("Prompt must be nonempty")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")


@partial(jax.jit, static_argnames=("temperature", "top_k", "top_p", "cap"))
def _sample_token(
    logits: jax.Array,
    key: jax.Array,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    cap: float,
) -> jax.Array:
    """Sample one token from unpadded vocabulary logits."""
    scores = logits.astype(jnp.float32)
    if cap > 0:
        scores = cap * jnp.tanh(scores / cap)
    if temperature == 0:
        return jnp.argmax(scores)

    scores = (scores - scores.max()) / temperature
    if top_k == 0 and top_p == 1:
        return jax.random.categorical(key, scores)

    k = min(top_k or scores.size, scores.size)
    scores, ids = jax.lax.top_k(scores, k)
    if top_p < 1:
        # Keep the token that first reaches the threshold.
        cumulative = jnp.cumsum(jax.nn.softmax(scores))
        before = jnp.concatenate([jnp.zeros_like(cumulative[:1]), cumulative[:-1]])
        scores = jnp.where(before < top_p, scores, -jnp.inf)
    return ids[jax.random.categorical(key, scores)]


def generate(
    model: Tiny_MoE,
    tokens: Sequence[int] | jax.Array,
    max_length: int,
    temp: float,
    key: jax.Array,
    *,
    top_k: int = 50,
    top_p: float = 0.95,
    tokenizer: tiktoken.Encoding | None = None,
) -> jax.Array:
    """Return one row of prompt and continuation IDs, excluding a sampled EOS.

    max_length includes the prompt. Use generate_text for a new-token budget.
    """
    prompt = np.asarray(tokens)
    if (
        prompt.ndim != 1
        or not prompt.size
        or not np.issubdtype(prompt.dtype, np.integer)
    ):
        raise ValueError("Expected a nonempty sequence of integer token IDs")
    if not prompt.size <= max_length <= model.config.block_size:
        raise ValueError(
            f"Requested length {max_length} must be between the prompt length "
            f"({prompt.size}) and context limit ({model.config.block_size})"
        )
    _validate_sampling(temp, top_k, top_p)

    if tokenizer is None:
        tokenizer = get_tokenizer()
    if tokenizer.n_vocab > model.config.vocab_size:
        raise ValueError("Tokenizer vocabulary exceeds the model vocabulary")
    if prompt.min() < 0 or prompt.max() >= tokenizer.n_vocab:
        raise ValueError("Prompt contains a token outside the tokenizer vocabulary")

    # Causal attention and token-ordered routing make right padding invisible.
    # Keep one shape for the whole request to avoid compiling per token.
    buffer = jnp.zeros((1, max_length), dtype=jnp.int32)
    buffer = buffer.at[0, : prompt.size].set(jnp.asarray(prompt, dtype=jnp.int32))
    length = prompt.size
    while length < max_length:
        logits = get_logits(model, buffer, position=length - 1)
        key, sample_key = jax.random.split(key)
        token = _sample_token(
            logits[0, : tokenizer.n_vocab],
            sample_key,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            cap=model.config.logit_softcap,
        )
        token_id = int(token)
        if token_id == tokenizer.eot_token:
            break
        buffer = buffer.at[0, length].set(token_id)
        length += 1
    return buffer[:, :length]


def generate_text(
    model: Tiny_MoE,
    prompt: str,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    seed: int = 1337,
) -> str:
    """Return the prompt followed by its decoded continuation."""
    _validate_request(prompt, max_new_tokens, seed)
    tokenizer = get_tokenizer()
    tokens = tokenizer.encode(prompt)
    output = generate(
        model,
        tokens,
        len(tokens) + max_new_tokens,
        temperature,
        jax.random.key(seed),
        top_k=top_k,
        top_p=top_p,
        tokenizer=tokenizer,
    )
    return tokenizer.decode(output[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Run checkpoint directory"
    )
    parser.add_argument(
        "--step", type=int, help="Retained step (default: latest complete)"
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--temperature", type=float, default=0.8, help="Use 0 for greedy decoding"
    )
    parser.add_argument("--top-k", type=int, default=50, help="Use 0 to disable top-k")
    parser.add_argument(
        "--top-p", type=float, default=0.95, help="Use 1 to disable nucleus sampling"
    )
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    try:
        # Reject invalid arguments before loading the production weights.
        _validate_request(args.prompt, args.max_new_tokens, args.seed)
        _validate_sampling(args.temperature, args.top_k, args.top_p)
        model = load_model(args.checkpoint, step=args.step)
        print(
            generate_text(
                model,
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                seed=args.seed,
            )
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
