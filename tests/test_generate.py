import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from generate import _sample_token, generate, generate_text, main


class SamplingTests(unittest.TestCase):
    def test_top_k_and_nucleus_cutoffs(self):
        # Sorted probabilities are .5, .3, .2, corresponding to IDs 1, 2, 0.
        logits = jnp.log(jnp.array([0.2, 0.5, 0.3]))
        keys = jax.random.split(jax.random.key(0), 128)
        for k, p, expected in (
            (0, 0.7, {1, 2}),  # Keep the token that crosses the threshold.
            (2, 1.0, {1, 2}),
            (2, 0.6, {1}),  # Renormalize after top-k.
            (50, 1.0, {0, 1, 2}),
        ):
            with self.subTest(k=k, p=p):
                samples = jax.vmap(
                    lambda key: _sample_token(
                        logits, key, temperature=1.0, top_k=k, top_p=p, cap=0
                    )
                )(keys)
                self.assertEqual(set(samples.tolist()), expected)

    def test_unfiltered_sampling_uses_training_softcap_before_temperature(self):
        logits = jnp.array([0, 4, 100], dtype=jnp.bfloat16)
        keys = jax.random.split(jax.random.key(1), 32)
        samples = jax.vmap(
            lambda k: _sample_token(
                logits, k, temperature=0.75, top_k=0, top_p=1.0, cap=2.0
            )
        )(keys)
        reference = 2 * jnp.tanh(logits.astype(jnp.float32) / 2) / 0.75
        expected = jax.vmap(lambda k: jax.random.categorical(k, reference))(keys)
        np.testing.assert_array_equal(samples, expected)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            config=SimpleNamespace(block_size=16, vocab_size=6, logit_softcap=30.0)
        )
        self.tokenizer = SimpleNamespace(n_vocab=4, eot_token=3)
        self.enterContext(patch("generate.get_tokenizer", return_value=self.tokenizer))
        self.logits = self.enterContext(patch("generate.get_logits"))
        self.key = jax.random.key(13)

    def test_greedy_ignores_padding_and_stops_at_eos(self):
        self.logits.side_effect = [
            jnp.array([[0, 1, 3, 2, 100, 100]]),
            jnp.array([[0, 1, 2, 3, 100, 100]]),
        ]
        output = generate(self.model, [0, 1], 8, 0, self.key)
        np.testing.assert_array_equal(output, [[0, 1, 2]])
        self.assertEqual(self.logits.call_count, 2)
        first, second = self.logits.call_args_list
        self.assertEqual(first.kwargs["position"], 1)
        self.assertEqual(second.kwargs["position"], 2)
        self.assertEqual(first.args[1].shape, (1, 8))
        np.testing.assert_array_equal(second.args[1], [[0, 1, 2, 0, 0, 0, 0, 0]])

    def test_sampling_replays_with_a_fresh_key_per_token(self):
        self.logits.return_value = jnp.array([[0, 0, 0, -100, 100, 100]], dtype=float)
        expected = [1]
        key = self.key
        for _ in range(15):
            key, subkey = jax.random.split(key)
            expected.append(
                int(jax.random.categorical(subkey, jnp.array([0.0, 0.0, 0.0, -30.0])))
            )
        for _ in range(2):
            ids = generate(self.model, [1], 16, 1.0, self.key, top_k=0, top_p=1)
            np.testing.assert_array_equal(ids, [expected])

    def test_invalid_inputs_and_zero_budget(self):
        for prompt, length, temp, k, p in (
            ([], 4, 1, 0, 1),
            ([1], 17, 1, 0, 1),
            ([4], 3, 1, 0, 1),
            ([1], 3, -1, 0, 1),
            ([1], 3, float("nan"), 0, 1),
            ([1], 3, 1, -1, 1),
            ([1], 3, 1, 1, 0),
            ([1], 3, 1, 1, 1.1),
        ):
            with self.subTest(
                prompt=prompt, length=length, temp=temp, k=k, p=p
            ), self.assertRaises(ValueError):
                generate(self.model, prompt, length, temp, self.key, top_k=k, top_p=p)
        np.testing.assert_array_equal(generate(self.model, [1], 1, 0, self.key), [[1]])
        with self.assertRaises(ValueError):
            generate_text(self.model, "hello", max_new_tokens=-1)
        self.logits.assert_not_called()

    def test_cli_selects_checkpoint_and_decodes_one_sequence(self):
        self.tokenizer.encode = lambda text: [0, 1]
        self.tokenizer.decode = lambda ids: "".join("abc"[i] for i in ids)
        self.logits.return_value = jnp.array([[0, 0, 1, 0, 2, 2]], dtype=float)
        argv = [
            "generate.py",
            "--checkpoint",
            "run",
            "--step",
            "7",
            "--prompt",
            "ab",
            "--max-new-tokens",
            "2",
            "--temperature",
            "0",
        ]
        with patch("sys.argv", argv), patch(
            "sys.stdout", new_callable=io.StringIO
        ) as stdout, patch("generate.load_model", return_value=self.model) as load:
            main()
        load.assert_called_once_with(Path("run"), step=7)
        self.assertEqual(stdout.getvalue(), "abcc\n")

    def test_invalid_cli_arguments_fail_before_checkpoint_restore(self):
        argv = [
            "generate.py",
            "--checkpoint",
            "run",
            "--prompt",
            "test",
            "--top-p",
            "2",
        ]
        with patch("sys.argv", argv), patch(
            "sys.stderr", new_callable=io.StringIO
        ), patch("generate.load_model") as load, self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
        load.assert_not_called()
