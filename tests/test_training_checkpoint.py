import tempfile
import unittest
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from threading import Event, get_ident
from typing import NamedTuple
from unittest.mock import Mock, call, patch

import flax.nnx as nnx
import jax
import numpy as np
import optax

import training_checkpoint
from checkpoint_download import remote_checkpoint
from checkpoint_files import checkpoint_files
from config import Config
from dataloader import BaseDataLoader, HuggingfaceDataLoader, create_training_loaders
from tests.fixtures import Tokens, checkpoint_hub, download_shard
from tiny_moe import Tiny_MoE
from training_checkpoint import (
    new_checkpoints,
    restore_training,
    save_training,
    training_checkpoints,
)
from utils import (
    compute_val_loss,
    create_sharded_model,
    create_training_state,
    run_validation,
    step_fn,
)


@dataclass
class Training:
    max_lr: float = 0.003


class Run(NamedTuple):
    model: Tiny_MoE
    optimizer: nnx.Optimizer
    trainer: Training
    train: BaseDataLoader
    val: BaseDataLoader


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.root = (
            Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "run"
        )
        self.mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
        self.enterContext(self.mesh)
        self.config = Config(
            n_embed=16,
            n_glu_hidden=16,
            n_layer=2,
            n_head=2,
            n_kv_head=1,
            vocab_size=32,
            block_size=8,
            moe_bias=True,
            expert_load_factor=1.25,
        )
        self.trainer = Training()
        self.sharding = jax.sharding.NamedSharding(
            self.mesh, self.config.expert_partition_spec
        )
        self.tx = optax.adamw(optax.linear_schedule(self.trainer.max_lr, 0, 10))

    def make_run(self, seed: int) -> Run:
        rngs = nnx.Rngs(default=seed, gate_noise=seed + 1)
        model = create_sharded_model(self.config, self.mesh, rngs)
        model.train(add_noise=True, load_balance_loss=True, z_loss=True)
        optimizer = nnx.Optimizer(model, self.tx, wrt=nnx.Param)
        return Run(model, optimizer, self.trainer, Tokens("train"), Tokens("val"))

    def update(self, run: Run, *, return_routing: bool = False):
        x, y = run.train()
        return step_fn(
            run.model,
            run.optimizer,
            jax.device_put(x[0], self.sharding),
            jax.device_put(y[0], self.sharding),
            return_routing=return_routing,
        )

    def assert_same_state(self, original, restored):
        def arrays(run):
            return jax.tree.leaves(nnx.state((run.model, run.optimizer)))

        for a, b in zip(arrays(original), arrays(restored), strict=True):
            self.assertEqual(a.dtype, b.dtype)
            if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
                a, b = jax.random.key_data(a), jax.random.key_data(b)
            np.testing.assert_array_equal(a, b)
        self.assertEqual(original.train.cursor(), restored.train.cursor())
        self.assertEqual(original.val.cursor(), restored.val.cursor())

    def test_routing_diagnostics_preserve_losses_and_updates(self):
        regular = self.make_run(11)
        logged = self.make_run(11)
        for _ in range(3):
            losses = self.update(regular)
            *logged_losses, routing = self.update(logged, return_routing=True)
            self.assertEqual(len(losses), 4)
            self.assertIn("overflow", routing)
            np.testing.assert_array_equal(losses, logged_losses)
            self.assert_same_state(regular, logged)

    def test_consecutive_donated_steps_match_undonated_steps(self):
        reference_step = nnx.jit(
            step_fn.__wrapped__, static_argnames=("return_routing",)
        )
        reference = self.make_run(11)
        run = self.make_run(11)
        tokens, targets = Tokens("train")()
        x = jax.device_put(tokens[0], self.sharding)
        y = jax.device_put(targets[0], self.sharding)

        for step in range(1, 4):
            expected = reference_step(
                reference.model, reference.optimizer, x, y, return_routing=True
            )
            params = jax.tree.leaves(nnx.state(run.model, nnx.Param))
            opt_state = jax.tree.leaves(nnx.state(run.optimizer))
            actual = step_fn(run.model, run.optimizer, x, y, return_routing=True)
            for a, b in zip(
                jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
            ):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(int(run.optimizer.step.value), step)
            self.assert_same_state(reference, run)
            # Which individual buffers XLA reuses is backend-dependent.
            if jax.default_backend() == "cpu" and not jax.config.jax_disable_jit:
                self.assertTrue(any(a.is_deleted() for a in params))
                self.assertTrue(any(a.is_deleted() for a in opt_state))
        np.testing.assert_array_equal(x, tokens[0])
        np.testing.assert_array_equal(y, targets[0])

    def test_abstract_restore_matches_uninterrupted_training(self):
        def make_run(*, abstract: bool) -> tuple[Run, int]:
            model, optimizer, decay_count = create_training_state(
                self.config,
                self.mesh,
                seed=11,
                abstract=abstract,
                max_lr=self.trainer.max_lr,
                warmup_steps=2,
            )
            run = Run(model, optimizer, self.trainer, Tokens("train"), Tokens("val"))
            return run, decay_count

        original, decay_count = make_run(abstract=False)
        original.model.train(add_noise=True, load_balance_loss=True, z_loss=True)
        self.update(original)
        self.update(original)
        original.val()
        with new_checkpoints(self.root) as manager:
            save_training(manager, *original)

        with patch("utils.create_sharded_model") as initialize:
            resumed, restored_count = make_run(abstract=True)
            initialize.assert_not_called()
        self.assertEqual(restored_count, decay_count)
        for obj in (resumed.model, resumed.optimizer):
            leaves = jax.tree.leaves(nnx.state(obj))
            self.assertTrue(leaves)
            for leaf in leaves:
                self.assertIsInstance(leaf, jax.ShapeDtypeStruct)

        self.assertEqual(restore_training(self.root, *resumed, self.mesh), 2)
        resumed.model.train(add_noise=True, load_balance_loss=True, z_loss=True)
        self.assert_same_state(original, resumed)
        for before, after in zip(original[:2], resumed[:2], strict=True):
            for expected, actual in zip(
                jax.tree.leaves(nnx.state(before)),
                jax.tree.leaves(nnx.state(after)),
                strict=True,
            ):
                self.assertIsInstance(actual, jax.Array)
                self.assertTrue(
                    actual.sharding.is_equivalent_to(expected.sharding, actual.ndim)
                )

        # The next batch crosses a shard boundary. Gate noise consumes restored RNGs.
        np.testing.assert_array_equal(original.val(), resumed.val())
        for step in range(3, 6):
            expected = self.update(original, return_routing=True)
            actual = self.update(resumed, return_routing=True)
            for a, b in zip(
                jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
            ):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(int(resumed.optimizer.step.value), step)
            self.assert_same_state(original, resumed)

    def test_resume_reads_only_saved_shards_and_replays_both_streams(self):
        make_loaders = partial(
            create_training_loaders,
            dirpath=str(self.root.parent),
            batch_size=8,
            block_size=8,
            download=False,
        )

        def tokens(name: str) -> np.ndarray:
            number = int(Path(name).stem.rsplit("_", 1)[1])
            return (np.arange(91, dtype=np.uint16) + number) % self.config.vocab_size

        with patch.object(
            HuggingfaceDataLoader, "_read_shard", side_effect=tokens
        ) as read:
            original = self.make_run(11)
            train, val = make_loaders()
            original = original._replace(train=train, val=val)
            self.update(original)
            self.update(original)
            val()
            with new_checkpoints(self.root) as manager:
                save_training(manager, *original)

            resumed = self.make_run(23)
            read.reset_mock()
            step, train_dl, val_dl = training_checkpoint.restore_training_with_loaders(
                self.root,
                resumed.model,
                resumed.optimizer,
                self.trainer,
                self.mesh,
                make_loaders,
            )
            self.assertEqual(step, 2)
            self.assertEqual(
                read.call_args_list,
                [call("fineweb_train_000002.bin"), call("fineweb_val_000000.bin")],
            )
            self.assertEqual(train.cursor(), train_dl.cursor())
            self.assertEqual(val.cursor(), val_dl.cursor())
            for _ in range(4):
                np.testing.assert_array_equal(train(), train_dl())
                np.testing.assert_array_equal(val(), val_dl())
                self.assertEqual(train.cursor(), train_dl.cursor())
                self.assertEqual(val.cursor(), val_dl.cursor())

    def test_remote_resume_matches_uninterrupted_training(self):
        original = self.make_run(11)
        contents = {}
        with new_checkpoints(self.root) as manager:
            for step in (1, 2):
                self.update(original)
                original.val()
                save_training(manager, *original)
                folder = self.root / str(step)
                for name in checkpoint_files(folder):
                    contents[f"checkpoints/run/{step}/{name}"] = (
                        folder / name
                    ).read_bytes()

        def loaders(train_cursor, val_cursor):
            train, val = Tokens("train"), Tokens("val")
            train.restore_cursor(train_cursor)
            val.restore_cursor(val_cursor)
            return train, val

        for requested, expected in ((1, 1), (None, 2)):
            with self.subTest(step=requested), checkpoint_hub(Mock(), contents):
                resumed = self.make_run(23)
                with remote_checkpoint(
                    "owner/model", "run", requested, staging_dir=self.root.parent
                ) as (directory, selected):
                    self.assertEqual(selected, expected)
                    step, train, val = (
                        training_checkpoint.restore_training_with_loaders(
                            directory,
                            resumed.model,
                            resumed.optimizer,
                            self.trainer,
                            self.mesh,
                            loaders,
                            step=selected,
                        )
                    )
                self.assertFalse(directory.exists())
                resumed = resumed._replace(train=train, val=val)
                self.assertEqual(step, expected)
                if step == 1:
                    self.update(resumed)
                    resumed.val()
                self.assert_same_state(original, resumed)
                if requested is None:
                    np.testing.assert_array_equal(original.val(), resumed.val())
                    np.testing.assert_array_equal(
                        self.update(original), self.update(resumed)
                    )
                    self.assert_same_state(original, resumed)

    def test_checkpoint_replays_targets_at_both_ends_of_a_shard(self):
        make_loaders = partial(
            create_training_loaders,
            dirpath=str(self.root.parent),
            batch_size=8,
            block_size=8,
            download=False,
        )

        def tokens(name):
            if "val" in name:
                return np.arange(65, dtype=np.uint16) % 32
            number = int(Path(name).stem.rsplit("_", 1)[1])
            return (np.arange(64, dtype=np.uint16) + number) % 32

        with patch.object(HuggingfaceDataLoader, "_read_shard", side_effect=tokens):
            train, val = make_loaders()
            run = self.make_run(11)._replace(train=train, val=val)
            self.update(run)
            _, val_targets = val()
            # The 65th token starts train shard 2 and ends the validation shard.
            self.assertEqual((train.cur_shard, train.shard_pos), (1, 0))
            self.assertEqual((val.cur_shard, val.shard_pos), (0, 64))
            with new_checkpoints(self.root) as manager:
                save_training(manager, *run)

            resumed = self.make_run(23)
            step, train_dl, val_dl = training_checkpoint.restore_training_with_loaders(
                self.root,
                resumed.model,
                resumed.optimizer,
                self.trainer,
                self.mesh,
                make_loaders,
            )
            self.assertEqual(step, 1)
            self.assertEqual(train_dl.cursor(), train.cursor())
            self.assertEqual(val_dl.cursor(), val.cursor())
            with train_dl.prefetch():
                x, y = train_dl()
                np.testing.assert_array_equal(x.ravel(), (np.arange(64) + 2) % 32)
                self.assertEqual(y.flat[-1], 3)
            x, y = val_dl()
            self.assertEqual(x.flat[0], val_targets.flat[-1])
            np.testing.assert_array_equal(y.ravel(), np.arange(64) % 32)

    def test_resume_redownloads_evicted_shard_at_saved_offset(self):
        make_loaders = partial(
            create_training_loaders,
            dirpath=str(self.root.parent),
            batch_size=8,
            block_size=8,
            max_cached_shards=2,
        )
        download = Mock(side_effect=download_shard)
        with patch.dict("sys.modules", huggingface_hub=Mock(hf_hub_download=download)):
            train, val = make_loaders()
            original = self.make_run(11)._replace(train=train, val=val)
            self.update(original)
            self.update(original)
            _, val_targets = val()
            saved = train.cursor()
            # Two updates consume 128 inputs across 91-token shards.
            self.assertEqual((saved["shard"], saved["position"]), (1, 37))
            self.assertEqual(val.cursor()["position"], 64)
            with new_checkpoints(self.root) as manager:
                save_training(manager, *original)

            expected = [(train(), val()) for _ in range(5)]
            self.assertFalse((train._cache.directory / saved["filename"]).exists())
            download.reset_mock()
            resumed = self.make_run(23)
            step, train, val = training_checkpoint.restore_training_with_loaders(
                self.root,
                resumed.model,
                resumed.optimizer,
                self.trainer,
                self.mesh,
                make_loaders,
            )
            self.assertEqual(step, 2)
            self.assertEqual(train.cursor(), saved)
            download.assert_called_once()
            self.assertEqual(download.call_args.kwargs["filename"], saved["filename"])
            with train.prefetch():
                # The last training target was token 37 of shard number 2.
                train_tail = (37 + 2) % self.config.vocab_size
                val_tail = val_targets.flat[-1]
                for expected_train, expected_val in expected:
                    x, y = train()
                    vx, vy = val()
                    self.assertEqual(x.flat[0], train_tail)
                    self.assertEqual(vx.flat[0], val_tail)
                    np.testing.assert_array_equal((x, y), expected_train)
                    np.testing.assert_array_equal((vx, vy), expected_val)
                    train_tail, val_tail = y.flat[-1], vy.flat[-1]
            self.assertEqual(train.cursor(), original.train.cursor())
            self.assertEqual(val.cursor(), original.val.cursor())

    def test_resume_requires_both_checkpoint_cursors(self):
        run = self.make_run(11)
        config = training_checkpoint._config(run.model, run.trainer)
        for key in ("train", "val"):
            metadata = {
                "config": config,
                "train": run.train.cursor(),
                "val": run.val.cursor(),
            }
            del metadata[key]
            with self.subTest(missing=key), patch.object(
                training_checkpoint, "open_checkpoint"
            ) as opened:
                manager = opened.return_value
                manager.__enter__.return_value = (manager, 1, metadata)
                with self.assertRaisesRegex(ValueError, "dataset cursors"):
                    restore_training(self.root, *run, self.mesh)
                manager.restore.assert_not_called()

    def test_resume(self):
        original = self.make_run(11)
        writer = self.make_run(11)
        for run in (original, writer):
            self.update(run)
            # Distinct train/validation offsets catch swapped or duplicated cursors.
            run.val()
            run.val()
        with new_checkpoints(self.root) as manager:
            save_training(manager, *writer)
            # Donate the saved buffers again before reading the checkpoint.
            self.update(writer)
        (self.root / "2.orbax-checkpoint-tmp").mkdir()
        resumed = self.make_run(23)
        step = restore_training(self.root, *resumed, self.mesh)
        self.assertEqual(step, 1)
        self.assert_same_state(original, resumed)
        np.testing.assert_array_equal(original.val(), resumed.val())
        for _ in range(3):
            expected = self.update(original)
            actual = self.update(resumed)
            self.assertTrue(np.isfinite(actual).all())
            np.testing.assert_array_equal(expected, actual)
            self.assert_same_state(original, resumed)

    def mock_hub(self):
        api = Mock()
        hub = Mock()
        hub.HfApi.return_value = api
        self.enterContext(patch.dict("sys.modules", huggingface_hub=hub))
        self.sleep = self.enterContext(patch("checkpoint_upload.sleep"))
        return api.upload_folder

    def test_upload_retries_and_publishes_only_the_completed_step(self):
        upload = self.mock_hub()
        run = self.make_run(11)
        self.update(run)
        upload.side_effect = [TimeoutError(), ConnectionError(), "commit"]
        with training_checkpoints(self.root, "owner/model") as (manager, uploads):
            (self.root / "other.log").write_text("local only")
            save_training(manager, *run, uploads=uploads)

        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])
        self.assertEqual(upload.call_args_list, [upload.call_args] * 3)
        args = upload.call_args.kwargs
        self.assertEqual(args["repo_id"], "owner/model")
        self.assertEqual(args["repo_type"], "model")
        self.assertEqual(args["path_in_repo"], "checkpoints/run/1")
        folder = self.root / "1"
        self.assertEqual(args["folder_path"], folder)
        files = {
            p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()
        }
        self.assertEqual(set(args["allow_patterns"]), files)
        self.assertIn("_CHECKPOINT_METADATA", files)
        self.assertIn("default/manifest.ocdbt", files)
        self.assertEqual(restore_training(self.root, *self.make_run(23), self.mesh), 1)

    def test_interrupted_validation_checkpoint_resumes_at_original_cursor(self):
        upload = self.mock_hub()
        run = self.make_run(11)
        self.update(run)
        run.val()
        start = run.val.cursor()
        stop = Event()

        def preempt(*args):
            losses = compute_val_loss(*args)
            stop.set()
            return losses

        with patch("utils.compute_val_loss", side_effect=preempt) as compute:
            metrics = run_validation(
                run.model,
                run.val,
                self.sharding,
                num_batches=50,
                should_stop=stop.is_set,
            )
        self.assertIsNone(metrics)
        compute.assert_called_once()
        self.assertEqual(run.val.cursor(), start)
        with training_checkpoints(
            self.root, "owner/model", should_stop=stop.is_set
        ) as (manager, uploads):
            save_training(manager, *run, uploads=uploads)
        upload.assert_called_once()
        self.assertEqual(upload.call_args.kwargs["path_in_repo"], "checkpoints/run/1")
        resumed = self.make_run(23)
        self.assertEqual(restore_training(self.root, *resumed, self.mesh), 1)
        self.assertEqual(resumed.val.cursor(), start)
        self.assert_same_state(run, resumed)
        np.testing.assert_array_equal(run.val(), resumed.val())
        np.testing.assert_array_equal(self.update(run), self.update(resumed))
        self.assert_same_state(run, resumed)

    def test_slow_upload_protects_oldest_until_eviction(self):
        self.assert_upload_order(preempt=False, expected=["1", "2", "3"])

    def test_preemption_promotes_latest_queued_upload_without_early_eviction(self):
        self.assert_upload_order(preempt=True, expected=["1", "3", "2"])

    def assert_upload_order(self, *, preempt, expected):
        upload = self.mock_hub()
        started, release = Event(), Event()
        main = get_ident()

        def publish(**kwargs):
            self.assertNotEqual(get_ident(), main)
            if kwargs["folder_path"].name == "1":
                started.set()
                self.assertTrue(release.wait(timeout=15))
                self.assertTrue((self.root / "1" / "_CHECKPOINT_METADATA").is_file())

        upload.side_effect = publish
        run = self.make_run(11)
        stop = Event()
        with training_checkpoints(
            self.root, "owner/model", should_stop=stop.is_set
        ) as (manager, uploads):
            try:
                self.update(run)
                save_training(manager, *run, uploads=uploads)
                self.assertTrue(started.wait(timeout=5))
                self.update(run)
                save_training(manager, *run, uploads=uploads)
                self.assertEqual(sorted(manager.all_steps()), [1, 2])
                # Observe the exact eviction barrier while step 1 is still in flight.
                first = uploads.pending[0][1]
                result = first.result

                def finish_upload():
                    self.assertEqual(sorted(manager.all_steps()), [1, 2, 3])
                    self.assertFalse(first.done())
                    if preempt:
                        stop.set()
                    release.set()
                    return result(timeout=10)

                self.update(run)
                with patch.object(first, "result", side_effect=finish_upload) as wait:
                    save_training(manager, *run, uploads=uploads)
                    wait.assert_called_once()
                self.assertFalse((self.root / "1").exists())
                self.assertEqual(sorted(manager.all_steps()), [2, 3])
            finally:
                release.set()
        self.assertEqual(
            [c.kwargs["folder_path"].name for c in upload.call_args_list],
            expected,
        )

    def test_failed_upload_blocks_eviction_and_preserves_latest_save(self):
        upload = self.mock_hub()
        upload.side_effect = [TimeoutError()] * 3 + ["second", "third"]
        run = self.make_run(11)
        with self.assertRaisesRegex(RuntimeError, "Upload failed.*run/1"):
            with training_checkpoints(self.root, "owner/model") as (manager, uploads):
                for _ in range(3):
                    self.update(run)
                    save_training(manager, *run, uploads=uploads)
        self.assertEqual(upload.call_count, 5)
        self.assertEqual(self.sleep.call_count, 2)
        for step in ("1", "2", "3"):
            self.assertTrue((self.root / step / "_CHECKPOINT_METADATA").is_file())
        resumed = self.make_run(23)
        self.assertEqual(restore_training(self.root, *resumed, self.mesh), 3)
        self.assert_same_state(run, resumed)

    def test_final_upload_failure_surfaces_on_shutdown_without_auth_retries(self):
        upload = self.mock_hub()
        error = PermissionError()
        error.response = Mock(status_code=403)
        upload.side_effect = error
        run = self.make_run(11)
        with self.assertRaisesRegex(RuntimeError, "Upload failed.*run/0"):
            with training_checkpoints(self.root, "owner/model") as (manager, uploads):
                save_training(manager, *run, uploads=uploads)
        upload.assert_called_once()
        self.sleep.assert_not_called()
        self.assertTrue((self.root / "0").is_dir())

    def test_retry_refuses_a_replaced_checkpoint_file(self):
        upload = self.mock_hub()
        upload.side_effect = TimeoutError()
        marker = self.root / "0" / "_CHECKPOINT_METADATA"
        external = self.root.parent / "private"
        external.write_text("private")

        def replace_file(delay):
            marker.unlink()
            marker.symlink_to(external)

        self.sleep.side_effect = replace_file
        run = self.make_run(11)
        with self.assertRaisesRegex(ValueError, "Unexpected checkpoint entry"):
            with training_checkpoints(self.root, "owner/model") as (manager, uploads):
                save_training(manager, *run, uploads=uploads)
        upload.assert_called_once()
        self.assertEqual(external.read_text(), "private")

    def test_rejected_local_save_never_uploads(self):
        upload = self.mock_hub()
        run = self.make_run(11)
        with training_checkpoints(self.root, "owner/model") as (manager, uploads):
            with patch.object(manager, "save", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "was not saved"):
                    save_training(manager, *run, uploads=uploads)
        upload.assert_not_called()

    def test_changed_checkpoint_is_never_evicted(self):
        upload = self.mock_hub()
        run = self.make_run(11)
        with self.assertRaisesRegex(RuntimeError, "Refusing to evict"):
            with training_checkpoints(self.root, "owner/model") as (manager, uploads):
                self.update(run)
                save_training(manager, *run, uploads=uploads)
                uploads.pending[0][1].result(timeout=10)
                marker = self.root / "1" / "_CHECKPOINT_METADATA"
                marker.write_text("externally replaced")
                for _ in range(2):
                    self.update(run)
                    save_training(manager, *run, uploads=uploads)
        self.assertEqual(marker.read_text(), "externally replaced")
        self.assertEqual(upload.call_count, 3)

    def test_retention_and_latest_complete_step(self):
        run = self.make_run(11)
        with training_checkpoints(self.root, None) as (manager, uploads):
            self.assertIsNone(uploads)
            for _ in range(3):
                self.update(run)
                save_training(manager, *run)
            self.assertEqual(sorted(manager.all_steps()), [2, 3])
        self.assertFalse((self.root / "1").exists())
        self.assertTrue((self.root / "2").is_dir())
        earlier = self.make_run(23)
        self.assertEqual(restore_training(self.root, *earlier, self.mesh, step=2), 2)
        self.update(earlier)
        self.assert_same_state(run, earlier)
        with self.assertRaises(FileNotFoundError):
            restore_training(self.root, *earlier, self.mesh, step=1)
        resumed = self.make_run(23)
        self.assertEqual(restore_training(self.root, *resumed, self.mesh), 3)
        self.assert_same_state(run, resumed)
        with self.assertRaises(FileExistsError):
            new_checkpoints(self.root)

    def test_nonfinite_saves_preserve_healthy_checkpoints(self):
        run = self.make_run(11)
        reference = self.make_run(11)
        with new_checkpoints(self.root) as manager:
            for _ in range(2):
                self.update(run)
                self.update(reference)
                save_training(manager, *run)

            # Corrupt only the last expert so the check must cover every shard.
            with patch.object(manager, "save", wraps=manager.save) as save:
                for step, component, invalid in (
                    (3, "model", np.nan),
                    (4, "optimizer", np.inf),
                ):
                    self.update(run)
                    if component == "model":
                        variable = run.model.h[0].moe.w_fc
                    else:
                        variable = run.optimizer.opt_state[0].mu["h"][0]["moe"]["w_fc"]
                    healthy = variable.value
                    variable.value = healthy.at[-1, 0, 0].set(invalid)
                    with self.assertRaisesRegex(
                        FloatingPointError,
                        f"Non-finite {component} state at step {step}",
                    ):
                        save_training(manager, *run)
                    variable.value = healthy
                    self.assertEqual(sorted(manager.all_steps()), [1, 2])
                save.assert_not_called()

        resumed = self.make_run(23)
        self.assertEqual(restore_training(self.root, *resumed, self.mesh), 2)
        self.assert_same_state(reference, resumed)
        expected = self.update(reference)
        actual = self.update(resumed)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_array_equal(expected, actual)
        self.assert_same_state(reference, resumed)

    def test_reject_mismatched_configuration(self):
        run = self.make_run(11)
        self.update(run)
        with new_checkpoints(self.root) as manager:
            save_training(manager, *run)
        model, opt, _, train, val = self.make_run(23)
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            restore_training(
                self.root, model, opt, Training(0.02), train, val, self.mesh
            )
        # These changes alter the computation without changing parameter shapes.
        base = self.config
        for overrides in (
            {"rope_theta": 0.01},
            {"aux_loss_reduction": "mean"},
            {"value_residual_mode": "none"},
            {"z_loss_coeff": 0.0},
        ):
            self.config = replace(base, **overrides)
            with self.subTest(overrides=overrides), self.assertRaisesRegex(
                ValueError, "configuration mismatch"
            ):
                restore_training(self.root, *self.make_run(23), self.mesh)

    def test_restore_before_ablation_options(self):
        run = self.make_run(11)
        self.update(run)
        old = training_checkpoint._config(run.model, run.trainer)
        del old["model"]["aux_loss_reduction"]
        del old["model"]["value_residual_mode"]
        with new_checkpoints(self.root) as manager, patch.object(
            training_checkpoint, "_config", return_value=old
        ):
            save_training(manager, *run)
        restored = self.make_run(23)
        self.assertEqual(restore_training(self.root, *restored, self.mesh), 1)
        self.assert_same_state(run, restored)

    def test_missing_or_incomplete_run(self):
        run = self.make_run(11)
        with self.assertRaises(FileNotFoundError):
            restore_training(self.root, *run, self.mesh)
        (self.root / "1.orbax-checkpoint-tmp").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "No completed training checkpoint"):
            restore_training(self.root, *run, self.mesh)
