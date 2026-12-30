"""CPU workers for the local rex integration tests. Never contact the Hub."""

import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock, patch
from zipfile import ZipFile

import jax
import numpy as np
import orbax.checkpoint as ocp

from checkpoint_recovery import run_recovery
from config import Config
from gpu_smoke import _run_steps
from tests.fixtures import checkpoint_hub, download_shard
from training_checkpoint import open_checkpoint


def tiny_config(**options) -> Config:
    return Config(
        n_layer=2,
        n_embed=16,
        n_glu_hidden=16,
        n_head=2,
        n_kv_head=1,
        block_size=8,
        vocab_size=32,
        sdpa_implementation="xla",
        **options,
    )


def smoke(output: Path) -> None:
    mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
    with mesh, jax.default_matmul_precision("BF16_BF16_F32"):
        result = _run_steps(tiny_config(), mesh)
    result.update(status="passed", backend="cpu", run_id=os.environ["REX_RUN_ID"])
    with (output / "cpu_smoke.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False)


def train(args: list[str]) -> Path:
    # Model state crosses processes via uploaded bytes. The downloader verifies
    # file names, sizes and checksums and restores through a fresh staging area.
    resuming = "--resume-hf" in args
    control = "--hf-repo" not in args
    files = {}
    if resuming:
        with ZipFile("fresh.zip") as saved:
            files = {name: saved.read(name) for name in saved.namelist()}

    def upload(*, folder_path, path_in_repo, allow_patterns, **kwargs):
        with ZipFile("resumed.zip" if resuming else "fresh.zip", "x") as saved:
            for name in allow_patterns:
                saved.write(folder_path / name, f"{path_in_repo}/{name}")

    api = Mock()
    api.upload_folder.side_effect = upload
    config = Mock(default_remat_experts=True, side_effect=tiny_config)
    with (
        checkpoint_hub(api, files),
        patch("hf_auth.RUNPOD_ENV", Path.home() / "rp_environment"),
        patch.dict("sys.modules", {"huggingface_hub.utils": Mock()}),
        patch("config.Config", config),
        patch(
            "utils.generate_readable_code",
            return_value="control" if control else "resumed" if resuming else "fresh",
        ),
        patch("sys.argv", ["train.py", *args]),
    ):
        hub = sys.modules["huggingface_hub"]
        hub.hf_hub_download.side_effect = download_shard
        hub.get_token.side_effect = lambda: os.environ.get("HF_TOKEN")
        job = runpy.run_path("train.py", run_name="__main__")
    if os.environ.get("HF_TOKEN") != (None if control else "hf_rex_fixture"):
        raise AssertionError("Unexpected worker authentication state")
    if control:
        api.upload_folder.assert_not_called()
    else:
        api.upload_folder.assert_called_once()
    if resuming and (not files or api.hf_hub_download.call_count != len(files)):
        raise RuntimeError("Resume did not download the entire saved checkpoint")
    return job["checkpoint_dir"]


def verify_continuity(output: Path) -> None:
    """Compare the resumed save with three uninterrupted updates from the same seed."""

    def load(directory: Path):
        with open_checkpoint(directory, 3) as (manager, step, metadata):
            return manager.restore(step, args=ocp.args.StandardRestore()), metadata

    control = train(["--stop-after-steps", "3", "--max-cached-shards", "3"])
    report = json.loads((output / "checkpoint_recovery.json").read_text())
    expected, original = load(control)
    actual, restored = load(control.with_name(report["resumed"]["run_name"]))
    if original != restored:
        raise AssertionError("Checkpoint configuration or dataset cursors changed")
    for name in ("model", "optimizer"):
        left, structure = jax.tree.flatten(expected[name])
        right, restored_structure = jax.tree.flatten(actual[name])
        if not left or structure != restored_structure:
            raise AssertionError(f"Restored {name} structure differs")
        for a, b in zip(left, right, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), strict=True)
        print(
            f"Verified {len(left)} {name} arrays against uninterrupted training",
            flush=True,
        )


def main() -> None:
    if jax.default_backend() != "cpu" or os.environ["HF_HUB_OFFLINE"] != "1":
        raise RuntimeError("Local rex tests require CPU and an offline Hub")
    output = Path(os.environ["REX_ARTIFACTS"])
    mode = sys.argv[1]
    if mode == "smoke":
        smoke(output)
    elif mode == "train":
        train(sys.argv[2:])
    elif mode == "recovery":
        run_recovery(
            output,
            "offline/tiny-moe",
            train_command=(sys.executable, "-u", "-m", "tests.rex_workload", "train"),
        )
        verify_continuity(output)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
