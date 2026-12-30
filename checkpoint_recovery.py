"""Exercise a real Hub checkpoint round trip in two separate training processes."""

import argparse
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from checkpoint_download import hf_run_name


def run_recovery(
    output: Path,
    repo: str,
    *,
    should_stop: Callable[[], bool] = lambda: False,
    train_command: tuple[str, ...] = (
        sys.executable,
        "-u",
        str(Path(__file__).with_name("train.py")),
    ),
) -> None:
    """Run two updates, restore their checkpoint, then finish one more update."""
    if not repo:
        raise ValueError("Set run.env.TINY_MOE_HF_REPO to OWNER/NAME")
    report = output / "checkpoint_recovery.json"
    if report.exists():
        raise FileExistsError(report)

    def train(phase: str, start: int, updates: int, source: str | None) -> dict:
        logs = output / phase
        logs.mkdir(parents=True, exist_ok=False)
        command = [
            *train_command,
            "--hf-repo",
            repo,
            "--log-dir",
            str(logs),
            "--max-cached-shards",
            "3",
            "--stop-after-steps",
            str(updates),
        ]
        if source is None:
            command.extend(["--checkpoint-interval", str(updates)])
        else:
            command.extend(["--resume-hf", source, "--resume-step", str(start)])
        if should_stop():
            raise InterruptedError("Checkpoint recovery interrupted")
        subprocess.run(command, check=True)
        if should_stop():
            raise InterruptedError("Checkpoint recovery interrupted")
        summaries = list(logs.glob("*_summary.json"))
        if len(summaries) != 1:
            raise RuntimeError(f"Expected one completed {phase} training run")
        result = json.loads(summaries[0].read_text())
        hf_run_name(result["run_name"])
        if (
            result["hf_repo"] != repo
            or result["resume_hf"] != source
            or result["initial_step"] != start
            or result["final_step"] != start + updates
            or result["checkpoint_step"] != start + updates
        ):
            raise RuntimeError(f"Unexpected {phase} checkpoint or optimizer step")
        before, after = result["initial_cursors"], result["final_cursors"]
        if before["train"] == after["train"] or before["val"] != after["val"]:
            raise RuntimeError(f"Unexpected {phase} dataset progress")
        return result

    fresh = train("fresh", 0, 2, None)
    resumed = train("resumed", fresh["final_step"], 1, fresh["run_name"])
    if fresh["run_name"] == resumed["run_name"]:
        raise RuntimeError("Resumed training must write to a new run")
    if fresh["final_cursors"] != resumed["initial_cursors"]:
        raise RuntimeError("Restored dataset cursors differ from the saved cursors")
    result = {
        "run_id": os.environ.get("REX_RUN_ID"),
        "status": "passed",
        "fresh": fresh,
        "resumed": resumed,
    }
    with report.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(f"Checkpoint recovery passed. Report saved to {report}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    # Rex signals the entire process group. Wait for the child to finish saving.
    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    interrupted = False
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    run_recovery(
        args.output_dir,
        os.environ.get("TINY_MOE_HF_REPO", ""),
        should_stop=lambda: interrupted,
    )


if __name__ == "__main__":
    main()
