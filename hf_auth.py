"""Resolve Hub credentials for checkpoint-enabled training on SSH workers."""

import os
import re
from pathlib import Path

RUNPOD_ENV = Path("/etc/rp_environment")


def _runpod_token() -> str | None:
    # Some RunPod images only export variables with the RUNPOD_ prefix.
    token = os.environ.get("RUNPOD_HF_TOKEN")
    if token:
        return token.strip()

    # Noninteractive SSH can skip .bashrc. Read only a literal assignment,
    # without executing shell expressions or importing other Pod secrets.
    try:
        with RUNPOD_ENV.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                match = re.fullmatch(
                    r"""(?:export\s+)?(?:RUNPOD_)?HF_TOKEN=(["']?)(hf_[\w-]+)\1""",
                    line.strip(),
                    re.ASCII,
                )
                if match:
                    return match[2]
    except FileNotFoundError:
        pass
    except OSError as error:
        raise ValueError(
            "Cannot read /etc/rp_environment. Set HF_TOKEN for SSH."
        ) from error
    return None


def configure_hf_auth() -> None:
    """Preserve an existing Hub login or expose the Pod secret to this process."""
    from huggingface_hub import get_token

    if os.environ.get("HF_TOKEN", "").strip().startswith("{{"):
        raise ValueError("Unresolved HF_TOKEN secret reference in the Pod template")
    if get_token():
        return

    token = _runpod_token()
    if not token or not re.fullmatch(r"hf_[\w-]+", token, re.ASCII):
        raise ValueError(
            "--hf-repo requires HF_TOKEN or a Hugging Face login. "
            "On RunPod, bind the HF_TOKEN secret in the Pod template."
        )
    os.environ["HF_TOKEN"] = token
