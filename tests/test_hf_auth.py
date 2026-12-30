import io
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from huggingface_hub import get_token
from huggingface_hub.utils import build_hf_headers

import hf_auth


class HubAuthTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.exports = root / "rp_environment"
        self.cache = root / "token"
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(hf_auth, "RUNPOD_ENV", self.exports))
        self.enterContext(
            patch("huggingface_hub.constants.HF_TOKEN_PATH", str(self.cache))
        )

    def test_existing_environment_or_cached_login_takes_precedence(self):
        self.exports.mkdir()  # Opening this would fail.
        self.cache.write_text("cached-login")
        os.environ.update(HF_TOKEN="explicit", RUNPOD_HF_TOKEN="hf_injected")
        hf_auth.configure_hf_auth()
        self.assertEqual(get_token(), "explicit")
        del os.environ["HF_TOKEN"]
        hf_auth.configure_hf_auth()
        self.assertEqual(get_token(), "cached-login")
        self.assertNotIn("HF_TOKEN", os.environ)
        self.assertEqual(self.cache.read_text(), "cached-login")

    def test_noninteractive_ssh_imports_only_the_literal_token(self):
        for assignment in (
            'export HF_TOKEN="hf_example"',
            "export RUNPOD_HF_TOKEN='hf_example'",
            "HF_TOKEN=hf_example",
        ):
            with self.subTest(assignment=assignment), patch.dict(os.environ):
                self.exports.write_text(
                    'export RUNPOD_API_KEY="unrelated"\n'
                    "export OTHER_HF_TOKEN=hf_other\n"
                    f"{assignment}\n"
                )
                output = io.StringIO()
                with redirect_stderr(output), redirect_stdout(output):
                    hf_auth.configure_hf_auth()
                headers = build_hf_headers(token=True)
                self.assertEqual(headers["authorization"], "Bearer hf_example")
                self.assertEqual(dict(os.environ), {"HF_TOKEN": "hf_example"})
                self.assertEqual(output.getvalue(), "")
                self.assertFalse(self.cache.exists())

    def test_prefixed_pod_variable_available_without_export_file(self):
        os.environ["RUNPOD_HF_TOKEN"] = "hf_injected"
        hf_auth.configure_hf_auth()
        self.assertEqual(get_token(), "hf_injected")

    def test_missing_or_malformed_exports_fail_without_executing_or_echoing(self):
        marker = self.exports.with_name("executed")
        for value in (
            None,
            "",
            "{{ RUNPOD_SECRET_HF_TOKEN }}",
            f'hf_example"$(touch {marker})"',
            "hf_example; echo unexpected",
        ):
            with self.subTest(value=value):
                if value is not None:
                    self.exports.write_text(f'export HF_TOKEN="{value}"\n')
                with self.assertRaisesRegex(ValueError, "HF_TOKEN") as error:
                    hf_auth.configure_hf_auth()
                self.assertNotIn("hf_example", str(error.exception))
                self.assertNotIn("HF_TOKEN", os.environ)
                self.assertFalse(marker.exists())

    def test_unreadable_exports_give_actionable_error(self):
        self.exports.mkdir()
        with self.assertRaisesRegex(ValueError, "Set HF_TOKEN"):
            hf_auth.configure_hf_auth()

    def test_unresolved_secret_is_not_a_login(self):
        os.environ["HF_TOKEN"] = "{{ RUNPOD_SECRET_HF_TOKEN }}"
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            hf_auth.configure_hf_auth()
