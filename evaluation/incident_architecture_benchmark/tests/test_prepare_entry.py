"""A public checkout can prepare and check the full design without private records."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PrepareEntryTests(unittest.TestCase):
    def test_documented_commands_work_without_prior_campaign(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "prepared"
            prepared = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "architecture_study.prepare",
                    "--destination",
                    str(destination),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(len(prepared.stdout.strip()), 64)
            checked = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "architecture_study.runner",
                    "check",
                    "--root",
                    str(destination),
                    "--plan-sha256",
                    prepared.stdout.strip(),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("360", checked.stdout)
            self.assertFalse((destination / "records").exists())
            repeated = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "architecture_study.prepare",
                    "--destination",
                    str(destination),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("already exists", repeated.stderr)
