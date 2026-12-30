"""`usdchunks show custom_widget` describes the chunk instead of killing the process.

The example built its Qt button in main(). With no QApplication (the CLI, a catalog
describe, an MCP server) Qt aborted the process: exit 127, no message. A param dump over
every chunk died at this one.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_show_describes_the_custom_widget_chunk_with_no_qt_app() -> None:
    env = dict(os.environ, USD_CHUNK_DIRS=str(ROOT / "chunks"), PYTHONPATH=str(ROOT))
    env.pop("QT_QPA_PLATFORM", None)
    done = subprocess.run(
        [sys.executable, "-m", "usd_chunks.cli", "show", "custom_widget"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, f"exit {done.returncode}: {done.stderr[-800:]}"
    assert done.stdout.startswith("custom_widget (") and "Custom  custom" in done.stdout
