"""Console output must be ASCII.

On Windows, piped or redirected output uses the ANSI code page, which cannot
encode characters like β, so printing one crashes the run before it writes
any results.
"""

import subprocess
import sys
from pathlib import Path

from wellgame.sweep import load_config, run

ROOT = Path(__file__).resolve().parents[1]


def test_sweep_progress_is_ascii(tmp_path, capsys):
    run(load_config(ROOT / "configs/worked_example.toml"), tmp_path)
    out = capsys.readouterr().out
    assert out and out.isascii()


def test_sweep_survives_a_cp1252_pipe(tmp_path):
    env = {**__import__("os").environ, "PYTHONIOENCODING": "cp1252",
           "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run_sweep.py"),
                        str(ROOT / "configs/worked_example.toml"), "--out", str(tmp_path)],
                       capture_output=True, env=env)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert (tmp_path / "summary.csv").exists()
