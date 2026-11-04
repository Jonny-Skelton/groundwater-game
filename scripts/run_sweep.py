"""Usage: python scripts/run_sweep.py configs/base_sweep.toml [--out results/base_sweep]"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wellgame.sweep import load_config, run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--out", default=None)
args = ap.parse_args()

out = Path(args.out or Path("results") / Path(args.config).stem)
run(load_config(args.config), out)
shutil.copy(args.config, out / "config.toml")   # keep the config next to its results
print(f"wrote {out}/summary.csv and {out}/policies.csv")
