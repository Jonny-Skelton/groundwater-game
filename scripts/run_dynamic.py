"""Usage: python scripts/run_dynamic.py configs/dynamic.toml [--out results/dynamic] [--workers 8]"""

import argparse
import os
import shutil
import sys
from pathlib import Path

# one BLAS thread per worker process; the pool supplies the parallelism
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wellgame.capacity_sweep import run_dynamic  # noqa: E402
from wellgame.sweep import load_config  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out or Path("results") / Path(args.config).stem)
    run_dynamic(load_config(args.config), out, workers=args.workers)
    shutil.copy(args.config, out / "config.toml")
    print(f"wrote {out}/summary.csv and {out}/policies.csv")
