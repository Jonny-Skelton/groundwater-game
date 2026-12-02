"""Spec C sweep: spatial Compact game on the real Upper Republican wells.

Usage: python scripts/run_spatial_compact.py configs/spatial_compact.toml [--section sweep|sensitivity] [--out results/spatial_compact]
Writes summary.csv (one row per parameter point), policies.csv (every policy
tried) and wells.csv (distance and d_i per well for each t, T).
"""
import argparse, csv, itertools, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib

from wellgame.spatial.compact_spatial import (SpatialCompact, distance_to_stream,
                                              glover_volume_fraction, stream_points)
from wellgame.spatial.drawdown import beta_matrix


def found_equilibria(g, n_random, seed=0):
    """Endpoints of BR dynamics from max, middle, min and random starts.
    Returns list of (label, q, W, cert)."""
    rng = np.random.default_rng(seed)
    starts = [("max", g.levels.max()), ("mid", g.levels[len(g.levels) // 2]), ("min", g.levels.min())]
    starts += [(f"rand{r}", rng.choice(g.levels, g.N)) for r in range(n_random)]
    out = []
    for lab, s in starts:
        q, _ = g.best_response_dynamics(s, seed=seed)
        out.append((lab, q, g.welfare(q), g.max_deviation_gain(q)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--section", default="sweep")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (__import__("os").cpu_count() or 2) - 1))
    a = ap.parse_args()
    cfg = tomllib.loads(Path(a.config).read_text())
    m, sw = cfg["model"], cfg[a.section]
    out = Path(a.out or ROOT / "results" / ("spatial_compact" if a.section == "sweep" else f"spatial_compact_{a.section}"))
    out.mkdir(parents=True, exist_ok=True)
    rev = {float(k): float(v) for k, v in m["revenue"].items()}

    rows = list(csv.DictReader(open(ROOT / m["wells"])))
    xy = np.array([[float(r["x_ft"]), float(r["y_ft"])] for r in rows])
    A = np.array([float(r["acres"]) for r in rows])
    dist = distance_to_stream(xy, stream_points(ROOT / m["streams"]))
    G = None
    if m.get("include_theis_lift", True):
        G = beta_matrix(xy, T=m["T_ft2_day"], S=m["S"], t_p=m["t_p_days"], r_eff=m["r_eff_ft"], eps=m["eps"]).G

    caps = sw.get("caps", cfg["sweep"]["caps"])
    n_fee = sw.get("fee_points", cfg["sweep"]["fee_points"])
    n_rand = sw.get("br_random_starts", cfg["sweep"]["br_random_starts"])
    slopes = np.diff([rev[q] for q in sorted(rev)]) / np.diff(sorted(rev))
    fees = np.linspace(0, 1.1 * slopes.max(), n_fee)

    well_cols = {"id": [r["id"] for r in rows], "x_ft": xy[:, 0], "y_ft": xy[:, 1], "acres": A, "dist_ft": dist}
    for ty, Tm in itertools.product(sw["t_years"], sw["T_mult"]):
        well_cols[f"d_t{ty}_T{Tm}"] = glover_volume_fraction(dist, m["T_ft2_day"] * Tm, m["S"], 365.0 * ty)
    ctx = dict(A=A, dist=dist, G=G, m=m, rev=rev, caps=caps, fees=fees, n_rand=n_rand)
    points = list(itertools.product(sw["P"], sw["kappa"], sw["w"], sw["t_years"], sw["T_mult"]))
    # Checkpointing: every finished point is appended to *.partial.jsonl, and a
    # rerun skips points already there, so an interrupted sweep resumes.
    import json
    ckpt = out / "points.partial.jsonl"
    summ, pol, done = [], [], set()
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                summ.append(rec["row"]); pol.extend(rec["pol"])
                done.add(tuple(rec["row"][k] for k in ("P", "kappa", "w", "t_years", "T_mult")))
    todo = [pt for pt in points if tuple(pt) not in done]
    print(f"{len(done)} points already done, {len(todo)} to run", flush=True)
    t0 = time.time()
    import multiprocessing as mp
    if todo:
        with mp.Pool(a.jobs, initializer=_init, initargs=(ctx,)) as pool, open(ckpt, "a") as fck:
            for row, prows in pool.imap_unordered(run_point, todo):
                summ.append(row); pol.extend(prows)
                fck.write(json.dumps({"row": row, "pol": prows}, default=float) + "\n"); fck.flush()
                print(f"[{len(summ)}/{len(points)}] P={row['P']:>4} k={row['kappa']} w={row['w']} t={row['t_years']:>2} "
                      f"T×{row['T_mult']}: gap {row['gap_pct']:.2f}%  cap {row['cap_rec_worst']:.2f} "
                      f"fee {row['fee_uniform_rec_worst']:.2f} wfee {row['fee_weighted_rec_worst']:.2f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    summ.sort(key=lambda r: tuple(r[k] for k in ("P", "kappa", "w", "t_years", "T_mult")))

    for name, data in (("summary.csv", summ), ("policies.csv", pol)):
        with open(out / name, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0]))
            wr.writeheader(); wr.writerows(data)
    with open(out / "wells.csv", "w", newline="") as f:
        wr = csv.writer(f); keys = list(well_cols)
        wr.writerow(keys); wr.writerows(zip(*[well_cols[k] for k in keys]))
    print("wrote", out)


CTX = {}


def _init(ctx):
    CTX.update(ctx)


def run_point(pt):
    P, kappa, w, ty, Tm = pt
    A, dist, G, m, rev = CTX["A"], CTX["dist"], CTX["G"], CTX["m"], CTX["rev"]
    caps, fees, n_rand = CTX["caps"], CTX["fees"], CTX["n_rand"]
    pol = []
    if True:
        d = glover_volume_fraction(dist, m["T_ft2_day"] * Tm, m["S"], 365.0 * ty)
        dbar = float((d * A).sum() / A.sum())
        base = SpatialCompact(acres=A, d=d, revenue=rev, k=m["k"], L0=m["L0"], P=P, kappa=kappa, w=w, G=G)
        qS, WS = base.optimum(extra_starts=[12.0])
        eq = found_equilibria(base, n_rand)
        Ws = [e[2] for e in eq]
        Wworst, Wbest = min(Ws), max(Ws)
        sq = eq[0]   # from status quo
        gap = WS - Wworst
        Atot = A.sum()
        row = dict(P=P, kappa=kappa, w=w, t_years=ty, T_mult=Tm, d_mean=dbar,
                   W_opt=WS, W_ne_worst=Wworst, W_ne_best=Wbest, W_sq=sq[2],
                   gap_per_acre=gap / Atot, gap_pct=100 * gap / WS if WS else np.nan,
                   n_ne_found=len({tuple(e[1]) for e in eq}), max_cert=max(e[3] for e in eq),
                   opt_share18=float((A * (qS == 18)).sum() / Atot), opt_share12=float((A * (qS == 12)).sum() / Atot),
                   opt_D_over_Dbar=base.depletion(qS) / base.Dbar,
                   sq_D_over_Dbar=base.depletion(sq[1]) / base.Dbar)

        def rec(Wp):
            return (Wp - Wworst) / gap if gap > 1e-6 else np.nan

        best = {}
        def add(kind, level, g):
            e = found_equilibria(g, 0)
            Wp_worst, Wp_sq = min(x[2] for x in e), e[0][2]
            r = dict(P=P, kappa=kappa, w=w, t_years=ty, T_mult=Tm, policy=kind, level=level,
                     W_worst=Wp_worst, W_sq=Wp_sq, rec_worst=rec(Wp_worst), rec_sq=rec(Wp_sq),
                     n_ne_found=len({tuple(x[1]) for x in e}), max_cert=max(x[3] for x in e))
            pol.append(r)
            if kind not in best or (np.nan_to_num(r["W_worst"], nan=-np.inf) > best[kind]["W_worst"]):
                best[kind] = r
        for c in caps:
            add("cap", c, base.with_(cap=c))
        for tau in fees:
            add("fee_uniform", tau, base.with_(tau=float(tau)))
            add("fee_weighted", tau, base.with_(tau=tau * d / dbar))
        for kind in ("cap", "fee_uniform", "fee_weighted"):
            b = best[kind]
            row[f"{kind}_best_level"] = b["level"]
            row[f"{kind}_rec_worst"] = b["rec_worst"]
            row[f"{kind}_rec_sq"] = b["rec_sq"]
        return row, pol


if __name__ == "__main__":
    main()
