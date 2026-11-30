"""Clean the Nebraska well registry export into one row per pumping location.

Usage: python scripts/prepare_wells.py [--nrd "Upper Republican"] [--out PATH]

Reads the gitignored raw export, keeps the active registered irrigation wells
of one NRD, merges wells that share an X/Y, and writes
`data/processed/wells_<nrd_slug>.csv` with the columns `spatial/` wants:

    id, x_ft, y_ft, acres, pump_gpm, static_wl_ft, pumping_wl_ft,
    owner_id, common_carrier

Decisions worth knowing about, all of them visible in the run summary:

  * Merging. Two registrations at the same X/Y are one hole in the ground as
    far as drawdown is concerned, so they become one row: acres and pump rate
    add, water levels average over whatever values exist, and the row takes
    the first registration number. Where merged registrations give *identical*
    acres (one field filed once per well), adding them overstates the
    irrigated area; the summary counts those groups.
  * Water levels are well properties, not quantities, so they average rather
    than add. A blank stays blank.
  * Owner. Merged rows take the owner of the largest well, so a shared
    location lands with whoever irrigates most of it.
  * common_carrier is true when any merged registration has a SeriesType
    other than "Single Project" — those wells pump into shared pipe, so their
    pumping is not an independent choice.
"""

import argparse
import csv
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STATUS = "Active Registered Well"
WELL_USE = "Irrigation"
SINGLE_PROJECT = "Single Project"

FIELDS = ["id", "x_ft", "y_ft", "acres", "pump_gpm",
          "static_wl_ft", "pumping_wl_ft", "owner_id", "common_carrier"]

EARTH_FT = 20902231.0   # mean earth radius, feet


def slug(name: str) -> str:
    """'Papio-Missouri River' -> 'papio_missouri_river'."""
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", name.lower())).strip("_")


def num(raw: str) -> float | None:
    """Parse a registry number; blanks and junk come back as None."""
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def fmt(v: float | None) -> str:
    """Two decimals, trailing zeros trimmed. Never %g: it would round a
    1,066,760.10 ft coordinate to 6 significant digits and lose ten feet of
    well separation, which the drawdown matrix reads as distance."""
    return "" if v is None else f"{round(v, 2):f}".rstrip("0").rstrip(".")


def mean(vals: list[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def check_units(rows: list[dict], n_pairs: int = 400) -> float | None:
    """Median (X/Y distance) / (lat-long distance) over random well pairs.

    The drawdown model reads x_ft/y_ft as feet, so confirm that against the
    lat/long columns rather than trusting the column names. ~1.0 means feet.
    """
    if len(rows) < 2:
        return None
    rng = random.Random(0)
    ratios = []
    for _ in range(n_pairs):
        a, b = rng.sample(rows, 2)
        lat1, lon1 = num(a["Latitude"]), num(a["Longitude"])
        lat2, lon2 = num(b["Latitude"]), num(b["Longitude"])
        if None in (lat1, lon1, lat2, lon2):
            continue
        p1, p2 = math.radians(lat1), math.radians(lat2)
        h = (math.sin((p2 - p1) / 2) ** 2
             + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
        d_geo = 2 * EARTH_FT * math.asin(math.sqrt(h))
        if d_geo < 1000:            # neighbouring wells: coordinate rounding dominates
            continue
        ratios.append(math.dist((num(a["X"]), num(a["Y"])),
                                (num(b["X"]), num(b["Y"]))) / d_geo)
    if not ratios:
        return None
    ratios.sort()
    return ratios[len(ratios) // 2]


def near_pairs(wells: list[dict], tol_ft: float = 50.0) -> int:
    """Count output locations closer than `tol_ft` to another one.

    Merging only joins *identical* coordinates, so wells a few feet apart
    survive as separate rows. Theis drawdown goes as log(1/r), so a pair at
    0.1 ft reads as a near-infinite mutual externality. Worth seeing before
    `drawdown.beta_matrix` runs, not after.
    """
    pts = sorted((float(w["x_ft"]), float(w["y_ft"])) for w in wells)
    flagged = set()
    for i, a in enumerate(pts):
        for j in range(i + 1, len(pts)):
            b = pts[j]
            if b[0] - a[0] > tol_ft:
                break
            if math.dist(a, b) < tol_ft:
                flagged.update((i, j))
    return len(flagged)


def load(path: Path, nrd: str) -> tuple[list[dict], dict[str, int]]:
    """Rows for one NRD's active irrigation wells, plus what each filter cost."""
    counts = {"read": 0, "status": 0, "use": 0, "nrd": 0, "acres": 0, "no_xy": 0}
    kept = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            counts["read"] += 1
            if row["Status"] != STATUS:
                counts["status"] += 1
            elif row["WellUseDescription"] != WELL_USE:
                counts["use"] += 1
            elif row["NRDName"] != nrd:
                counts["nrd"] += 1
            elif not (num(row["Acres"]) or 0) > 0:
                counts["acres"] += 1          # missing or non-positive acreage
            elif num(row["X"]) is None or num(row["Y"]) is None:
                counts["no_xy"] += 1
            else:
                kept.append(row)
    return kept, counts


def merge(rows: list[dict]) -> tuple[list[dict], int, int]:
    """One output row per distinct X/Y. Returns rows, #merged groups, #suspect."""
    groups = defaultdict(list)
    for row in rows:
        groups[(num(row["X"]), num(row["Y"]))].append(row)

    out, merged, suspect = [], 0, 0
    for (x, y), wells in sorted(groups.items()):
        acres = [num(w["Acres"]) for w in wells]
        if len(wells) > 1:
            merged += 1
            if len(set(acres)) == 1:
                suspect += 1   # one acreage filed per well, so the sum inflates it
        rates = [r for r in (num(w["PumpRate"]) for w in wells) if r is not None]
        static = [v for v in (num(w["StaticWaterLevel"]) for w in wells) if v is not None]
        pumping = [v for v in (num(w["PumpingWaterLevel"]) for w in wells) if v is not None]
        biggest = max(wells, key=lambda w: num(w["Acres"]))
        out.append({
            "id": min(w["RegistrationNumber"] for w in wells),
            "x_ft": fmt(x),
            "y_ft": fmt(y),
            "acres": fmt(sum(acres)),
            "pump_gpm": fmt(sum(rates) if rates else None),
            "static_wl_ft": fmt(mean(static)),
            "pumping_wl_ft": fmt(mean(pumping)),
            "owner_id": biggest["OwnerID"],
            "common_carrier": str(any(w["SeriesType"] != SINGLE_PROJECT
                                      for w in wells)).lower(),
        })
    return out, merged, suspect


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nrd", default="Upper Republican", help="NRDName to keep")
    ap.add_argument("--raw", default=str(ROOT / "data/raw/UTIL_GroundwaterWells_DWEE.csv"))
    ap.add_argument("--out", default=None,
                    help="default data/processed/wells_<nrd_slug>.csv")
    args = ap.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        print(f"missing {raw} - it is gitignored; see data/README.md", file=sys.stderr)
        return 1

    rows, counts = load(raw, args.nrd)
    if not rows:
        print(f"no active irrigation wells with acreage in NRD {args.nrd!r}", file=sys.stderr)
        return 1

    wells, merged, suspect = merge(rows)
    ids = [w["id"] for w in wells]
    if len(set(ids)) != len(ids):
        print("ids are not unique - the registry reused a registration number",
              file=sys.stderr)
        return 1

    out = Path(args.out) if args.out else ROOT / "data/processed" / f"wells_{slug(args.nrd)}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(wells)

    acres = sum(float(r["acres"]) for r in wells)
    carriers = sum(1 for r in wells if r["common_carrier"] == "true")
    blank = {c: sum(1 for r in wells if r[c] == "")
             for c in ("pump_gpm", "static_wl_ft", "pumping_wl_ft")}
    ratio = check_units(rows)

    print(f"{args.nrd}: read {counts['read']} rows, dropped "
          f"{counts['status']} inactive, {counts['use']} not irrigation, "
          f"{counts['nrd']} other NRDs, {counts['acres']} without positive acres, "
          f"{counts['no_xy']} without coordinates")
    print(f"  {len(rows)} wells -> {len(wells)} locations "
          f"({merged} shared a coordinate, {suspect} of those repeated one acreage)")
    print(f"  {acres:,.0f} irrigated acres, {carriers} locations on a common carrier")
    print("  blank after merge: " + ", ".join(f"{k} {v}" for k, v in blank.items()))
    near = near_pairs(wells)
    if near:
        print(f"  {near} locations sit within 50 ft of another; distinct coordinates, so "
              "they did not merge - check them before trusting log(1/r) drawdown")
    if ratio is not None:
        flag = "" if abs(ratio - 1) < 0.01 else "   <- NOT FEET, check the projection"
        print(f"  units check: X/Y distance is {ratio:.4f}x the lat/long distance{flag}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
