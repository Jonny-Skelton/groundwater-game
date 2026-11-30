# Data

Nothing in the non-spatial model needs data files; parameters live in
`configs/`. This folder is for the spatial extension and calibration inputs.

- `raw/` — downloads exactly as received (well registry exports, yield tables).
  Note the URL and download date in a `SOURCES.md` beside them.
- `processed/` — cleaned tables the code reads, one per NRD:
  `wells_<nrd_slug>.csv` with `id, x_ft, y_ft, acres, pump_gpm,
  static_wl_ft, pumping_wl_ft, owner_id, common_carrier`.

Large raw files are git-ignored; keep the scripts that produce `processed/`.

## Building `processed/`

```bash
python scripts/prepare_wells.py                              # Upper Republican
python scripts/prepare_wells.py --nrd "Central Platte"
```

From `raw/UTIL_GroundwaterWells_DWEE.csv` it keeps the active registered
irrigation wells of one NRD that report positive acreage, then merges the
registrations sharing an X/Y into one row, since drawdown cannot tell them
apart. The run summary prints what each filter dropped and three things to
look at before using the output:

- **locations that repeated one acreage.** A field filed once per well sums to
  several times its real area. Upper Republican has 4 such groups, the worst a
  897.2-acre field counted twice.
- **locations within 50 ft of each other.** Distinct coordinates, so they do
  not merge, but `log(1/r)` drawdown reads a 0.13-ft gap as a near-infinite
  mutual externality. Upper Republican has 22.
- **the units check.** X/Y distances are compared against the lat/long
  columns; ~1.0 confirms the coordinates really are feet.

Acres and pump rate add across a merge; water levels average, because they
describe the well rather than a quantity.
