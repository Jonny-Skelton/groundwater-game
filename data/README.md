# Data

Nothing in the non-spatial model needs data files; parameters live in
`configs/`. This folder is for the spatial extension and calibration inputs.

- `raw/` — downloads exactly as received (well registry exports, yield tables).
  Note the URL and download date in a `SOURCES.md` beside them.
- `processed/` — cleaned tables the code reads, e.g. `wells.csv` with
  `id, x_ft, y_ft, acres`.

Large raw files are git-ignored; keep the scripts that produce `processed/`.
