# lidar_processing

LiDAR processing pipeline from E57 (see `lidar_processing_notes.md` and
`CHECKLIST.md`). Set up the environment once:

```bash
conda env create -f requirements/environment.yml
conda activate lidar_processing
```

Input E57 files are read-only. All outputs go to an `--out-dir` of your choice.
Production defaults are 0.01 m downsample / 0.10 m voxels; the examples below
use the faster dev values 0.25 m / 1.0 m (see `AGENTS.md`).

## Stage 1 — per scan position

Reads one E57, automatically detects every scan position it contains (via
pye57), assigns each a UID, voxel-downsamples, builds the OctoMap occlusion
grid from the scanner pose, and writes `{uid}_downsampled.laz`,
`{uid}_voxel_grid.npz`, `{uid}_summary.json` per scan, plus one
`<input>_summary.json` listing all scan positions:

```bash
python stage1_scan.py input.e57 --out-dir outputs/scans \
    --pc-resolution 0.25 --occ-voxel-size 1.0
```

## Stage 2 — scan-scan registration

Consumes a directory of stage-1 outputs (`*_downsampled.laz` +
`*_voxel_grid.npz`), picks the anchor (scan closest to the mean scan
position), registers the remaining scans one at a time (target chosen by
voxel-grid agreement), and writes `{uid}_coarse_registration.npy`,
`{uid}_fine_registration.npy`, `merged_scans.laz`, and
`registration_summary.json`:

```bash
python stage2_registration.py --scans-dir outputs/scans \
    --out-dir outputs/registration \
    --pc-resolution 0.25 --occ-voxel-size 1.0 --shared-voxel 1.0 \
    --icp-resolution 1.0
```

## Stage 3 — multiple plot registration

Plots are listed in a manifest JSON
(`[{"uid", "year", "path", "center": [x, y, z]}, ...]`):

```bash
python stage3_plots.py --manifest plots.json --out-dir outputs/plots \
    --shape rectangle --size 30 --icp-resolution 0.5
```

Writes `plot_{uid}_{target_year}_{anchor_year}_registration.npy` and
`{uid}_registered.laz` per plot.

## Stage 4 — ALS registration

```bash
python stage4_als.py --als als.laz --als-uid ALS_2021 \
    --als-date 2021-06-01 --tls-manifest tls.json \
    --out-dir outputs/als --icp-resolution 1.0 \
    --apply-to outputs/plots/plot_2021_registered.laz
```

Picks the temporally closest TLS (tie -> later), saves inverted
`{tls_uid}_{als_uid}_{coarse,fine}_registration.npy`, and applies the
inverted fine matrix to the given TLS plots.

## Stage 5 — plot processing

```bash
python stage5_plot_processing.py outputs/registration/merged_scans.laz \
    --out outputs/final.laz --smrf-cell 2.0 --veg-threshold 2.0
```

Runs outlier filter -> SMRF -> HAG -> vegetation classes, saving a .laz with
all extra dims plus `HeightAboveGround`.

## Tests

```bash
python -m unittest discover -s tests -v
```

Stdlib `unittest` only (no extra packages); all tests use synthetic data and
never touch the input E57 files. `tests/CHECKLOG.md` records what was run and
the actual results.
