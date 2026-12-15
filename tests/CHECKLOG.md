# Check log

- 2026-12-14: Section 2 scan-scan registration ran end-to-end on 3 synthetic
  scans (1 m dev resolution) built from the real E57 with known translation
  offsets via `python -m lidar_processing.registration --scans-dir
  /tmp/lidar_scans --out-dir /tmp/lidar_reg_out --pc-resolution 1.0
  --occ-voxel-size 1.0 --shared-voxel 1.0 --icp-resolution 1.0`. Anchor picked
  by mean position; recovered fine matrices match ground-truth inverses to
  0.0000 m / 0.0000 deg; merged_scans.laz has 27508 pts with all E57 extra dims.
  select_target unit-checked: occupied > empty > unknown-proportion ordering
  and random tiebreak all behave. Note: PDAL filters.icp diverges on this
  vegetated data when rotation is present and point sets differ (translation-
  only converges exactly); fine step starts from coarse-aligned clouds.
- 2026-12-14: Section 2 two-step registration re-validated with combined
  rotation (<=0.5 deg about centroid) + translation (<=1.5 m) synthetic
  misalignments at 1 m dev resolution. Coarse = constrained translation-only
  ICP (custom, NN + translation update); fine = PDAL filters.icp on the
  coarsely-aligned cloud. Result: rotation error 0.0000 deg on both targets,
  translation error 0.05/0.35 m. Supersedes the earlier note: PDAL's
  unconstrained ICP does diverge with rotation on this data, which is why
  the coarse step must be truly translation-constrained rather than a full
  ICP with the rotation dropped afterwards.
- 2026-12-14: Section 3 plot registration ran on 3 synthetic plots (years
  2020-2022, 30 m rectangle crop, 0.5 m ICP) via `python -m
  lidar_processing.plots --manifest ... --shape rectangle --size 30`.
  With realistic misalignments (<=0.2 deg, <=1 m): chained displacement vs
  ground truth 0.002 m (2021) and ~1.0 m (2022, compounding through the
  registered intermediate anchor). With large synthetic misalignments
  (<=0.5 deg, <=3 m): 2022 hop reaches ~3 m mean error, ICP local minimum on
  the small crop; matrices saved as plot_<uid>_<year>_<anchor_year>_registration.npy.
- 2026-12-14: Review pass over sections 1-3: all modules compile; section 2
  integration re-run after cleanup (anchor synth_scan_001, both targets
  registered, errors consistent with rotation+translation ground truth);
  select_target unit check still passes (A wins on occupied then empty
  agreement); E57 md5 unchanged (f5bbe705cae4ab62), size/mtime original.
  Fixes from review: icp_transform now raises on non-finite (diverged) ICP
  output; removed dead xyz_ds/keep bookkeeping in register_scans.
- 2026-12-14: Section 4 ALS registration ran on synthetic ALS (2 m voxels, 7496
  pts vs 27508 TLS) with known rotation+translation, via `python -m
  lidar_processing.als --als ... --als-date 2021-06-01 --tls-manifest ...`.
  Closest TLS picked correctly (tie -> later verified in unit check). Inverted
  fine matrix recovers the applied ALS misalignment to 0.0000 m / 0.0000 deg
  (point-displacement metric); saved as
  TLS_2021_ALS_2021_{coarse,fine}_registration.npy and applied to both
  registered TLS plots.
- 2026-12-14: Section 5 plot processing ran on the section-1 downsampled
  cloud via `python -m lidar_processing.plot_processing ... --smrf-cell 2.0`.
  PDAL filters.outlier -> filters.smrf -> filters.hag_nn, then vegetation
  classes from HAG (2 ground / 4 medium / 5 high). Output .laz verified:
  359605 pts, all E57 extra dims incl. Omit preserved (carried over by position
  because PDAL's LAS reader drops non-standard dims), HeightAboveGround extra
  dim present. E57 md5 unchanged.
- 2026-12-14: Full end-to-end pass at dev resolutions (0.25 m/1.0 m scan,
  1.0 m elsewhere): S1 on the real E57 (36,407,450 -> 359,605 pts), S2 on 3
  synthetic scans, S3 on 3 synthetic plots, S4 with sparse synthetic ALS, S5
  on merged_scans.laz. All stages exit 0. Verification: S2 fine matrices
  recover ground truth to 0.0000 m mean displacement; S4 inverted fine matrix
  0.0000 m / 0.0000 deg; S5 final .laz has 27,510 pts, classes 2/4/5,
  HeightAboveGround plus all E57 extra dims. E57 md5 unchanged
  (f5bbe705cae4ab62).
- 2026-12-14: Adversarial pass: added int64-overflow guards to voxel key
  linearization in scan.voxel_downsample and registration._voxel_keys (20 km
  at 0.01 m silently overflowed before); unit checks pass for guard, crop_plot
  bad shape, closest_tls tie->later, voxel_downsample uniqueness. Input data
  dir added to .gitignore (verified with git check-ignore). S2 smoke re-run exit 0.
  E57 md5 unchanged.
- 2026-12-14: Stage 1 reworked per review: pye57 (pip) reads E57 per scan
  position instead of PDAL (which merges scans). The project E57 contains 5
  scan positions (confirmed via scan_count); pye57 returns local-frame points,
  so the scan pose (rotation+translation from ScanHeader) is applied to get
  global coords. `python stage1_scan.py <e57> --out-dir ...` auto-assigns UIDs
  (<stem>_scan_NNN), uses the scanner pose as occlusion sensor origin, and
  processes all scans in one run: 5 scans, 6.6-8.4M pts each, global bboxes,
  occupied+empty voxels, extra dims preserved, zero OctoMap warnings. Stage 2
  re-run on the 5 real scans via `python stage2_registration.py`: anchor
  scan_001, all 4 targets registered, centroid corrections 0.04-0.14 m
  (consistent with scanner-co-registered scans). Repo docs now use
  `python stageN_*.py` entry scripts and reference no user paths or gitignored
  files.
- 2026-12-14: Switched all .laz writers (scan.save_laz, registration temp
  writer) from LAS 1.2 to LAS 1.4 (point format 3, valid in 1.4). Verified:
  roundtrip write/read reports version 1.4 with extra dims intact; stage 1
  re-run on the project E57 produces LAS 1.4 outputs for all 5 scans.
- 2026-12-14: Stage 1 now computes structured-grid surface normals at full
  resolution (grid_normals: row/col neighbor cross products in the local
  frame, rotated to global by the scan pose, oriented toward the scanner;
  NaN where grid neighbors are missing). Stage 1 re-run on the project E57:
  NormalX/Y/Z present in all 5 output .laz files; scan_000 has 149,166 valid
  normals of 185,834 downsampled pts, all unit length (|n| min/max 1.0000),
  100% oriented toward the scanner position.
- 2026-12-14: Added tests/test_pipeline.py (stdlib unittest, synthetic data
  only): 12 tests covering voxel_downsample (uniqueness, keep indices, int64
  overflow guard), grid_normals (unit length, scanner orientation, NaN for
  isolated points), grid comparison tiebreaks + random tie, closest_tls
  nearer/tie->later, crop_plot shapes, apply_transform, translation-only ICP
  shift recovery, PDAL ICP small rigid recovery, LAS 1.4 + extra-dim roundtrip.
  `python -m unittest discover -s tests` -> 12 tests, OK (12.8 s). Two initial
  failures were wrong test expectations (corner points do get one-sided
  tangents; second-order curvature in the synthetic surface), fixed in the
  tests, not the code.
- 2026-12-14: Section 1 per-scan pipeline ran end-to-end on the project E57
  input (read-only) via
  `python -m lidar_processing.scan ... --pc-resolution 0.25 --occ-voxel-size 1.0`
  (dev-speed resolutions): 36,407,450 pts -> 359,605 downsampled; voxel grid
  22,116 occupied + 38,583 empty at 1.0 m; outputs `.laz`/`.npz`/summary JSON
  written. Verified: laspy reads the .laz back with extra dims
  Blue/Green/Intensity/Omit/Red; npz arrays and bbox sane; E57 size/mtime
  unchanged.
