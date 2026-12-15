# Implementation checklist

Derived from `lidar_processing_notes.md`. Each scan position gets its own UID.
Defaults: point cloud voxel downsample 0.01 m, occlusion grid 0.10 m.

## 1. Per individual scan position
- [x] Assign a UID to each scan position
- [x] Voxel downsample to user-chosen resolution (default 0.01 m)
- [x] Occlusion check with OctoMap at user-chosen voxel size (default 0.10 m)
- [x] Save voxel grid with occupied, empty, and unknown voxels
- [x] Structured-grid surface normals (RowIndex/ColumnIndex cross product) at
      full resolution, oriented toward the scanner, saved as NormalX/Y/Z

## 2. Scan-scan registration
- [x] Pick anchor: scan closest to the average of all scan positions
- [x] Align all scans to a shared 0.10 m grid for voxel comparison
- [x] Target selection criteria, in order: highest occupied-voxel agreement,
      then highest empty-voxel agreement, then lowest unknown proportion,
      then random among ties
- [x] Recalculate occlusion grid of newly merged points after each merge
- [x] Coarse ICP, translation only; save as `target_UID_coarse_registration`
- [x] Fine ICP, translation + rotation, incorporating coarse translation;
      save as `target_UID_fine_registration`
- [x] Merge anchor + registered target, downsample to 0.01 m; becomes new anchor
- [x] Repeat until all scan positions registered
- [x] Apply fine registration to original scans, merge, downsample to 0.01 m,
      save as `.laz` with all E57 extra dims

## 3. Multiple plot registration
- [x] Crop all plots to user-specified shape/size around plot center
      (default: 30 m rectangle, 15 m radius circle)
- [x] Anchor = oldest plot; target = oldest unregistered plot
- [x] ICP with translation + rotation; save as
      `plot_UID_target_year_anchor_year_registration`
- [x] Registered target becomes new anchor; repeat until all plots registered
- [x] Apply each plot's registration to its full point cloud

## 4. ALS registration
- [x] For plots coincident with ALS, pick TLS with closest temporal match
      (tie -> later TLS)
- [x] ALS = target, TLS = anchor
- [x] Coarse ICP, no rotation; invert and save as
      `TLS_UID_ALS_UID_coarse_registration`
- [x] Fine ICP with rotation, incorporating coarse translation; invert and
      save as `TLS_UID_ALS_UID_fine_registration`
- [x] Apply fine registration matrix to all registered TLS plots

## 5. Plot processing
- [x] Statistical outlier filter
- [x] SMRF ground filter
- [x] HAG classification
- [x] Vegetation assignment
- [x] Save as `.laz`, preserving all prior extra dims plus HAG
