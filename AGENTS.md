# lidar_processing project notes

## Environment
- Dedicated conda env: `lidar_processing` (created from `requirements/environment.yml`).
  Activate it (`conda activate lidar_processing`) and run scripts with plain `python`.

## Dev-speed resolutions (development only, not production defaults)
- Point cloud voxel downsample: 0.25 m (production default: 0.01 m)
- Occlusion / shared comparison grid: 1.0 m (production default: 0.10 m)

## Data
- Input E57 files are read-only (the data directory is gitignored). Never write
  into it; test outputs go to /tmp or an outputs dir outside it.
