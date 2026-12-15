# Environment setup

Create the project conda environment:

```bash
conda env create -f requirements/environment.yml
conda activate lidar_processing
```

To update an existing environment instead:

```bash
conda env update -n lidar_processing -f requirements/environment.yml
```

Notes:
- PDAL (with `libpdal-e57`) handles E57 reading, ICP registration, and the
  classification filters (SMRF, statistical outlier, HAG).
- `octomap-python` is pip-only, but ships prebuilt manylinux wheels that bundle
  the OctoMap C++ library, so no compiler or conda `octomap` package is needed.
- `laspy` + `lazrs-python` read and write `.laz` files with extra dimensions.
