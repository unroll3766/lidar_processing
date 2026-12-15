"""Plot processing (checklist section 5).

Pipeline: statistical outlier filter -> SMRF ground filter -> HAG
(height above ground, nearest-neighbor over ground points) -> vegetation
classification from HAG -> save as .laz preserving all prior extra dims and
adding HeightAboveGround.

    python -m lidar_processing.plot_processing <in.laz> --out <out.laz>
        [--smrf-cell 1.0] [--outlier-mean-k 8] [--outlier-stddev 2.0]
        [--veg-threshold 2.0]

Vegetation assignment: SMRF ground points keep class 2; other points with
HAG >= veg_threshold get class 5 (high vegetation), the rest class 4 (medium
vegetation).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

LAS_GROUND = 2
LAS_VEGETATION_MEDIUM = 4
LAS_VEGETATION_HIGH = 5
HAG_DIM = "HeightAboveGround"


def run_pdal_filters(
    in_path: str | Path,
    smrf_cell: float = 1.0,
    outlier_mean_k: int = 8,
    outlier_stddev: float = 2.0,
) -> np.ndarray:
    """Apply outlier -> SMRF -> HAG via one PDAL pipeline.

    Returns the structured point array; HeightAboveGround is included as a
    dimension (writers.las would drop it, so no writer is used here).
    """
    import pdal

    pipe = pdal.Pipeline(json.dumps([
        {"type": "readers.las", "filename": str(in_path)},
        {"type": "filters.outlier", "method": "statistical",
         "mean_k": outlier_mean_k, "multiplier": outlier_stddev},
        {"type": "filters.smrf", "cell": smrf_cell},
        {"type": "filters.hag_nn"},
    ]))
    pipe.execute()
    return pipe.arrays[0]


def assign_vegetation(classification: np.ndarray, hag: np.ndarray, veg_threshold: float) -> np.ndarray:
    """Set vegetation classes from HAG: ground stays 2; HAG >= threshold -> 5,
    other non-ground -> 4."""
    result = classification.copy()
    non_ground = result != LAS_GROUND
    result[non_ground & (hag >= veg_threshold)] = LAS_VEGETATION_HIGH
    result[non_ground & (hag < veg_threshold)] = LAS_VEGETATION_MEDIUM
    return result


def process_plot(
    in_path: str | Path,
    out_path: str | Path,
    smrf_cell: float = 1.0,
    outlier_mean_k: int = 8,
    outlier_stddev: float = 2.0,
    veg_threshold: float = 2.0,
) -> dict:
    """Full section 5 pipeline. Returns a summary dict."""
    import laspy

    from lidar_processing.scan import save_laz

    points = run_pdal_filters(in_path, smrf_cell, outlier_mean_k, outlier_stddev)
    xyz = np.column_stack([points["X"], points["Y"], points["Z"]]).astype(np.float64)
    classification = np.asarray(points["Classification"])
    hag = np.asarray(points[HAG_DIM])
    extra = {
        name: np.asarray(points[name])
        for name in points.dtype.names
        if name not in ("X", "Y", "Z", "Classification")
    }
    # PDAL's LAS reader drops non-standard extra dims (e.g. E57 Omit); the
    # filters above only reclassify, never drop or reorder points, so carry
    # any missing input extra dims over by position.
    in_las = laspy.read(str(in_path))
    if len(in_las.x) == len(xyz):
        for name in in_las.point_format.extra_dimension_names:
            if name not in extra:
                extra[name] = np.asarray(getattr(in_las, name))
    else:
        print(
            f"warning: point count changed across PDAL filters "
            f"({len(in_las.x)} -> {len(xyz)}); dropped extra dims not carried over",
            file=sys.stderr,
        )
    classification = assign_vegetation(classification, hag, veg_threshold)
    save_laz(out_path, xyz, extra, classification=classification)

    n = len(xyz)
    cls = classification
    summary = {
        "input": str(in_path),
        "output": str(out_path),
        "n_points": int(n),
        "n_ground": int((cls == LAS_GROUND).sum()),
        "n_veg_medium": int((cls == LAS_VEGETATION_MEDIUM).sum()),
        "n_veg_high": int((cls == LAS_VEGETATION_HIGH).sum()),
        "extra_dims": sorted(extra.keys()),
        "hag_min": float(hag.min()),
        "hag_max": float(hag.max()),
        "smrf_cell": smrf_cell,
        "veg_threshold": veg_threshold,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smrf-cell", type=float, default=1.0)
    parser.add_argument("--outlier-mean-k", type=int, default=8)
    parser.add_argument("--outlier-stddev", type=float, default=2.0)
    parser.add_argument("--veg-threshold", type=float, default=2.0)
    args = parser.parse_args(argv)
    summary = process_plot(
        args.input, args.out,
        smrf_cell=args.smrf_cell,
        outlier_mean_k=args.outlier_mean_k,
        outlier_stddev=args.outlier_stddev,
        veg_threshold=args.veg_threshold,
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
