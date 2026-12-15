"""Multiple plot registration (checklist section 3).

All plots are cropped to a user-specified shape/size around their plot center
(default: 30 m x 30 m rectangle, or 15 m radius circle). Anchor = oldest plot;
target = oldest unregistered plot. Each target is registered to the anchor with
ICP (translation + rotation; internally a translation-only coarse step followed
by PDAL full ICP, since unconstrained ICP diverges on this data with rotation).
Matrices are saved as ``plot_{target_uid}_{target_year}_{anchor_year}_registration.npy``.
The registered target becomes the new anchor. Finally each plot's chained
registration is applied to its full point cloud.

Run as a module over a plots manifest JSON:

    python -m lidar_processing.plots --manifest plots.json --out-dir <dir>
        [--shape rectangle|circle] [--size 30 | 15] [--icp-resolution 0.5]

Manifest format:
    [{"uid": "...", "year": 2020, "path": "plot.laz", "center": [x, y, z]}, ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from lidar_processing.registration import (
    apply_transform,
    icp_transform,
    icp_translation_only,
    read_laz_xyz,
)
from lidar_processing.scan import save_laz, voxel_downsample

DEFAULT_SHAPE = "rectangle"
DEFAULT_SIZE = 30.0  # rectangle: length/width in m; circle: radius in m


def crop_plot(xyz: np.ndarray, center: np.ndarray, shape: str = DEFAULT_SHAPE, size: float = DEFAULT_SIZE) -> np.ndarray:
    """Boolean mask of points within the crop shape around center (2D, x/y).

    rectangle: size is the side length of the square; circle: size is the radius.
    """
    d = xyz[:, :2] - np.asarray(center)[:2]
    if shape == "circle":
        return np.hypot(d[:, 0], d[:, 1]) <= size
    if shape == "rectangle":
        return (np.abs(d[:, 0]) <= size / 2) & (np.abs(d[:, 1]) <= size / 2)
    raise ValueError(f"unknown shape {shape!r}, expected 'rectangle' or 'circle'")


def register_plots(
    plots: list[dict],
    out_dir: str | Path,
    shape: str = DEFAULT_SHAPE,
    size: float = DEFAULT_SIZE,
    icp_resolution: float = 0.5,
) -> dict:
    """Chain-register plots oldest-first. plots entries need uid, year, xyz,
    extra, center. Writes registration matrices and registered full clouds."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    plots = sorted(plots, key=lambda p: p["year"])

    anchor = plots[0]
    anchor_uid, anchor_year = anchor["uid"], anchor["year"]
    print(f"anchor plot: {anchor_uid} ({anchor_year})", file=sys.stderr)
    anchor_crop = anchor["xyz"][crop_plot(anchor["xyz"], anchor["center"], shape, size)]
    anchor_icp, _ = voxel_downsample(anchor_crop, icp_resolution)

    # chain[uid] maps the plot's original frame into the anchor (oldest) frame
    chain: dict[str, np.ndarray] = {anchor_uid: np.eye(4)}
    current_anchor_uid, current_anchor_year = anchor_uid, anchor_year
    current_icp = anchor_icp

    for target in plots[1:]:
        uid, year = target["uid"], target["year"]
        print(f"target plot: {uid} ({year}) vs anchor {current_anchor_uid} ({current_anchor_year})", file=sys.stderr)
        crop = target["xyz"][crop_plot(target["xyz"], target["center"], shape, size)]
        target_icp, _ = voxel_downsample(crop, icp_resolution)
        coarse = icp_translation_only(current_icp, target_icp, rng=rng)
        fine_step = icp_transform(current_icp, apply_transform(crop, coarse), max_iter=50)
        reg = fine_step @ coarse
        np.save(out_dir / f"plot_{uid}_{year}_{current_anchor_year}_registration.npy", reg)
        chain[uid] = chain[current_anchor_uid] @ reg
        current_anchor_uid, current_anchor_year = uid, year
        current_icp, _ = voxel_downsample(apply_transform(crop, reg), icp_resolution)

    for plot in plots:
        moved = apply_transform(plot["xyz"], chain[plot["uid"]])
        save_laz(out_dir / f"{plot['uid']}_registered.laz", moved, plot["extra"])

    summary = {
        "anchor_plot": anchor_uid,
        "registrations": {uid: m.tolist() for uid, m in chain.items() if uid != anchor_uid},
        "shape": shape,
        "size": size,
        "icp_resolution": icp_resolution,
    }
    (out_dir / "plot_registration_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shape", choices=["rectangle", "circle"], default=DEFAULT_SHAPE)
    parser.add_argument("--size", type=float, default=DEFAULT_SIZE)
    parser.add_argument("--icp-resolution", type=float, default=0.5)
    args = parser.parse_args(argv)

    plots = []
    for entry in json.loads(args.manifest.read_text()):
        xyz, extra = read_laz_xyz(entry["path"])
        plots.append({
            "uid": entry["uid"],
            "year": int(entry["year"]),
            "xyz": xyz,
            "extra": extra,
            "center": np.asarray(entry["center"], dtype=np.float64),
        })
    summary = register_plots(plots, args.out_dir, args.shape, args.size, args.icp_resolution)
    print(json.dumps({k: v for k, v in summary.items() if k != "registrations"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
