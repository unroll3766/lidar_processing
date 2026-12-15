"""Per-scan-position processing: UID assignment, voxel downsampling, and the
OctoMap occlusion grid (occupied / empty / unknown voxels).

Run as a module to process one E57 scan:

    python -m lidar_processing.scan <e57_path> --out-dir <dir> [--uid <uid>]
        [--pc-resolution 0.01] [--occ-voxel-size 0.10]
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

import numpy as np

DEFAULT_PC_RESOLUTION = 0.01
DEFAULT_OCC_VOXEL_SIZE = 0.10


def assign_uid(uid: str | None = None) -> str:
    """Return the given UID, or generate a new UUID4 hex string."""
    return uid if uid else uuid.uuid4().hex


def read_e57(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read an E57 file with PDAL.

    Returns (xyz, extra_dims): xyz is an (N, 3) float64 array and extra_dims
    maps every non-coordinate E57 dimension name to its (N,) array.
    """
    import pdal

    pipeline = pdal.Reader.e57(filename=str(path)).pipeline()
    pipeline.execute()
    points = pipeline.arrays[0]
    xyz = np.column_stack([points["X"], points["Y"], points["Z"]]).astype(np.float64)
    extra = {
        name: np.asarray(points[name])
        for name in points.dtype.names
        if name not in ("X", "Y", "Z")
    }
    return xyz, extra


def voxel_downsample(
    xyz: np.ndarray, resolution: float = DEFAULT_PC_RESOLUTION
) -> tuple[np.ndarray, np.ndarray]:
    """Keep one point per voxel (the first point in each voxel).

    Returns (downsampled_xyz, keep_indices) so callers can subset any
    per-point arrays with the same indices.
    """
    voxels = np.floor(xyz / resolution).astype(np.int64)
    rel = voxels - voxels.min(axis=0)
    shape = rel.max(axis=0) + 1
    if int(np.prod(shape)) >= 2**62:
        raise ValueError(
            f"voxel grid too large for int64 keys: shape {shape.tolist()} at resolution {resolution}"
        )
    keys = rel[:, 0] + rel[:, 1] * shape[0] + rel[:, 2] * shape[0] * shape[1]
    _, keep = np.unique(keys, return_index=True)
    keep = np.sort(keep)
    return xyz[keep], keep


def occlusion_grid(
    xyz: np.ndarray,
    voxel_size: float = DEFAULT_OCC_VOXEL_SIZE,
    sensor_origin: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Raycast an OctoMap occupancy grid from the sensor origin.

    Returns (occupied, empty), the (M, 3) voxel-center arrays of leaf voxels
    classified occupied and free, in the original coordinate frame. Voxels never
    observed (the unknown class) are the complement of occupied+empty within
    the grid bounding box. If sensor_origin is None, the cloud centroid is used.

    OctoMap keys are 16-bit per axis, so large UTM coordinates overflow; the
    cloud is shifted by a voxel-aligned offset before insertion and voxel
    centers are shifted back, which also keeps grids alignable across scans.
    """
    import octomap

    offset = np.floor(xyz.min(axis=0) / voxel_size) * voxel_size
    if sensor_origin is None:
        sensor_origin = xyz.mean(axis=0)
    tree = octomap.OcTree(voxel_size)
    tree.insertPointCloud(
        np.ascontiguousarray(xyz - offset, dtype=np.float64),
        np.asarray(sensor_origin - offset, dtype=np.float64),
    )
    occupied: list[np.ndarray] = []
    empty: list[np.ndarray] = []
    for leaf in tree.begin_leafs():
        coord = leaf.getCoordinate() + offset
        (occupied if tree.isNodeOccupied(leaf) else empty).append(coord)
    return np.asarray(occupied), np.asarray(empty)


def save_voxel_grid(
    path: str | Path,
    occupied: np.ndarray,
    empty: np.ndarray,
    voxel_size: float,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> None:
    """Save the voxel grid as an npz: occupied and empty voxel centers plus the
    grid bounding box. Unknown voxels are the bbox complement of occupied+empty."""
    np.savez(
        path,
        occupied=occupied,
        empty=empty,
        voxel_size=np.float64(voxel_size),
        bbox_min=bbox_min,
        bbox_max=bbox_max,
    )


def save_laz(
    path: str | Path,
    xyz: np.ndarray,
    extra_dims: dict[str, np.ndarray],
    classification: np.ndarray | None = None,
) -> None:
    """Write a cloud to .laz, preserving extra dimensions and optionally the
    LAS classification."""
    import laspy

    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = xyz.min(axis=0)
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if classification is not None:
        las.classification = classification
    for name, values in extra_dims.items():
        las.add_extra_dim(laspy.ExtraBytesParams(name=name, type=np.dtype(values.dtype).name))
        setattr(las, name, values)
    las.write(str(path))


def process_scan(
    e57_path: str | Path,
    out_dir: str | Path,
    uid: str | None = None,
    pc_resolution: float = DEFAULT_PC_RESOLUTION,
    occ_voxel_size: float = DEFAULT_OCC_VOXEL_SIZE,
    sensor_origin: np.ndarray | None = None,
) -> dict:
    """Run the full per-scan-position pipeline for one E57 scan and write
    outputs to out_dir. Returns a summary dict. The input file is only read."""
    uid = assign_uid(uid)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{uid}] reading {e57_path}", file=sys.stderr)
    xyz, extra = read_e57(e57_path)

    print(f"[{uid}] voxel downsample {len(xyz)} pts at {pc_resolution} m", file=sys.stderr)
    xyz_ds, keep = voxel_downsample(xyz, pc_resolution)
    extra_ds = {name: values[keep] for name, values in extra.items()}
    save_laz(out_dir / f"{uid}_downsampled.laz", xyz_ds, extra_ds)

    print(f"[{uid}] occlusion grid at {occ_voxel_size} m voxels", file=sys.stderr)
    xyz_occ, _ = voxel_downsample(xyz, occ_voxel_size)
    occupied, empty = occlusion_grid(xyz_occ, occ_voxel_size, sensor_origin)
    bbox_min = np.floor(xyz_ds.min(axis=0) / occ_voxel_size) * occ_voxel_size
    bbox_max = np.ceil(xyz_ds.max(axis=0) / occ_voxel_size) * occ_voxel_size
    save_voxel_grid(
        out_dir / f"{uid}_voxel_grid.npz", occupied, empty, occ_voxel_size, bbox_min, bbox_max
    )

    summary = {
        "uid": uid,
        "input": str(e57_path),
        "n_points": int(len(xyz)),
        "n_downsampled": int(len(xyz_ds)),
        "n_occupied_voxels": int(len(occupied)),
        "n_empty_voxels": int(len(empty)),
        "pc_resolution": pc_resolution,
        "occ_voxel_size": occ_voxel_size,
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
    }
    (out_dir / f"{uid}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e57_path", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--uid", default=None)
    parser.add_argument("--pc-resolution", type=float, default=DEFAULT_PC_RESOLUTION)
    parser.add_argument("--occ-voxel-size", type=float, default=DEFAULT_OCC_VOXEL_SIZE)
    args = parser.parse_args(argv)
    summary = process_scan(
        args.e57_path,
        args.out_dir,
        uid=args.uid,
        pc_resolution=args.pc_resolution,
        occ_voxel_size=args.occ_voxel_size,
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
