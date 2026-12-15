"""Stage 1: per-scan-position processing.

A single E57 can contain multiple scan positions; this module enumerates them
with pye57 (never assume a count), auto-assigns a UID per scan position, and
for each scan: voxel-downsamples, builds the OctoMap occlusion grid from the
scanner pose, and saves the voxel grid plus the downsampled cloud.

Run as a script over one E57 (all scan positions are processed):

    python stage1_scan.py <input.e57> --out-dir <dir>
        [--pc-resolution 0.01] [--occ-voxel-size 0.10] [--uid-prefix <prefix>]

Writes per scan: {uid}_downsampled.laz, {uid}_voxel_grid.npz, {uid}_summary.json,
plus one <e57>_summary.json listing every scan position and its UID.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DEFAULT_PC_RESOLUTION = 0.01
DEFAULT_OCC_VOXEL_SIZE = 0.10

# pye57 read_scan_raw field -> output extra dim name
RAW_FIELD_MAP = {
    "intensity": "Intensity",
    "colorRed": "Red",
    "colorGreen": "Green",
    "colorBlue": "Blue",
    "rowIndex": "RowIndex",
    "columnIndex": "ColumnIndex",
}


def grid_normals(local_xyz: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Per-point surface normals from the scan's structured row/column grid.

    For each point, tangents are the differences to the neighboring grid points
    in the row and column directions; the normal is their cross product,
    oriented toward the scanner (the local-frame origin). Points without both
    neighbors get NaN. local_xyz must be in the scan's local Cartesian frame.
    """
    n = len(local_xyz)
    normals = np.full((n, 3), np.nan)
    ncols = int(col.max()) + 1
    keys = row.astype(np.int64) * ncols + col.astype(np.int64)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]

    def neighbor(delta: int) -> np.ndarray:
        """Index of the grid neighbor at key+delta, or -1 if absent."""
        pos = np.searchsorted(sorted_keys, keys + delta)
        pos_clipped = np.minimum(pos, n - 1)
        found = (pos < n) & (sorted_keys[pos_clipped] == keys + delta)
        return np.where(found, order[pos_clipped], -1)

    col_next = neighbor(1)
    col_prev = neighbor(-1)
    row_next = neighbor(ncols)
    row_prev = neighbor(-ncols)
    t_col = np.full((n, 3), np.nan)
    t_row = np.full((n, 3), np.nan)
    has_cn, has_cp = col_next >= 0, col_prev >= 0
    t_col[has_cn] = local_xyz[col_next[has_cn]] - local_xyz[has_cn]
    t_col[has_cp & ~has_cn] = local_xyz[has_cp & ~has_cn] - local_xyz[col_prev[has_cp & ~has_cn]]
    has_rn, has_rp = row_next >= 0, row_prev >= 0
    t_row[has_rn] = local_xyz[row_next[has_rn]] - local_xyz[has_rn]
    t_row[has_rp & ~has_rn] = local_xyz[has_rp & ~has_rn] - local_xyz[row_prev[has_rp & ~has_rn]]

    both = ~np.isnan(t_col[:, 0]) & ~np.isnan(t_row[:, 0])
    nrm = np.cross(t_col[both], t_row[both])
    length = np.linalg.norm(nrm, axis=1)
    ok = length > 0
    nrm[ok] /= length[ok, None]
    # orient toward the scanner (local origin): normal should oppose the
    # point's direction from the scanner
    flip = np.einsum("ij,ij->i", nrm, local_xyz[both]) > 0
    nrm[flip] *= -1
    normals[both] = nrm
    return normals


def read_e57_scans(path: str | Path, uid_prefix: str | None = None) -> list[dict]:
    """Read every scan position in an E57 with pye57.

    Returns a list of {"index", "uid", "position", "xyz", "normals", "extra"}
    dicts. The UID is auto-assigned as <uid_prefix>_scan_<index:03d>; position
    is the scanner pose translation (the true sensor origin). Points and
    normals are in global coordinates (scan pose applied).
    """
    import pye57

    e57 = pye57.E57(str(path))
    headers = pye57.ScanHeader.from_data3d(e57.data3d)
    prefix = uid_prefix or Path(path).stem
    scans = []
    for i in range(e57.scan_count):
        raw = e57.read_scan_raw(i)
        valid = np.asarray(raw["cartesianInvalidState"]) == 0
        # pye57 returns points in the scan's local Cartesian frame; apply the
        # scan pose (rotation + translation) to get global coordinates.
        rotation = np.asarray(headers[i].rotation_matrix, dtype=np.float64)
        translation = np.asarray(headers[i].translation, dtype=np.float64)
        local = np.column_stack(
            [np.asarray(raw[k], dtype=np.float64)[valid] for k in ("cartesianX", "cartesianY", "cartesianZ")]
        )
        normals_local = grid_normals(local, np.asarray(raw["rowIndex"])[valid], np.asarray(raw["columnIndex"])[valid])
        xyz = (rotation @ local.T).T + translation
        normals = (rotation @ normals_local.T).T
        extra = {name: np.asarray(raw[field])[valid] for field, name in RAW_FIELD_MAP.items()}
        scans.append({
            "index": i,
            "uid": f"{prefix}_scan_{i:03d}",
            "position": translation,
            "xyz": xyz,
            "normals": normals,
            "extra": extra,
        })
    e57.close()
    return scans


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

    header = laspy.LasHeader(point_format=3, version="1.4")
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
    scan: dict,
    out_dir: str | Path,
    pc_resolution: float = DEFAULT_PC_RESOLUTION,
    occ_voxel_size: float = DEFAULT_OCC_VOXEL_SIZE,
) -> dict:
    """Run the per-scan pipeline for one scan-position dict from read_e57_scans
    and write outputs to out_dir. Returns a summary dict."""
    uid = scan["uid"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xyz = scan["xyz"]

    print(f"[{uid}] voxel downsample {len(xyz)} pts at {pc_resolution} m", file=sys.stderr)
    xyz_ds, keep = voxel_downsample(xyz, pc_resolution)
    extra_ds = {name: values[keep] for name, values in scan["extra"].items()}
    normals = scan["normals"][keep]
    extra_ds["NormalX"] = normals[:, 0]
    extra_ds["NormalY"] = normals[:, 1]
    extra_ds["NormalZ"] = normals[:, 2]
    save_laz(out_dir / f"{uid}_downsampled.laz", xyz_ds, extra_ds)

    print(f"[{uid}] occlusion grid at {occ_voxel_size} m voxels", file=sys.stderr)
    xyz_occ, _ = voxel_downsample(xyz, occ_voxel_size)
    occupied, empty = occlusion_grid(xyz_occ, occ_voxel_size, sensor_origin=scan["position"])
    bbox_min = np.floor(xyz_ds.min(axis=0) / occ_voxel_size) * occ_voxel_size
    bbox_max = np.ceil(xyz_ds.max(axis=0) / occ_voxel_size) * occ_voxel_size
    save_voxel_grid(
        out_dir / f"{uid}_voxel_grid.npz", occupied, empty, occ_voxel_size, bbox_min, bbox_max
    )

    summary = {
        "uid": uid,
        "scan_index": scan["index"],
        "position": scan["position"].tolist(),
        "n_points": int(len(xyz)),
        "n_downsampled": int(len(xyz_ds)),
        "n_occupied_voxels": int(len(occupied)),
        "n_empty_voxels": int(len(empty)),
        "n_with_normals": int(np.isfinite(normals[:, 0]).sum()),
        "pc_resolution": pc_resolution,
        "occ_voxel_size": occ_voxel_size,
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
    }
    (out_dir / f"{uid}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def process_e57(
    e57_path: str | Path,
    out_dir: str | Path,
    pc_resolution: float = DEFAULT_PC_RESOLUTION,
    occ_voxel_size: float = DEFAULT_OCC_VOXEL_SIZE,
    uid_prefix: str | None = None,
) -> dict:
    """Process every scan position in an E57. The input file is only read."""
    print(f"reading scan positions from {e57_path}", file=sys.stderr)
    scans = read_e57_scans(e57_path, uid_prefix=uid_prefix)
    print(f"found {len(scans)} scan position(s)", file=sys.stderr)
    summaries = [
        process_scan(scan, out_dir, pc_resolution=pc_resolution, occ_voxel_size=occ_voxel_size)
        for scan in scans
    ]
    e57_summary = {
        "input": str(e57_path),
        "n_scan_positions": len(scans),
        "scans": summaries,
        "pc_resolution": pc_resolution,
        "occ_voxel_size": occ_voxel_size,
    }
    (Path(out_dir) / f"{Path(e57_path).stem}_summary.json").write_text(
        json.dumps(e57_summary, indent=2) + "\n"
    )
    return e57_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e57_path", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pc-resolution", type=float, default=DEFAULT_PC_RESOLUTION)
    parser.add_argument("--occ-voxel-size", type=float, default=DEFAULT_OCC_VOXEL_SIZE)
    parser.add_argument("--uid-prefix", default=None)
    args = parser.parse_args(argv)
    summary = process_e57(
        args.e57_path,
        args.out_dir,
        pc_resolution=args.pc_resolution,
        occ_voxel_size=args.occ_voxel_size,
        uid_prefix=args.uid_prefix,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "scans"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
