"""Scan-scan registration (checklist section 2).

Anchor = scan closest to the average of all scan positions. Targets are chosen
by comparing occlusion voxel grids aligned to a shared grid (highest occupied
agreement, then empty agreement, then lowest unknown proportion, then random).
Each target gets a coarse translation-only ICP and a fine ICP whose matrix
incorporates the coarse translation. Matrices are saved as
``{target_uid}_coarse_registration.npy`` / ``{target_uid}_fine_registration.npy``.
Finally the fine matrices are applied to the original scans, which are merged,
downsampled, and written to .laz with all extra dims.

Run as a module over a directory of per-scan outputs from
``lidar_processing.scan`` (``{uid}_downsampled.laz``, ``{uid}_voxel_grid.npz``):

    python -m lidar_processing.registration --scans-dir <dir> --out-dir <dir>
        [--pc-resolution 0.01] [--occ-voxel-size 0.10] [--shared-voxel 0.10]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

DEFAULT_PC_RESOLUTION = 0.01
DEFAULT_OCC_VOXEL_SIZE = 0.10
DEFAULT_SHARED_VOXEL = 0.10


def load_voxel_grid(path: str | Path) -> dict[str, np.ndarray]:
    """Load a voxel grid npz saved by lidar_processing.scan."""
    with np.load(path) as grid:
        return {key: grid[key] for key in grid.files}


def shared_grid_origin(bboxes: list[tuple[np.ndarray, np.ndarray]], voxel_size: float) -> np.ndarray:
    """Voxel-aligned origin covering all grid bounding boxes, so grids from
    different scans align voxel-for-voxel on the shared grid."""
    mins = np.min([bbox_min for bbox_min, _ in bboxes], axis=0)
    return np.floor(mins / voxel_size) * voxel_size


def shared_grid_bbox(bboxes: list[tuple[np.ndarray, np.ndarray]], voxel_size: float) -> np.ndarray:
    """Max corner (voxel-aligned, world coords) of the shared grid."""
    maxs = np.max([bbox_max for _, bbox_max in bboxes], axis=0)
    return np.ceil(maxs / voxel_size) * voxel_size


def _voxel_keys(centers: np.ndarray, origin: np.ndarray, voxel_size: float, dims: np.ndarray) -> np.ndarray:
    """Linearized voxel indices on the shared grid. Must use absolute indices
    (relative to the shared origin), never per-grid minima, so the same world
    voxel gets the same key in every grid."""
    if int(np.prod(dims)) >= 2**62:
        raise ValueError(f"shared voxel grid too large for int64 keys: dims {dims.tolist()}")
    voxels = np.floor((centers - origin) / voxel_size).astype(np.int64)
    return voxels[:, 0] + voxels[:, 1] * dims[0] + voxels[:, 2] * dims[0] * dims[1]


def compare_grids(
    anchor: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    origin: np.ndarray,
    voxel_size: float,
    bbox_max: np.ndarray,
) -> dict[str, float]:
    """Agreement scores between two voxel grids on the shared grid.

    Returns occupied_agreement (voxels occupied in both), empty_agreement
    (empty in both), and unknown_proportion (unknown voxels / all voxels in
    the shared bounding box).
    """
    dims = np.ceil((bbox_max - origin) / voxel_size).astype(np.int64)
    anchor_keys = {
        "occupied": set(_voxel_keys(anchor["occupied"], origin, voxel_size, dims).tolist()),
        "empty": set(_voxel_keys(anchor["empty"], origin, voxel_size, dims).tolist()),
    }
    target_keys = {
        "occupied": set(_voxel_keys(target["occupied"], origin, voxel_size, dims).tolist()),
        "empty": set(_voxel_keys(target["empty"], origin, voxel_size, dims).tolist()),
    }
    total_voxels = int(np.prod(dims))
    observed = len(anchor_keys["occupied"] | anchor_keys["empty"] | target_keys["occupied"] | target_keys["empty"])
    return {
        "occupied_agreement": float(len(anchor_keys["occupied"] & target_keys["occupied"])),
        "empty_agreement": float(len(anchor_keys["empty"] & target_keys["empty"])),
        "unknown_proportion": (total_voxels - observed) / total_voxels,
    }


def select_target(
    anchor: dict[str, np.ndarray],
    candidates: dict[str, dict[str, np.ndarray]],
    origin: np.ndarray,
    voxel_size: float,
    bbox_max: np.ndarray,
    rng: np.random.Generator | None = None,
) -> str:
    """Pick the candidate UID per the checklist criteria, in order: highest
    occupied agreement, highest empty agreement, lowest unknown proportion,
    random among remaining ties."""
    rng = rng or np.random.default_rng()
    scored = {
        uid: compare_grids(anchor, grid, origin, voxel_size, bbox_max)
        for uid, grid in candidates.items()
    }
    best = sorted(
        scored,
        key=lambda uid: (
            -scored[uid]["occupied_agreement"],
            -scored[uid]["empty_agreement"],
            scored[uid]["unknown_proportion"],
        ),
    )
    top = scored[best[0]]
    tied = [
        uid
        for uid in scored
        if scored[uid]["occupied_agreement"] == top["occupied_agreement"]
        and scored[uid]["empty_agreement"] == top["empty_agreement"]
        and scored[uid]["unknown_proportion"] == top["unknown_proportion"]
    ]
    return tied[int(rng.integers(len(tied)))]


def _write_temp_laz(path: str, xyz: np.ndarray) -> None:
    import laspy

    header = laspy.LasHeader(point_format=0, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = xyz.min(axis=0)
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.write(path)


def icp_transform(
    anchor_xyz: np.ndarray,
    target_xyz: np.ndarray,
    max_iter: int = 100,
) -> np.ndarray:
    """Register target to anchor with PDAL filters.icp; returns the 4x4 matrix
    that maps target points into the anchor frame (world coordinates).

    Both clouds are shifted by the anchor centroid before ICP because large
    UTM coordinates make PDAL's ICP diverge, and the resulting matrix is
    converted back to the world frame.
    """
    import pdal

    center = anchor_xyz.mean(axis=0)
    with tempfile.TemporaryDirectory() as tmp:
        anchor_path = str(Path(tmp) / "anchor.laz")
        target_path = str(Path(tmp) / "target.laz")
        _write_temp_laz(anchor_path, anchor_xyz - center)
        _write_temp_laz(target_path, target_xyz - center)
        pipe = pdal.Pipeline(json.dumps([
            {"type": "readers.las", "filename": anchor_path},
            {"type": "readers.las", "filename": target_path},
            {"type": "filters.icp", "max_iter": max_iter},
        ]))
        pipe.execute()
        metadata = json.loads(pipe.metadata) if isinstance(pipe.metadata, str) else pipe.metadata
        local = np.array(
            [float(v) for v in metadata["metadata"]["filters.icp"]["transform"].split()],
            dtype=np.float64,
        ).reshape(4, 4)
    if not np.isfinite(local).all():
        raise RuntimeError("PDAL filters.icp returned a non-finite transform (diverged)")
    to_world = np.eye(4)
    to_world[:3, 3] = center
    return to_world @ local @ np.linalg.inv(to_world)


def _knn_matches(
    fixed: np.ndarray, moving: np.ndarray, max_dist: float
) -> tuple[np.ndarray, np.ndarray]:
    """Chunked brute-force nearest neighbors of moving in fixed, keeping
    matches closer than max_dist. Returns (indices_into_fixed, keep_mask)."""
    idx = np.empty(len(moving), dtype=np.int64)
    for i in range(0, len(moving), 2000):
        d2 = ((moving[i : i + 2000, None, :] - fixed[None, :, :]) ** 2).sum(-1)
        idx[i : i + 2000] = d2.argmin(axis=1)
    dist = np.sqrt(((moving - fixed[idx]) ** 2).sum(-1))
    return idx, dist < max_dist


def icp_translation_only(
    fixed: np.ndarray,
    moving: np.ndarray,
    max_iter: int = 30,
    max_dist: float = 5.0,
    subsample: int = 6000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Coarse ICP constrained to translation only.

    PDAL's filters.icp always estimates rotation too, and on sparse vegetated
    clouds its unconstrained iteration diverges when rotation is present, so
    the translation-only coarse step is done here: iterate nearest-neighbor
    matching and update only the translation. Returns a 4x4 matrix mapping
    moving into fixed.
    """
    rng = rng or np.random.default_rng(0)
    if len(fixed) > subsample:
        fixed = fixed[rng.choice(len(fixed), subsample, replace=False)]
    if len(moving) > subsample:
        moving = moving[rng.choice(len(moving), subsample, replace=False)]
    t = np.zeros(3)
    for _ in range(max_iter):
        idx, keep = _knn_matches(fixed, moving + t, max_dist)
        if not keep.any():
            break
        delta = (fixed[idx[keep]] - (moving + t)[keep]).mean(axis=0)
        t += delta
        if np.linalg.norm(delta) < 1e-4:
            break
    matrix = np.eye(4)
    matrix[:3, 3] = t
    return matrix


def apply_transform(xyz: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to an (N, 3) array."""
    return (matrix[:3, :3] @ xyz.T).T + matrix[:3, 3]


def read_laz_xyz(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read a .laz; returns (xyz, extra_dims) like scan.read_e57."""
    import laspy

    las = laspy.read(str(path))
    xyz = np.column_stack([las.x, las.y, las.z]).astype(np.float64)
    extra = {
        name: np.asarray(getattr(las, name))
        for name in las.point_format.extra_dimension_names
    }
    return xyz, extra


def register_scans(
    scans: dict[str, dict],
    out_dir: str | Path,
    pc_resolution: float = DEFAULT_PC_RESOLUTION,
    occ_voxel_size: float = DEFAULT_OCC_VOXEL_SIZE,
    shared_voxel: float = DEFAULT_SHARED_VOXEL,
    icp_resolution: float = 0.5,
) -> dict:
    """Run the full scan-scan registration over scans.

    scans maps uid -> {"xyz": (N,3) original points, "extra": {name: (N,)},
    "grid": voxel grid dict, "position": (3,) scan position}.
    Writes registration matrices, merged outputs, and a summary JSON.
    """
    from lidar_processing.scan import occlusion_grid, save_laz, voxel_downsample

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    positions = {uid: s["position"] for uid, s in scans.items()}
    mean_position = np.mean(list(positions.values()), axis=0)
    anchor_uid = min(positions, key=lambda uid: float(np.linalg.norm(positions[uid] - mean_position)))
    print(f"anchor scan: {anchor_uid}", file=sys.stderr)

    bboxes = [(s["grid"]["bbox_min"], s["grid"]["bbox_max"]) for s in scans.values()]
    origin = shared_grid_origin(bboxes, shared_voxel)
    bbox_max = shared_grid_bbox(bboxes, shared_voxel)

    anchor = dict(scans[anchor_uid])
    registrations: dict[str, dict[str, np.ndarray]] = {}
    remaining = {uid: s for uid, s in scans.items() if uid != anchor_uid}

    while remaining:
        target_uid = select_target(anchor["grid"], {u: s["grid"] for u, s in remaining.items()}, origin, shared_voxel, bbox_max, rng)
        print(f"target scan: {target_uid}", file=sys.stderr)
        target = remaining.pop(target_uid)

        anchor_icp, _ = voxel_downsample(anchor["xyz"], icp_resolution)
        target_icp, _ = voxel_downsample(target["xyz"], icp_resolution)
        coarse = icp_translation_only(anchor_icp, target_icp, rng=rng)
        target_coarse = apply_transform(target["xyz"], coarse)
        target_coarse_icp, _ = voxel_downsample(target_coarse, icp_resolution)
        fine_step = icp_transform(anchor_icp, target_coarse_icp)
        fine = fine_step @ coarse
        np.save(out_dir / f"{target_uid}_coarse_registration.npy", coarse)
        np.save(out_dir / f"{target_uid}_fine_registration.npy", fine)
        registrations[target_uid] = {"coarse": coarse, "fine": fine}

        merged = np.vstack([anchor["xyz"], apply_transform(target["xyz"], fine)])
        xyz_ds, _ = voxel_downsample(merged, pc_resolution)
        occupied, empty = occlusion_grid(xyz_ds, occ_voxel_size)
        anchor = {
            "xyz": merged,
            "grid": {
                "occupied": occupied,
                "empty": empty,
                "voxel_size": np.float64(occ_voxel_size),
                "bbox_min": np.floor(merged.min(axis=0) / occ_voxel_size) * occ_voxel_size,
                "bbox_max": np.ceil(merged.max(axis=0) / occ_voxel_size) * occ_voxel_size,
            },
        }

    merged_xyz: list[np.ndarray] = []
    merged_extra: dict[str, list[np.ndarray]] = {}
    for uid, scan in scans.items():
        matrix = np.eye(4) if uid == anchor_uid else registrations[uid]["fine"]
        moved = apply_transform(scan["xyz"], matrix)
        merged_xyz.append(moved)
        for name, values in scan["extra"].items():
            merged_extra.setdefault(name, []).append(values)
    all_xyz = np.vstack(merged_xyz)
    all_extra = {name: np.concatenate(parts) for name, parts in merged_extra.items()}
    final_xyz, keep = voxel_downsample(all_xyz, pc_resolution)
    save_laz(out_dir / "merged_scans.laz", final_xyz, {name: v[keep] for name, v in all_extra.items()})

    summary = {
        "anchor_uid": anchor_uid,
        "registrations": {
            uid: {"coarse": m["coarse"].tolist(), "fine": m["fine"].tolist()}
            for uid, m in registrations.items()
        },
        "n_scans": len(scans),
        "n_merged_points": int(len(final_xyz)),
        "pc_resolution": pc_resolution,
        "occ_voxel_size": occ_voxel_size,
        "shared_voxel": shared_voxel,
    }
    (out_dir / "registration_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scans-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pc-resolution", type=float, default=DEFAULT_PC_RESOLUTION)
    parser.add_argument("--occ-voxel-size", type=float, default=DEFAULT_OCC_VOXEL_SIZE)
    parser.add_argument("--shared-voxel", type=float, default=DEFAULT_SHARED_VOXEL)
    parser.add_argument("--icp-resolution", type=float, default=0.5,
                        help="voxel resolution of the clouds fed to ICP")
    args = parser.parse_args(argv)

    scans: dict[str, dict] = {}
    for laz_path in sorted(args.scans_dir.glob("*_downsampled.laz")):
        uid = laz_path.name.removesuffix("_downsampled.laz")
        xyz, extra = read_laz_xyz(laz_path)
        grid = load_voxel_grid(args.scans_dir / f"{uid}_voxel_grid.npz")
        summary_path = args.scans_dir / f"{uid}_summary.json"
        if summary_path.exists():
            position = np.asarray(json.loads(summary_path.read_text())["position"], dtype=np.float64)
        else:
            position = xyz.mean(axis=0)
        scans[uid] = {"xyz": xyz, "extra": extra, "grid": grid, "position": position}
    if not scans:
        print(f"no *_downsampled.laz found in {args.scans_dir}", file=sys.stderr)
        return 1
    summary = register_scans(
        scans, args.out_dir,
        pc_resolution=args.pc_resolution,
        occ_voxel_size=args.occ_voxel_size,
        shared_voxel=args.shared_voxel,
        icp_resolution=args.icp_resolution,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "registrations"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
