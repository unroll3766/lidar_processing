"""ALS registration (checklist section 4).

For plots coincident with ALS, the TLS with the closest temporal match is
picked (tie -> later TLS). ALS is the target, TLS is the anchor. ICP gives a
matrix mapping ALS into the TLS frame; the INVERTED matrices are saved as
``{tls_uid}_{als_uid}_coarse_registration.npy`` (translation only) and
``{tls_uid}_{als_uid}_fine_registration.npy`` (translation + rotation,
incorporating the coarse translation). The inverted fine matrix is then
applied to all registered TLS plots, moving them into the ALS frame.

Run as a module:

    python -m lidar_processing.als --als als.laz --als-uid ALS1 --als-date 2021-06-01 \
        --tls-manifest tls.json --out-dir <dir> [--icp-resolution 0.5]

tls.json: [{"uid": "...", "date": "YYYY-MM-DD", "path": "tls.laz"}, ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

from lidar_processing.registration import (
    apply_transform,
    icp_transform,
    icp_translation_only,
    read_laz_xyz,
)
from lidar_processing.scan import save_laz, voxel_downsample


def closest_tls(tls_entries: list[dict], als_date: date) -> dict:
    """TLS entry with the closest date to als_date; ties resolve to the later TLS."""
    def key(entry: dict) -> tuple:
        delta = abs((date.fromisoformat(entry["date"]) - als_date).days)
        # smaller delta first; on tie, later date first -> negate ordinal
        return (delta, -date.fromisoformat(entry["date"]).toordinal())

    return min(tls_entries, key=key)


def register_als(
    als_xyz: np.ndarray,
    tls_xyz: np.ndarray,
    tls_uid: str,
    als_uid: str,
    out_dir: str | Path,
    icp_resolution: float = 0.5,
) -> dict:
    """Register ALS (target) to TLS (anchor) and save the inverted matrices.

    Returns a summary dict with both saved matrices (inverted, i.e. mapping
    TLS-frame coordinates into the ALS frame).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    tls_icp, _ = voxel_downsample(tls_xyz, icp_resolution)
    als_icp, _ = voxel_downsample(als_xyz, icp_resolution)

    coarse_als_to_tls = icp_translation_only(tls_icp, als_icp, rng=rng)
    als_coarse = apply_transform(als_xyz, coarse_als_to_tls)
    als_coarse_icp, _ = voxel_downsample(als_coarse, icp_resolution)
    fine_step = icp_transform(tls_icp, als_coarse_icp)
    fine_als_to_tls = fine_step @ coarse_als_to_tls

    coarse = np.linalg.inv(coarse_als_to_tls)
    fine = np.linalg.inv(fine_als_to_tls)
    np.save(out_dir / f"{tls_uid}_{als_uid}_coarse_registration.npy", coarse)
    np.save(out_dir / f"{tls_uid}_{als_uid}_fine_registration.npy", fine)

    summary = {
        "tls_uid": tls_uid,
        "als_uid": als_uid,
        "coarse_tls_to_als": coarse.tolist(),
        "fine_tls_to_als": fine.tolist(),
        "icp_resolution": icp_resolution,
    }
    (out_dir / f"{tls_uid}_{als_uid}_registration_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--als", type=Path, required=True, help="ALS point cloud (.laz)")
    parser.add_argument("--als-uid", required=True)
    parser.add_argument("--als-date", required=True, help="ISO date of the ALS acquisition")
    parser.add_argument("--tls-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--icp-resolution", type=float, default=0.5)
    parser.add_argument("--apply-to", type=Path, nargs="*", default=[],
                        help="registered TLS .laz files the inverted fine matrix is applied to")
    args = parser.parse_args(argv)

    entries = json.loads(args.tls_manifest.read_text())
    tls = closest_tls(entries, date.fromisoformat(args.als_date))
    print(f"closest TLS to {args.als_date}: {tls['uid']} ({tls['date']})", file=sys.stderr)
    als_xyz, _ = read_laz_xyz(args.als)
    tls_xyz, tls_extra = read_laz_xyz(tls["path"])

    summary = register_als(als_xyz, tls_xyz, tls["uid"], args.als_uid, args.out_dir, args.icp_resolution)
    fine = np.array(summary["fine_tls_to_als"])
    for path in args.apply_to:
        xyz, extra = read_laz_xyz(path)
        moved = apply_transform(xyz, fine)
        out_path = args.out_dir / f"{Path(path).stem}_als_registered.laz"
        save_laz(out_path, moved, extra)
        print(f"applied fine registration to {path} -> {out_path}", file=sys.stderr)

    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_to_als")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
