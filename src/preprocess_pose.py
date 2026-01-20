#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
from pathlib import Path
from typing import Tuple, Optional

import numpy as np


# COCO-17 indices (YOLOv8 pose uses COCO-17)
IDX_L_SHOULDER = 5
IDX_R_SHOULDER = 6
IDX_L_HIP = 11
IDX_R_HIP = 12

EPS = 1e-6


def moving_average_1d(x: np.ndarray, k: int) -> np.ndarray:
    """Simple moving average along time for a 1D array."""
    if k <= 1:
        return x
    k = int(k)
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(xp, kernel, mode="valid").astype(np.float32)


def smooth_pose(pose_xy: np.ndarray, k: int) -> np.ndarray:
    """pose_xy: [T, J, 2] smoothing along time for each joint and coord."""
    if k <= 1:
        return pose_xy
    T, J, C = pose_xy.shape
    out = pose_xy.copy()
    for j in range(J):
        for c in range(C):
            out[:, j, c] = moving_average_1d(out[:, j, c], k)
    return out


def interp_fill_1d(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    values: [T] float
    valid:  [T] bool
    Fill invalid positions with linear interpolation over time.
    If all invalid -> return zeros.
    """
    T = values.shape[0]
    if valid.sum() == 0:
        return np.zeros_like(values, dtype=np.float32)

    idx = np.arange(T)
    v = values.astype(np.float32).copy()

    # forward/backward fill ends by interpolation rule below
    v[~valid] = np.interp(idx[~valid], idx[valid], v[valid]).astype(np.float32)
    return v


def interp_fill_pose_xy(pose_xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    pose_xy: [T, J, 2]
    mask:    [T, J] 1=valid, 0=invalid
    Return pose_xy with invalid entries interpolated over time.
    """
    T, J, _ = pose_xy.shape
    out = pose_xy.astype(np.float32).copy()
    for j in range(J):
        valid = mask[:, j].astype(bool)
        out[:, j, 0] = interp_fill_1d(out[:, j, 0], valid)
        out[:, j, 1] = interp_fill_1d(out[:, j, 1], valid)
    return out


def compute_root_and_scale(
    xy: np.ndarray,
    conf: np.ndarray,
    conf_thr: float,
    prev_root: Optional[np.ndarray],
    prev_scale: Optional[float],
    min_scale: float
) -> Tuple[np.ndarray, float]:
    """
    xy:   [17, 2]
    conf: [17]
    root: hip midpoint (11,12) if possible else fallback
    scale: shoulder width (5,6) if possible else hip width (11,12) else prev or 1.0
    """
    # root
    lhip_ok = conf[IDX_L_HIP] >= conf_thr
    rhip_ok = conf[IDX_R_HIP] >= conf_thr

    if lhip_ok and rhip_ok:
        root = 0.5 * (xy[IDX_L_HIP] + xy[IDX_R_HIP])
    elif lhip_ok:
        root = xy[IDX_L_HIP].copy()
    elif rhip_ok:
        root = xy[IDX_R_HIP].copy()
    else:
        root = prev_root.copy() if prev_root is not None else np.zeros((2,), dtype=np.float32)

    # scale
    lsho_ok = conf[IDX_L_SHOULDER] >= conf_thr
    rsho_ok = conf[IDX_R_SHOULDER] >= conf_thr

    scale = None
    if lsho_ok and rsho_ok:
        scale = float(np.linalg.norm(xy[IDX_L_SHOULDER] - xy[IDX_R_SHOULDER]))
    elif lhip_ok and rhip_ok:
        scale = float(np.linalg.norm(xy[IDX_L_HIP] - xy[IDX_R_HIP]))

    if scale is None or not math.isfinite(scale) or scale < min_scale:
        if prev_scale is not None and math.isfinite(prev_scale) and prev_scale >= min_scale:
            scale = float(prev_scale)
        else:
            scale = float(min_scale)

    return root.astype(np.float32), float(scale)


def preprocess_one(
    pose_raw: np.ndarray,
    conf_thr: float = 0.2,
    min_scale: float = 30.0,
    smooth_k: int = 1,
    do_interp: bool = True
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    pose_raw: [T, 17, 3] (x,y,conf)
    Returns:
      pose_norm: [T, 17, 2]
      mask:      [T, 17] (uint8 0/1)
      meta:      dict diagnostic
    """
    assert pose_raw.ndim == 3 and pose_raw.shape[1] == 17 and pose_raw.shape[2] == 3, \
        f"Expected [T,17,3], got {pose_raw.shape}"

    T = pose_raw.shape[0]
    xy = pose_raw[:, :, :2].astype(np.float32)
    conf = pose_raw[:, :, 2].astype(np.float32)

    # valid mask by conf threshold
    mask = (conf >= conf_thr).astype(np.uint8)  # [T,17]

    # root/scale per frame
    roots = np.zeros((T, 2), dtype=np.float32)
    scales = np.zeros((T,), dtype=np.float32)

    prev_root = None
    prev_scale = None

    for t in range(T):
        root_t, scale_t = compute_root_and_scale(
            xy[t], conf[t], conf_thr, prev_root, prev_scale, min_scale
        )
        roots[t] = root_t
        scales[t] = scale_t
        prev_root = root_t
        prev_scale = scale_t

    # normalize
    pose_centered = xy - roots[:, None, :]                # [T,17,2]
    pose_norm = pose_centered / (scales[:, None, None] + EPS)

    # optionally interpolate invalid joints over time (in normalized space)
    if do_interp:
        pose_norm = interp_fill_pose_xy(pose_norm, mask)

    # optional smoothing
    if smooth_k > 1:
        pose_norm = smooth_pose(pose_norm, smooth_k)

    meta = {
        "conf_thr": conf_thr,
        "min_scale": min_scale,
        "smooth_k": smooth_k,
        "do_interp": do_interp,
        "T": int(T),
        "scale_mean": float(np.mean(scales)),
        "scale_min": float(np.min(scales)),
        "scale_max": float(np.max(scales)),
    }
    return pose_norm.astype(np.float32), mask.astype(np.uint8), meta


def main():
    parser = argparse.ArgumentParser(description="Preprocess YOLOv8 pose [T,17,3] -> normalized pose + mask.")
    parser.add_argument("--in_dir", type=str, default="data/pose_raw", help="Directory of raw pose .npy files")
    parser.add_argument("--out_dir", type=str, default="data/pose_norm", help="Output directory")
    parser.add_argument("--meta_dir", type=str, default="data/meta", help="Directory of per-video meta.json (optional)")
    parser.add_argument("--conf_thr", type=float, default=0.2, help="Confidence threshold for mask")
    parser.add_argument("--min_scale", type=float, default=30.0, help="Minimum scale in pixels (fallback)")
    parser.add_argument("--smooth_k", type=int, default=1, help="Moving average window (odd recommended, 1 disables)")
    parser.add_argument("--no_interp", action="store_true", help="Disable interpolation filling")
    parser.add_argument("--pattern", type=str, default="*.npy", help="File glob pattern in in_dir")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    meta_dir = Path(args.meta_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    pose_files = sorted(in_dir.glob(args.pattern))
    if not pose_files:
        raise FileNotFoundError(f"No pose files found in {in_dir} with pattern {args.pattern}")

    for pose_path in pose_files:
        video_id = pose_path.stem  # {video_id}.npy
        pose_raw = np.load(pose_path)

        pose_norm, mask, diag = preprocess_one(
            pose_raw=pose_raw,
            conf_thr=args.conf_thr,
            min_scale=args.min_scale,
            smooth_k=args.smooth_k,
            do_interp=(not args.no_interp),
        )

        out_pose = out_dir / f"{video_id}_pose_norm.npy"
        out_mask = out_dir / f"{video_id}_mask.npy"
        np.save(out_pose, pose_norm)
        np.save(out_mask, mask)

        # attach fps if meta exists
        meta_path = meta_dir / f"{video_id}.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                m = json.load(f)
            diag["fps"] = float(m.get("fps", 0.0))
            diag["width"] = int(m.get("width", 0))
            diag["height"] = int(m.get("height", 0))

        diag_path = out_dir / f"{video_id}_preprocess_meta.json"
        with open(diag_path, "w", encoding="utf-8") as f:
            json.dump(diag, f, ensure_ascii=False, indent=2)

        print(f"[OK] {video_id}: saved {out_pose.name}, {out_mask.name}, {diag_path.name}")


if __name__ == "__main__":
    main()
