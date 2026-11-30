"""2D LiDAR BEV ego-motion estimation (FFT occupancy correlation + 2D ICP).

Used when sequential nuScenes / 360-degree frames lack ``T_lidar_to_global``
ego-pose metadata so multi-object tracking operates in a consistent world frame
instead of sensor-local coordinates.
"""

from __future__ import annotations

import logging
import math
from typing import List, Tuple

import numpy as np
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


def bev_keypoints(
    points: np.ndarray,
    *,
    max_range: float = 40.0,
    min_range: float = 3.0,
    voxel: float = 0.2,
) -> np.ndarray:
    """Extract voxel-downsampled static-height BEV XY keypoints from a LiDAR sweep."""
    if points is None or len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)

    pts = np.asarray(points, dtype=np.float64)
    z = pts[:, 2]
    g = float(np.percentile(z, 10))
    r = np.hypot(pts[:, 0], pts[:, 1])
    mask = (
        (z > g + 0.3)
        & (z < g + 3.0)
        & (np.abs(pts[:, 0]) < float(max_range))
        & (np.abs(pts[:, 1]) < float(max_range))
        & (r > float(min_range))
    )
    xy = pts[mask, :2]
    if len(xy) == 0:
        return np.empty((0, 2), dtype=np.float64)

    cell = max(0.05, float(voxel))
    keys = np.floor(xy / cell).astype(np.int32)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((len(uniq), 2), dtype=np.float64)
    np.add.at(sums, inv, xy)
    counts = np.bincount(inv).astype(np.float64)[:, None]
    return sums / np.maximum(1.0, counts)


def estimate_relative_pose_2d(
    prev_xy: np.ndarray,
    cur_xy: np.ndarray,
    *,
    res: float = 0.4,
    max_range: float = 40.0,
    max_shift_m: float = 15.0,
    yaw_search_deg: float = 6.0,
    yaw_step_deg: float = 0.5,
    icp_iters: int = 20,
    icp_max_dist: float = 0.8,
    inlier_dist: float = 0.3,
) -> Tuple[np.ndarray, float]:
    """Estimate 4x4 ``T_cur_to_prev`` and inlier ratio such that ``p_prev = R(a) p_cur + t``."""
    prev = np.asarray(prev_xy, dtype=np.float64)
    cur = np.asarray(cur_xy, dtype=np.float64)
    if len(prev) < 20 or len(cur) < 20:
        return np.eye(4, dtype=np.float64), 0.0

    grid_n = max(8, int(round(2.0 * float(max_range) / float(res))))
    ij_p = np.clip(((prev + float(max_range)) / float(res)).astype(int), 0, grid_n - 1)
    g_prev = np.zeros((grid_n, grid_n), dtype=np.float64)
    g_prev[ij_p[:, 0], ij_p[:, 1]] = 1.0
    f_prev = np.fft.fft2(g_prev)

    idx = np.arange(grid_n, dtype=np.float64)
    signed = np.where(idx < grid_n / 2.0, idx, idx - grid_n) * float(res)
    dx_grid = signed[:, None]
    dy_grid = signed[None, :]
    valid_shift = (dx_grid * dx_grid + dy_grid * dy_grid) <= (float(max_shift_m) ** 2)

    best_score = -1.0
    best_a = 0.0
    best_t = np.zeros(2, dtype=np.float64)

    for deg in np.arange(-float(yaw_search_deg), float(yaw_search_deg) + 1e-9, float(yaw_step_deg)):
        a = math.radians(float(deg))
        c, s = math.cos(a), math.sin(a)
        q_rot = cur @ np.array([[c, s], [-s, c]], dtype=np.float64)
        in_b = (np.abs(q_rot[:, 0]) < float(max_range)) & (np.abs(q_rot[:, 1]) < float(max_range))
        if int(np.sum(in_b)) < 10:
            continue
        ij_c = np.clip(((q_rot[in_b] + float(max_range)) / float(res)).astype(int), 0, grid_n - 1)
        g_cur = np.zeros((grid_n, grid_n), dtype=np.float64)
        g_cur[ij_c[:, 0], ij_c[:, 1]] = 1.0
        g_sum = float(g_cur.sum())
        if g_sum <= 0.0:
            continue

        cc = np.real(np.fft.ifft2(f_prev * np.conj(np.fft.fft2(g_cur))))
        cc_masked = np.where(valid_shift, cc, -1e12)
        kx, ky = np.unravel_index(int(np.argmax(cc_masked)), cc_masked.shape)
        score = float(cc_masked[kx, ky]) / g_sum
        if score > best_score:
            tx = (kx if kx < grid_n / 2.0 else kx - grid_n) * float(res)
            ty = (ky if ky < grid_n / 2.0 else ky - grid_n) * float(res)
            best_score = score
            best_a = a
            best_t = np.array([tx, ty], dtype=np.float64)

    a = best_a
    t = best_t
    tree = cKDTree(prev)
    for _ in range(int(icp_iters)):
        c, s = math.cos(a), math.sin(a)
        r_mat = np.array([[c, -s], [s, c]], dtype=np.float64)
        q = cur @ r_mat.T + t
        dists, nn_idx = tree.query(q)
        mask = dists < float(icp_max_dist)
        if int(np.sum(mask)) < 10:
            break
        src = cur[mask]
        dst = prev[nn_idx[mask]]
        c_src = src.mean(axis=0)
        c_dst = dst.mean(axis=0)
        h_mat = (src - c_src).T @ (dst - c_dst)
        u_mat, _s_vals, vt_mat = np.linalg.svd(h_mat)
        r_new = vt_mat.T @ u_mat.T
        if np.linalg.det(r_new) < 0.0:
            vt_mat[1, :] *= -1.0
            r_new = vt_mat.T @ u_mat.T
        a = math.atan2(float(r_new[1, 0]), float(r_new[0, 0]))
        t = c_dst - c_src @ r_new.T

    c, s = math.cos(a), math.sin(a)
    r_mat = np.array([[c, -s], [s, c]], dtype=np.float64)
    q_final = cur @ r_mat.T + t
    d_final, _ = tree.query(q_final)
    inlier_ratio = float(np.mean(d_final < float(inlier_dist)))

    t_mat = np.eye(4, dtype=np.float64)
    t_mat[0, 0], t_mat[0, 1], t_mat[0, 3] = c, -s, float(t[0])
    t_mat[1, 0], t_mat[1, 1], t_mat[1, 3] = s, c, float(t[1])
    return t_mat, inlier_ratio


def estimate_sequence_poses(
    bev_list: List[np.ndarray],
    *,
    min_inlier: float = 0.35,
) -> Tuple[List[np.ndarray], List[float]]:
    """Chain per-frame ``T_lidar_to_global`` poses starting from identity at frame 0."""
    if not bev_list:
        return [], []

    poses: List[np.ndarray] = [np.eye(4, dtype=np.float64)]
    inliers: List[float] = [1.0]
    last_good_rel: np.ndarray | None = None

    for k in range(1, len(bev_list)):
        t_rel, inl = estimate_relative_pose_2d(bev_list[k - 1], bev_list[k])
        if inl < float(min_inlier):
            logger.warning(
                "Ego-motion registration %d->%d had low inlier ratio %.3f (< %.3f); using %s.",
                k - 1,
                k,
                inl,
                min_inlier,
                "previous relative motion" if last_good_rel is not None else "identity",
            )
            t_use = last_good_rel.copy() if last_good_rel is not None else np.eye(4, dtype=np.float64)
        else:
            t_use = t_rel
            last_good_rel = t_rel
        poses.append(poses[-1] @ t_use)
        inliers.append(float(inl))

    return poses, inliers
