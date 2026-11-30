"""Synthetic unit tests for 2D LiDAR BEV ego-motion estimation."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.modules.lidar_3d.ego_motion import (
    bev_keypoints,
    estimate_relative_pose_2d,
    estimate_sequence_poses,
)


def _make_street_cloud(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts_list = []

    # Ground plane at z = -1.8 (~3000 pts)
    gx = rng.uniform(-45.0, 45.0, 3000)
    gy = rng.uniform(-45.0, 45.0, 3000)
    gz = rng.normal(-1.8, 0.02, 3000)
    pts_list.append(np.column_stack((gx, gy, gz)))

    # Two long walls at y = +-8 m (~1500 pts)
    for y_wall in (-8.0, 8.0):
        wx = rng.uniform(-45.0, 45.0, 750)
        wy = rng.normal(y_wall, 0.05, 750)
        wz = rng.uniform(-1.3, 0.7, 750)
        pts_list.append(np.column_stack((wx, wy, wz)))

    # 15 box-shaped static clusters scattered within 35 m (~1500 pts)
    for _ in range(15):
        cx = float(rng.uniform(-32.0, 32.0))
        cy = float(rng.uniform(-32.0, 32.0))
        if math.hypot(cx, cy) < 5.0:
            cx += 8.0
        bx = rng.normal(cx, 0.35, 100)
        by = rng.normal(cy, 0.35, 100)
        bz = rng.uniform(-1.4, 0.5, 100)
        pts_list.append(np.column_stack((bx, by, bz)))

    return np.vstack(pts_list).astype(np.float64)


def _transform_world_to_cur(pts: np.ndarray, a_rad: float, t_xy: tuple[float, float]) -> np.ndarray:
    """Apply p_cur = R(a)^T (p_prev - t) in XY and keep Z."""
    c, s = math.cos(a_rad), math.sin(a_rad)
    r_mat = np.array([[c, -s], [s, c]], dtype=np.float64)
    out = pts.copy()
    shifted = pts[:, :2] - np.array(t_xy, dtype=np.float64)
    out[:, :2] = shifted @ r_mat  # equals (R^T @ shifted^T)^T
    return out


def _crop_40m(pts: np.ndarray) -> np.ndarray:
    m = (np.abs(pts[:, 0]) < 40.0) & (np.abs(pts[:, 1]) < 40.0)
    return pts[m]


class TestEgoMotion(unittest.TestCase):
    def test_single_pair_recovery(self) -> None:
        world = _make_street_cloud(seed=42)
        a_true = math.radians(1.5)
        t_true = (0.4, 3.8)

        prev = _crop_40m(world)
        cur = _crop_40m(_transform_world_to_cur(world, a_true, t_true))

        T_est, inlier = estimate_relative_pose_2d(
            bev_keypoints(prev), bev_keypoints(cur)
        )
        yaw_est = math.atan2(float(T_est[1, 0]), float(T_est[0, 0]))
        t_est = T_est[:2, 3]

        t_err = float(np.linalg.norm(t_est - np.array(t_true)))
        yaw_err_deg = abs(math.degrees(yaw_est - a_true))

        self.assertLess(t_err, 0.15)
        self.assertLess(yaw_err_deg, 0.3)
        self.assertGreater(inlier, 0.5)

    def test_sequence_chaining(self) -> None:
        world = _make_street_cloud(seed=7)
        a_step = math.radians(1.2)
        t_step = (0.3, 3.5)

        T_step = np.eye(4, dtype=np.float64)
        c, s = math.cos(a_step), math.sin(a_step)
        T_step[0, 0], T_step[0, 1], T_step[0, 3] = c, -s, t_step[0]
        T_step[1, 0], T_step[1, 1], T_step[1, 3] = s, c, t_step[1]

        f0 = _crop_40m(world)
        w1 = _transform_world_to_cur(world, a_step, t_step)
        f1 = _crop_40m(w1)
        w2 = _transform_world_to_cur(w1, a_step, t_step)
        f2 = _crop_40m(w2)

        poses, inliers = estimate_sequence_poses(
            [bev_keypoints(f0), bev_keypoints(f1), bev_keypoints(f2)]
        )
        T2_true = T_step @ T_step
        err_t2 = float(np.linalg.norm(poses[2][:2, 3] - T2_true[:2, 3]))
        self.assertLess(err_t2, 0.3)
        self.assertGreater(min(inliers), 0.5)


if __name__ == "__main__":
    unittest.main()
