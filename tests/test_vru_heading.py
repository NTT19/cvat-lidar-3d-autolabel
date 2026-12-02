"""Tests for the simplified single-frame VRU heading (pose decides the heading)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.modules.lidar_3d.vru_heading import simplified_vru_heading

# Camera at the LiDAR origin looking along +x (image right = LiDAR -y, image down = LiDAR -z).
R = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
T = np.eye(4)
T[:3, :3] = R
K = np.array([[1000.0, 0.0, 800.0], [0.0, 1000.0, 450.0], [0.0, 0.0, 1.0]])


def _project(p: np.ndarray) -> np.ndarray:
    c = (T @ np.append(p, 1.0))[:3]
    uv = K @ c
    return uv[:2] / c[2]


def _person(x: float, y: float, heading: float, nose_visible: bool = True, with_points: bool = True):
    """17 COCO keypoints + LiDAR points on shoulders and hips of a person facing ``heading``."""
    fwd = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-fwd[1], fwd[0]])
    base = np.array([x, y])
    joints3d = {
        0: np.append(base + 0.10 * fwd, 0.0),          # nose
        5: np.append(base + 0.20 * left, -0.25),       # left shoulder
        6: np.append(base - 0.20 * left, -0.25),       # right shoulder
        11: np.append(base + 0.12 * left, -0.80),      # left hip
        12: np.append(base - 0.12 * left, -0.80),      # right hip
    }
    kpts = np.zeros((17, 3))
    for idx, p in joints3d.items():
        kpts[idx, :2] = _project(p)
        kpts[idx, 2] = 0.9
    if not nose_visible:
        kpts[0, 2] = 0.05
    pts = []
    if with_points:
        rng = np.random.default_rng(0)
        for idx in (5, 6, 11, 12):
            pts.extend(joints3d[idx] + rng.normal(0, 0.01, size=(4, 3)))
    pts = np.array(pts) if pts else np.empty((0, 3))
    pts_2d = np.array([_project(p) for p in pts]) if len(pts) else np.empty((0, 2))
    return kpts, pts, pts_2d


def _err(a: float, b: float) -> float:
    return abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b))))


class VRUHeadingTests(unittest.TestCase):
    def test_near_person_uses_lifted_shoulders_and_hips(self) -> None:
        for heading in (0.0, math.pi, -2.3, 0.6):
            kpts, pts, pts_2d = _person(8.0, 1.0, heading)
            res = simplified_vru_heading(kpts, T, pts, pts_2d, (8.0, 1.0))
            self.assertEqual(res.source, "pose3d_near", heading)
            self.assertLess(_err(res.yaw, heading), 5.0, heading)

    def test_near_side_view_falls_back_to_2d(self) -> None:
        # Seen side-on, both shoulders project onto the same pixels: the lifted left/right
        # axis collapses, so the 2D cues decide, and still get it right.
        kpts, pts, pts_2d = _person(8.0, 0.0, math.pi / 2)
        res = simplified_vru_heading(kpts, T, pts, pts_2d, (8.0, 0.0))
        self.assertEqual(res.source, "pose2d_ray")
        self.assertLess(_err(res.yaw, math.pi / 2), 1.0)

    def test_far_person_facing_camera_or_away_from_shoulder_order(self) -> None:
        kpts, _pts, _ = _person(30.0, 0.0, math.pi)                       # walking towards us
        res = simplified_vru_heading(kpts, T, np.empty((0, 3)), np.empty((0, 2)), (30.0, 0.0))
        self.assertEqual(res.source, "pose2d_ray")
        self.assertLess(_err(res.yaw, math.pi), 1.0)

        kpts, _pts, _ = _person(30.0, 0.0, 0.0, nose_visible=False)     # walking away
        res = simplified_vru_heading(kpts, T, np.empty((0, 3)), np.empty((0, 2)), (30.0, 0.0))
        self.assertLess(_err(res.yaw, 0.0), 1.0)

    def test_far_person_side_view_uses_nose_side(self) -> None:
        for heading in (math.pi / 2, -math.pi / 2):
            kpts, _pts, _ = _person(30.0, 0.0, heading)
            res = simplified_vru_heading(kpts, T, np.empty((0, 3)), np.empty((0, 2)), (30.0, 0.0))
            self.assertLess(_err(res.yaw, heading), 1.0, heading)

    def test_diagonal_is_snapped_to_eight_directions(self) -> None:
        heading = math.pi * 0.75  # towards us and to our left: 135 degrees
        kpts, _pts, _ = _person(30.0, 0.0, heading)
        res = simplified_vru_heading(kpts, T, np.empty((0, 3)), np.empty((0, 2)), (30.0, 0.0))
        self.assertLess(_err(res.yaw, heading), 1.0)

    def test_no_pose_means_no_heading(self) -> None:
        res = simplified_vru_heading(None, T, np.empty((0, 3)), np.empty((0, 2)), (10.0, 0.0))
        self.assertEqual((res.yaw, res.source), (None, "none"))
        kpts, pts, pts_2d = _person(10.0, 0.0, 0.0)
        kpts[[5, 6], 2] = 0.0  # shoulders hidden, hips alone are not lifted without points
        res = simplified_vru_heading(kpts, T, np.empty((0, 3)), np.empty((0, 2)), (10.0, 0.0))
        self.assertEqual(res.source, "none")


if __name__ == "__main__":
    unittest.main()
