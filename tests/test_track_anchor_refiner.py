"""Synthetic unit tests for track anchor-frame cuboid refinement."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    box7_to_cvat_cuboid16,
    box7_to_heading_cuboid16,
)
from app.modules.lidar_3d.track_anchor_refiner import (
    TrackAnchorConfig,
    refine_tracks_with_anchor_frame,
)


def _make_pred(
    *,
    cls_type: str,
    cx: float,
    cy: float,
    cz: float,
    l: float,
    w: float,
    h: float,
    yaw: float,
    confidence: float = 0.85,
    track_id: int = 0,
    num_pts: int = 100,
    fit_quality: float = 0.5,
    with_heading: bool = False,
) -> CuboidPrediction3D:
    b7 = np.array([cx, cy, cz, l, w, h, yaw], dtype=np.float64)
    return CuboidPrediction3D(
        cls_type=cls_type,
        cuboid_points=box7_to_cvat_cuboid16(b7),
        heading_points=box7_to_heading_cuboid16(b7) if with_heading else None,
        confidence=confidence,
        track_id=track_id,
        occluded=False,
        attributes={
            "box3d_lidar": f"xyz=({cx:.1f},{cy:.1f},{cz:.2f})m | lwh=({l:.2f},{w:.2f},{h:.2f})m | yaw={math.degrees(yaw):.1f}deg"
        },
        num_pts=num_pts,
        fit_quality=fit_quality,
    )


def _wrap(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))


class TestTrackAnchorRefiner(unittest.TestCase):
    def test_anchor_propagates_size_class_and_yaw_across_6_frames(self) -> None:
        preds_by_frame = {
            0: [_make_pred(cls_type="Car", cx=10.0, cy=3.0, cz=-0.8, l=2.4, w=1.6, h=1.4, yaw=0.0, num_pts=60, fit_quality=0.4)],
            1: [_make_pred(cls_type="Van", cx=11.0, cy=3.0, cz=-0.8, l=2.8, w=1.7, h=1.5, yaw=0.0, num_pts=80, fit_quality=0.45)],
            2: [_make_pred(cls_type="Car", cx=12.0, cy=3.0, cz=-0.7, l=4.5, w=1.9, h=1.6, yaw=0.0, num_pts=600, fit_quality=0.95)],
            3: [_make_pred(cls_type="Car", cx=13.0, cy=3.0, cz=-0.8, l=3.2, w=1.8, h=1.5, yaw=0.0, num_pts=120, fit_quality=0.5)],
            4: [_make_pred(cls_type="Car", cx=14.0, cy=3.0, cz=-0.8, l=1.7, w=2.5, h=1.5, yaw=0.5 * math.pi, num_pts=50, fit_quality=0.35)],
            5: [_make_pred(cls_type="Car", cx=15.0, cy=3.0, cz=-0.8, l=2.0, w=1.6, h=1.4, yaw=math.pi, num_pts=40, fit_quality=0.3)],
        }

        out = refine_tracks_with_anchor_frame(preds_by_frame)
        self.assertEqual(set(out.keys()), set(preds_by_frame.keys()))

        tids = set()
        for f in range(6):
            self.assertEqual(len(out[f]), 1)
            p = out[f][0]
            tids.add(p.track_id)
            self.assertEqual(p.cls_type, "Car")
            pts = p.cuboid_points
            self.assertAlmostEqual(pts[6], 4.5, places=3)
            self.assertAlmostEqual(pts[7], 1.9, places=3)
            self.assertAlmostEqual(pts[8], 1.6, places=3)
            self.assertAlmostEqual(_wrap(pts[5]), 0.0, places=3)

        self.assertEqual(len(tids), 1)
        self.assertGreater(next(iter(tids)), 0)

    def test_center_reanchoring_keeps_sensor_facing_face_and_bottom_z(self) -> None:
        # Sensor is at origin. Partial box at cx=10.75 with l=2.0 has near face at 9.75.
        # Anchor has l=4.5 -> near face at 9.75 implies cx=12.0.
        preds_by_frame = {
            0: [_make_pred(cls_type="Car", cx=10.75, cy=0.0, cz=-1.0, l=2.0, w=1.8, h=1.2, yaw=0.0, num_pts=40, fit_quality=0.3)],
            1: [_make_pred(cls_type="Car", cx=12.0, cy=0.0, cz=-0.8, l=4.5, w=1.8, h=1.6, yaw=0.0, num_pts=500, fit_quality=0.95)],
        }

        out = refine_tracks_with_anchor_frame(preds_by_frame)
        p0 = out[0][0]
        self.assertAlmostEqual(p0.cuboid_points[0], 12.0, places=3)
        # Bottom z preserved: (-1.0 - 1.2/2) + 1.6/2 = -0.8
        self.assertAlmostEqual(p0.cuboid_points[2], -0.8, places=3)
        self.assertAlmostEqual(p0.cuboid_points[6], 4.5, places=3)

    def test_ego_motion_two_static_cars_and_pedestrian(self) -> None:
        # Ego moves +1m/frame in x => static objects shift -1m/frame in sensor x.
        preds_by_frame = {}
        for f in range(5):
            shift = -float(f)
            preds_by_frame[f] = [
                _make_pred(cls_type="Car", cx=12.0 + shift, cy=0.0, cz=-0.8, l=4.4, w=1.9, h=1.5, yaw=0.0, num_pts=300 if f == 2 else 100, fit_quality=0.9 if f == 2 else 0.6),
                _make_pred(cls_type="Car", cx=12.0 + shift, cy=8.0, cz=-0.8, l=4.2, w=1.8, h=1.5, yaw=0.0, num_pts=280 if f == 1 else 90, fit_quality=0.85 if f == 1 else 0.5),
                _make_pred(cls_type="Pedestrian", cx=12.0 + shift, cy=2.2, cz=-0.8, l=0.7, w=0.6, h=1.7, yaw=0.0, num_pts=40, fit_quality=0.8),
            ]

        out = refine_tracks_with_anchor_frame(preds_by_frame)
        tracks_frames: dict[int, list[int]] = {}
        for f in range(5):
            self.assertEqual(len(out[f]), 3)
            for p in out[f]:
                tracks_frames.setdefault(p.track_id, []).append(f)

        self.assertEqual(len(tracks_frames), 3)
        for tid, flist in tracks_frames.items():
            self.assertGreater(tid, 0)
            self.assertEqual(flist, [0, 1, 2, 3, 4])

    def test_preset_ids_singletons_and_heading_points(self) -> None:
        preds_by_frame = {
            0: [
                _make_pred(cls_type="Car", cx=10.0, cy=2.0, cz=-0.8, l=2.5, w=1.7, h=1.4, yaw=0.0, track_id=7, num_pts=50, fit_quality=0.4, with_heading=True),
                _make_pred(cls_type="Car", cx=-20.0, cy=-5.0, cz=-0.8, l=4.1, w=1.8, h=1.5, yaw=0.3, track_id=0, num_pts=90, fit_quality=0.6, with_heading=False),
            ],
            1: [
                _make_pred(cls_type="Car", cx=11.0, cy=2.0, cz=-0.7, l=4.5, w=1.9, h=1.6, yaw=0.0, track_id=7, num_pts=450, fit_quality=0.95, with_heading=True),
            ],
        }

        out = refine_tracks_with_anchor_frame(preds_by_frame)
        self.assertEqual(len(out[0]), 2)
        self.assertEqual(len(out[1]), 1)

        p7_0, p_single = out[0]
        p7_1 = out[1][0]
        self.assertEqual(p7_0.track_id, 7)
        self.assertEqual(p7_1.track_id, 7)
        self.assertAlmostEqual(p7_0.cuboid_points[6], 4.5, places=3)
        self.assertIsNotNone(p7_0.heading_points)
        self.assertIsNotNone(p7_1.heading_points)
        self.assertIsNone(p_single.heading_points)
        # Singleton box stays unchanged
        self.assertEqual(p_single.cuboid_points, preds_by_frame[0][1].cuboid_points)
        # Input not mutated
        self.assertAlmostEqual(preds_by_frame[0][0].cuboid_points[6], 2.5, places=3)

    def test_size_gate_blocks_car_truck_association(self) -> None:
        preds_by_frame = {
            0: [_make_pred(cls_type="Car", cx=10.0, cy=0.0, cz=-0.8, l=4.2, w=1.8, h=1.5, yaw=0.0, num_pts=200, fit_quality=0.9)],
            1: [_make_pred(cls_type="Truck", cx=11.0, cy=0.0, cz=-0.2, l=8.0, w=2.5, h=3.4, yaw=0.0, num_pts=400, fit_quality=0.9)],
            2: [_make_pred(cls_type="Car", cx=12.0, cy=0.0, cz=-0.8, l=4.2, w=1.8, h=1.5, yaw=0.0, num_pts=210, fit_quality=0.9)],
        }

        out = refine_tracks_with_anchor_frame(preds_by_frame)
        car0 = out[0][0]
        truck1 = out[1][0]
        car2 = out[2][0]

        self.assertEqual(car0.track_id, car2.track_id)
        self.assertNotEqual(truck1.track_id, car0.track_id)
        self.assertEqual(truck1.cuboid_points, preds_by_frame[1][0].cuboid_points)
        for p in (car0, car2):
            self.assertAlmostEqual(p.cuboid_points[6], 4.2, places=3)
            self.assertAlmostEqual(p.cuboid_points[7], 1.8, places=3)
            self.assertAlmostEqual(p.cuboid_points[8], 1.5, places=3)


if __name__ == "__main__":
    unittest.main()
