"""Offline E2E tests for Pose-Frustum-3D integration and In-Cabin (OMS/DMS) vs Exterior (2D/3D) taxonomy."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi.testclient import TestClient

from app.backends.local_models import LocalModelManager
from app.config.settings import load_settings
from app.core.enums import DataType
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.modules.lidar_3d.pose_frustum_runner import find_pose_frustum_root
from app.modules.registry import CapabilityRegistry
from app.server import PlatformContainer, create_app, default_adapters
from tests.mock_cvat_server import MockCVATServer, MockCVATState

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_kitti_train() -> Optional[Path]:
    pf_root = find_pose_frustum_root(PROJECT_ROOT)
    if pf_root is None:
        return None
    return pf_root / "data" / "kitti" / "training"


def _wait_job(tc: TestClient, job_id: str, timeout_s: float = 90.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st = tc.get(f"/api/jobs/{job_id}").json()
        if st["state"] in ("completed", "failed", "cancelled"):
            return st
        time.sleep(0.2)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s.")


def _make_pcd_with_calib(bin_path: Path, calib_path: Path) -> bytes:
    pf_root = find_pose_frustum_root(PROJECT_ROOT)
    assert pf_root is not None
    for p in (str(pf_root), str(pf_root / "kitti-cvat-integration")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from cvat_3d_exporter import convert_velodyne_bin_to_pcd_bytes
    from pose_frustum.calibration.kitti_calib import KITTICalibration

    pts = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 4)
    calib = KITTICalibration(calib_path)
    return convert_velodyne_bin_to_pcd_bytes(pts, calib=calib)


class TestPoseFrustum3DAndTaxonomy(unittest.TestCase):
    def test_3d_only_taxonomy_and_gating(self) -> None:
        settings = load_settings(root_dir=PROJECT_ROOT)
        mgr = LocalModelManager(settings)
        adapters = default_adapters()
        self.assertEqual([a.module_id for a in adapters], ["det_lidar_3d"])
        reg = CapabilityRegistry(adapters)

        # 1. Exterior 3D task
        m_3d = TaskMetadata(
            task_id=623,
            task_name="LiDAR 3D Driving",
            job_id=2607,
            data_type=DataType.POINTCLOUD_3D,
            total_frames=2,
            active_frames=[0, 1],
            labels=[CVATLabelInfo(id=1, name="Car", type="cuboid")],
        )
        mat_3d = reg.build_matrix(m_3d, mgr)
        self.assertEqual(mat_3d["recommended_domain"], "exterior")
        self.assertEqual(mat_3d["recommended_branch"], "exterior_3d")
        domains = {d["id"]: [b["id"] for b in d["branches"]] for d in mat_3d["taxonomy"]}
        self.assertEqual(domains, {"exterior": ["exterior_3d"]})
        det3d = next(o for o in mat_3d["options"] if o["module_id"] == "det_lidar_3d")
        self.assertTrue(det3d["enabled"], det3d.get("disabled_reason"))

        # 2. 2D task is cleanly disabled in 3D-only build
        m_2d = TaskMetadata(
            task_id=10,
            task_name="Highway Camera 2D",
            data_type=DataType.IMAGE_2D,
            total_frames=2,
            active_frames=[0, 1],
            labels=[CVATLabelInfo(id=1, name="car", type="rectangle")],
        )
        mat_2d = reg.build_matrix(m_2d, mgr)
        self.assertEqual(mat_2d["recommended_domain"], "exterior")
        self.assertEqual(mat_2d["recommended_branch"], "exterior_3d")
        self.assertFalse(mat_2d["has_enabled_option"])

    def test_e2e_pose_frustum_3d_multimodal_job_only_and_lidar_only_fallback(self) -> None:
        kitti_train = _resolve_kitti_train()
        if kitti_train is None:
            self.skipTest("pose-frustum-3d KITTI training directory not present.")
        bin0 = kitti_train / "velodyne" / "000000.bin"
        img0 = kitti_train / "image_2" / "000000.png"
        calib0 = kitti_train / "calib" / "000000.txt"
        if not (bin0.is_file() and img0.is_file() and calib0.is_file()):
            self.skipTest("KITTI sample frame 000000 not present in pose-frustum-3d/data/kitti/training.")

        pcd_bytes = _make_pcd_with_calib(bin0, calib0)
        img_bytes = img0.read_bytes()

        state = MockCVATState()
        state.add_task(
            task_id=623,
            name="Cohort 5A LiDAR 3D",
            labels=[
                {"id": 1, "name": "Car", "type": "cuboid", "attributes": []},
                {"id": 2, "name": "Van", "type": "cuboid", "attributes": []},
                {"id": 3, "name": "Pedestrian", "type": "cuboid", "attributes": []},
                {"id": 4, "name": "Cyclist", "type": "cuboid", "attributes": []},
            ],
            num_frames=2,
            dimension="3d",
            mode="annotation",
            job_id=2607,
        )
        # Frame 0 has .pcd + context_image (multimodal Pose-Frustum-3D);
        # Frame 1 has .pcd ONLY (verifies automatic LiDAR-only fallback).
        state.frames[(623, 0)] = pcd_bytes
        state.frames[(623, 1)] = pcd_bytes
        state.context_images[(623, 0)] = img_bytes
        state.forbid_task_access.add(623)

        with tempfile.TemporaryDirectory() as tmp, MockCVATServer(state) as srv:
            settings = load_settings(root_dir=PROJECT_ROOT)
            settings.workspaces_dir = Path(tmp) / "ws"
            settings.cvat_host = srv.base_url
            settings.cvat_token = "mock-token"
            settings.cvat_org = "cohort-5a"
            settings.device = "cpu"

            tc = TestClient(
                create_app(
                    PlatformContainer(settings=settings, cvat_transport_adapter=srv.transport_adapter)
                )
            )

            ins = tc.post("/api/cvat/inspect", json={"task_id": 623}).json()
            self.assertTrue(ins["task"]["job_only_access"])
            self.assertEqual(ins["task"]["job_id"], 2607)
            self.assertEqual(ins["task"]["data_type"], "3d_pointcloud")
            self.assertEqual(ins["capabilities"]["recommended_domain"], "exterior")
            self.assertEqual(ins["capabilities"]["recommended_branch"], "exterior_3d")

            det3d = next(o for o in ins["capabilities"]["options"] if o["module_id"] == "det_lidar_3d")
            self.assertTrue(det3d["enabled"], det3d.get("disabled_reason"))
            self.assertTrue(any(m["id"] == "pose_frustum_dual_branch" and m["installed"] for m in det3d["models"]))

            # Run real Pose-Frustum-3D on Frame 0 (multimodal) + Frame 1 (LiDAR-only fallback)
            job = tc.post(
                "/api/jobs",
                json={
                    "task_id": 623,
                    "module_id": "det_lidar_3d",
                    "backend_type": "local",
                    "params": {
                        "inference_mode": "auto",
                        "output_mode": "shapes",
                        "confidence": 0.30,
                    },
                    "frame_subset": [0, 1],
                },
            ).json()
            done = _wait_job(tc, job["job_id"])
            self.assertEqual(done["state"], "completed", done.get("error"))
            self.assertEqual(done["succeeded_frames"], 2)
            self.assertGreater(done["generated_count"], 0)

            # Upload 3D cuboids via Job-only PATCH endpoint & verify 16-point cuboids + surgical rollback
            up = tc.post(
                f"/api/jobs/{job['job_id']}/upload",
                json={"merge_mode": "safe_append", "chunk_size": 50},
            ).json()
            rcpt = up["receipt"]
            self.assertTrue(rcpt["use_job_endpoint"])
            self.assertEqual(rcpt["cvat_job_id"], 2607)
            self.assertGreater(len(rcpt["created_shape_ids"]), 0)
            for sh in state.annotations[623]["shapes"]:
                self.assertEqual(sh["type"], "cuboid")
                self.assertEqual(len(sh["points"]), 16)
                self.assertEqual(sh["source"], "auto")

            rb = tc.post(f"/api/jobs/{job['job_id']}/rollback").json()
            self.assertTrue(rb["receipt"]["rolled_back"])
            self.assertEqual(len(state.annotations[623]["shapes"]), 0)


if __name__ == "__main__":
    unittest.main()
