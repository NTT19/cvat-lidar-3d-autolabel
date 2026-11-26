"""Unit tests for CVAT Organization header, Annotator Job-only fallback, and 3D point cloud downloads."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.config.settings import AppSettings
from app.core.enums import DataType, MergeMode
from app.cvat.client import CVATClient
from app.cvat.media_downloader import MediaDownloader
from app.cvat.merger import AnnotationMerger
from app.cvat.task_service import TaskService
from app.server import PlatformContainer, create_app
from tests.mock_cvat_server import MockCVATServer, MockCVATState


class TestOrgJobOnlyAnd3DDownload(unittest.TestCase):
    def _build_3d_job_only_state(self) -> MockCVATState:
        state = MockCVATState()
        state.add_task(
            task_id=623,
            name="Cohort 5A LiDAR Task",
            labels=[{"id": 10, "name": "Car", "type": "cuboid"}],
            num_frames=3,
            dimension="3d",
            mode="annotation",
            job_id=2607,
        )
        # Simulate Annotator account: task-level endpoints return HTTP 403, job-level endpoints succeed.
        state.forbid_task_access.add(623)
        return state

    def test_org_header_and_job_only_inspect_by_task_and_job_id(self) -> None:
        state = self._build_3d_job_only_state()
        with MockCVATServer(state) as srv:
            client = CVATClient(
                srv.base_url,
                username="2A202603087",
                password="secret",
                org="cohort-5a",
                adapter=srv.transport_adapter,
            )
            svc = TaskService(client)

            # Inspecting via task_id alone auto-discovers Job #2607 on 403
            meta, _ = svc.inspect_task(task_id=623)
            self.assertTrue(meta.job_only_access)
            self.assertEqual(meta.task_id, 623)
            self.assertEqual(meta.job_id, 2607)
            self.assertEqual(meta.data_type, DataType.POINTCLOUD_3D)
            self.assertEqual(meta.active_frames, [0, 1, 2])
            self.assertEqual([lbl.name for lbl in meta.labels], ["Car"])
            self.assertIn("cohort-5a", state.seen_org_headers)

            # Inspecting directly via job_id=2607 also works seamlessly
            meta2, _ = svc.inspect_task(job_id=2607)
            self.assertTrue(meta2.job_only_access)
            self.assertEqual(meta2.task_id, 623)
            self.assertEqual(meta2.job_id, 2607)
            client.close()

    def test_pointcloud_3d_download_via_job_endpoint_skips_cv2(self) -> None:
        state = self._build_3d_job_only_state()
        with MockCVATServer(state) as srv, tempfile.TemporaryDirectory() as tmp:
            client = CVATClient(
                srv.base_url,
                token="mock-token",
                org="cohort-5a",
                adapter=srv.transport_adapter,
            )
            downloader = MediaDownloader(client, max_workers=2)
            wdir = Path(tmp)
            results = downloader.download_frames(
                623,
                [0, 1],
                wdir,
                job_id=2607,
                use_job_endpoint=True,
                is_pointcloud=True,
                frame_names={0: "000000.pcd", 1: "000001.bin"},
            )
            self.assertIsNone(results[0].error)
            self.assertIsNone(results[1].error)
            assert results[0].path is not None and results[1].path is not None
            self.assertEqual(results[0].path.suffix, ".pcd")
            self.assertEqual(results[1].path.suffix, ".bin")
            self.assertIn(b"# .PCD v0.7", results[0].path.read_bytes())

            # Second call hits local point cloud cache cleanly without re-decoding via cv2
            cached = downloader.download_frames(
                623,
                [0],
                wdir,
                job_id=2607,
                use_job_endpoint=True,
                is_pointcloud=True,
                frame_names={0: "000000.pcd"},
            )
            self.assertEqual(cached[0].path, results[0].path)
            client.close()

    def test_job_only_upload_and_surgical_rollback(self) -> None:
        state = self._build_3d_job_only_state()
        with MockCVATServer(state) as srv, tempfile.TemporaryDirectory() as tmp:
            client = CVATClient(
                srv.base_url,
                token="mock-token",
                org="cohort-5a",
                adapter=srv.transport_adapter,
            )
            merger = AnnotationMerger(chunk_size=10)
            wdir = Path(tmp)
            cuboid_shape = {
                "type": "cuboid",
                "frame": 0,
                "label_id": 10,
                "points": [1.0, 2.0, 0.5, 0.0, 0.0, 0.1, 4.2, 1.8, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "occluded": False,
                "source": "auto",
                "attributes": [],
            }
            receipt = merger.upload_to_cvat(
                client,
                623,
                "run_3d_test",
                wdir,
                shapes=[cuboid_shape],
                tracks=[],
                tags=[],
                to_delete={"shapes": [], "tracks": [], "tags": []},
                merge_mode=MergeMode.SAFE_APPEND,
                existing_snapshot={"shapes": [], "tracks": [], "tags": []},
                cvat_job_id=2607,
                use_job_endpoint=True,
            )
            self.assertTrue(receipt.use_job_endpoint)
            self.assertEqual(receipt.cvat_job_id, 2607)
            self.assertEqual(len(receipt.created_shape_ids), 1)
            self.assertEqual(len(state.annotations[623]["shapes"]), 1)

            rolled = merger.rollback_upload(client, receipt, wdir)
            self.assertTrue(rolled.rolled_back)
            self.assertEqual(len(state.annotations[623]["shapes"]), 0)
            client.close()

    def test_server_returns_http_403_when_no_accessible_jobs(self) -> None:
        state = MockCVATState()
        state.add_task(
            task_id=999,
            name="Forbidden Task",
            labels=[],
            num_frames=1,
        )
        state.forbid_task_access.add(999)
        with MockCVATServer(state) as srv, tempfile.TemporaryDirectory() as tmp:
            settings = AppSettings(
                project_root=Path(tmp),
                env_file=Path(tmp) / ".env",
                workspaces_dir=Path(tmp) / "workspaces",
                weights_dir=Path(tmp) / "weights",
                cvat_host=srv.base_url,
                cvat_token="mock-token",
                cvat_org="cohort-5a",
            )
            container = PlatformContainer(
                settings=settings,
                adapters=[],
                cvat_transport_adapter=srv.transport_adapter,
            )
            app = create_app(container)
            with TestClient(app) as http:
                resp = http.post("/api/cvat/inspect", json={"task_id": 999})
                self.assertEqual(resp.status_code, 403)
                self.assertEqual(resp.json().get("error_type"), "PermissionError")


if __name__ == "__main__":
    unittest.main()
