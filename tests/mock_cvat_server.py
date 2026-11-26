"""In-memory and optional HTTP mock implementing CVAT v2 API endpoints for integration testing."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import requests
from requests.adapters import BaseAdapter
from requests.structures import CaseInsensitiveDict


def make_synthetic_jpeg(width: int = 640, height: int = 480, seed: int = 0) -> bytes:
    """Generate a deterministic valid JPEG image buffer."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (40 + (seed * 17) % 100, 80, 120)
    cv2.rectangle(img, (60 + seed * 5, 80), (220 + seed * 5, 260), (0, 220, 100), -1)
    cv2.circle(img, (440, 220), 60, (220, 140, 40), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class MockCVATState:
    """Thread-safe mutable state and full CVAT v2 REST request router."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.server_version = "2.20.0"
        self.tasks: Dict[int, Dict[str, Any]] = {}
        self.jobs: Dict[int, Dict[str, Any]] = {}
        self.data_meta: Dict[int, Dict[str, Any]] = {}
        self.labels: Dict[int, List[Dict[str, Any]]] = {}
        self.annotations: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
        self.frames: Dict[Tuple[int, int], bytes] = {}
        self.context_images: Dict[Tuple[int, int], bytes] = {}
        self.forbid_task_annotations: set[int] = set()
        self.forbid_task_access: set[int] = set()
        self.seen_org_headers: List[Optional[str]] = []
        self.fail_patch_after_calls: Optional[int] = None
        self.patch_calls: int = 0
        self.forbidden_calls: List[Tuple[str, str]] = []
        self._next_id: int = 1000

    def next_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def add_task(
        self,
        *,
        task_id: int,
        name: str,
        labels: List[Dict[str, Any]],
        num_frames: int = 4,
        width: int = 640,
        height: int = 480,
        dimension: str = "2d",
        mode: str = "annotation",
        deleted_frames: Optional[List[int]] = None,
        included_frames: Optional[List[int]] = None,
        frame_images: Optional[Dict[int, Path]] = None,
        existing_annotations: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        job_id: Optional[int] = None,
        sparse_video_meta: bool = False,
    ) -> None:
        with self.lock:
            self.tasks[task_id] = {
                "id": task_id,
                "name": name,
                "project_id": None,
                "size": num_frames,
                "dimension": dimension,
                "mode": mode,
                "jobs": [{"id": job_id}] if job_id is not None else [{"id": task_id * 10}],
            }
            if job_id is not None:
                self.jobs[job_id] = {
                    "id": job_id,
                    "task_id": task_id,
                    "task_name": name,
                    "dimension": dimension,
                    "mode": mode,
                    "frame_count": num_frames,
                    "start_frame": 0,
                    "stop_frame": max(0, num_frames - 1),
                }
            self.labels[task_id] = labels

            meta_frames = []
            if sparse_video_meta and num_frames > 0:
                meta_frames.append({"name": "video_frame_0.jpg", "width": width, "height": height})
            else:
                ext = "bin" if dimension == "3d" else "jpg"
                for idx in range(num_frames):
                    fname = f"frame_{idx:06d}.{ext}"
                    if frame_images and idx in frame_images:
                        img = cv2.imread(str(frame_images[idx]), cv2.IMREAD_COLOR)
                        if img is not None:
                            fh, fw = img.shape[:2]
                            meta_frames.append({"name": fname, "width": fw, "height": fh})
                            continue
                    meta_frames.append({"name": fname, "width": width, "height": height})

            self.data_meta[task_id] = {
                "size": num_frames,
                "start_frame": 0,
                "stop_frame": max(0, num_frames - 1),
                "deleted_frames": deleted_frames or [],
                "included_frames": included_frames or [],
                "frames": meta_frames,
            }
            self.annotations[task_id] = existing_annotations or {
                "shapes": [],
                "tracks": [],
                "tags": [],
            }
            for idx in range(num_frames):
                if frame_images and idx in frame_images:
                    self.frames[(task_id, idx)] = frame_images[idx].read_bytes()
                elif dimension == "3d":
                    self.frames[(task_id, idx)] = (
                        f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nPOINTS 1\nDATA ascii\n{idx}.0 0.0 0.0\n"
                    ).encode("utf-8")
                else:
                    self.frames[(task_id, idx)] = make_synthetic_jpeg(width, height, seed=idx)

    def handle_request(
        self,
        method: str,
        url_or_path: str,
        body_bytes: bytes = b"",
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        if headers is not None:
            org_val = None
            for hk, hv in headers.items():
                if hk.lower() == "x-organization":
                    org_val = hv
                    break
            self.seen_org_headers.append(org_val)
        parsed = urlparse(url_or_path)
        qs = parse_qs(parsed.query)
        path = parsed.path

        def jresp(code: int, obj: Any) -> Tuple[int, Dict[str, str], bytes]:
            return code, {"Content-Type": "application/json"}, json.dumps(obj).encode("utf-8")

        if method == "POST":
            if path == "/api/auth/login":
                return jresp(200, {"key": "mock-cvat-token"})
            self.forbidden_calls.append(("POST", path))
            return jresp(403, {"detail": f"Forbidden POST path in tests: {path}"})

        if method == "PUT":
            self.forbidden_calls.append(("PUT", path))
            return jresp(405, {"detail": "PUT overwrite disabled in safe test harness."})

        if method == "GET":
            if path == "/api/server/about":
                return jresp(200, {"version": self.server_version})

            if path == "/api/labels":
                if "job_id" in qs:
                    jid = int(qs["job_id"][0])
                    job = self.jobs.get(jid)
                    if job is None:
                        return jresp(404, {"detail": "Job not found"})
                    lbls = self.labels.get(int(job["task_id"]), [])
                    return jresp(200, {"count": len(lbls), "next": None, "results": lbls})
                task_id = int(qs.get("task_id", ["0"])[0])
                lbls = self.labels.get(task_id, [])
                return jresp(200, {"count": len(lbls), "next": None, "results": lbls})

            if path == "/api/jobs":
                filter_tid = int(qs["task_id"][0]) if "task_id" in qs else None
                res_jobs = [
                    j for j in self.jobs.values()
                    if filter_tid is None or int(j["task_id"]) == filter_tid
                ]
                return jresp(200, {"count": len(res_jobs), "next": None, "results": res_jobs})

            parts = [p for p in path.split("/") if p]
            if len(parts) >= 3 and parts[0] == "api" and parts[1] == "jobs":
                jid = int(parts[2])
                if jid not in self.jobs:
                    return jresp(404, {"detail": "Job not found"})
                tid = int(self.jobs[jid]["task_id"])
                if len(parts) == 3:
                    return jresp(200, self.jobs[jid])
                if parts[3] == "data":
                    if len(parts) == 5 and parts[4] == "meta":
                        return jresp(200, self.data_meta[tid])
                    frame_num = int(qs.get("number", ["0"])[0])
                    if qs.get("type", ["frame"])[0] == "context_image":
                        ctx = self.context_images.get((tid, frame_num))
                        if ctx is None:
                            return jresp(404, {"detail": f"Context image {frame_num} missing"})
                        return 200, {"Content-Type": "image/jpeg"}, ctx
                    raw = self.frames.get((tid, frame_num))
                    if raw is None:
                        return jresp(404, {"detail": f"Frame {frame_num} missing"})
                    return 200, {"Content-Type": "application/octet-stream"}, raw
                if len(parts) == 4 and parts[3] == "annotations":
                    with self.lock:
                        return jresp(200, self.annotations[tid])

            if len(parts) >= 3 and parts[0] == "api" and parts[1] == "tasks":
                tid = int(parts[2])
                if tid in self.forbid_task_access:
                    return jresp(403, {"detail": "You do not have permission to perform this action."})
                if tid not in self.tasks:
                    return jresp(404, {"detail": "Task not found"})
                if len(parts) == 3:
                    return jresp(200, self.tasks[tid])
                if parts[3] == "data":
                    if len(parts) == 5 and parts[4] == "meta":
                        return jresp(200, self.data_meta[tid])
                    frame_num = int(qs.get("number", ["0"])[0])
                    if qs.get("type", ["frame"])[0] == "context_image":
                        ctx = self.context_images.get((tid, frame_num))
                        if ctx is None:
                            return jresp(404, {"detail": f"Context image {frame_num} missing"})
                        return 200, {"Content-Type": "image/jpeg"}, ctx
                    raw = self.frames.get((tid, frame_num))
                    if raw is None:
                        return jresp(404, {"detail": f"Frame {frame_num} missing"})
                    return 200, {"Content-Type": "image/jpeg"}, raw
                if parts[3] == "annotations":
                    if tid in self.forbid_task_annotations:
                        return jresp(403, {"detail": "Worker forbidden from task-level annotations"})
                    with self.lock:
                        return jresp(200, self.annotations[tid])

            return jresp(404, {"detail": f"Unhandled GET {path}"})

        if method == "PATCH":
            parts = [p for p in path.split("/") if p]
            is_task_patch = len(parts) == 4 and parts[0] == "api" and parts[1] == "tasks" and parts[3] == "annotations"
            is_job_patch = len(parts) == 4 and parts[0] == "api" and parts[1] == "jobs" and parts[3] == "annotations"
            if is_task_patch or is_job_patch:
                if is_task_patch:
                    tid = int(parts[2])
                    if tid in self.forbid_task_access or tid in self.forbid_task_annotations:
                        return jresp(403, {"detail": "You do not have permission to perform this action."})
                else:
                    jid = int(parts[2])
                    if jid not in self.jobs:
                        return jresp(404, {"detail": "Job not found"})
                    tid = int(self.jobs[jid]["task_id"])
                action = qs.get("action", ["create"])[0]
                body = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}

                with self.lock:
                    self.patch_calls += 1
                    if self.fail_patch_after_calls is not None and self.patch_calls > self.fail_patch_after_calls:
                        return jresp(500, {"detail": "Simulated chunk upload error"})

                    bucket = self.annotations[tid]
                    if action == "create":
                        created_shapes = []
                        for item in body.get("shapes") or []:
                            rec = dict(item)
                            rec["id"] = self.next_id()
                            bucket["shapes"].append(rec)
                            created_shapes.append(rec)
                        created_tracks = []
                        for item in body.get("tracks") or []:
                            rec = dict(item)
                            rec["id"] = self.next_id()
                            bucket["tracks"].append(rec)
                            created_tracks.append(rec)
                        created_tags = []
                        for item in body.get("tags") or []:
                            rec = dict(item)
                            rec["id"] = self.next_id()
                            bucket["tags"].append(rec)
                            created_tags.append(rec)
                        return jresp(
                            200,
                            {
                                "version": 1,
                                "shapes": created_shapes,
                                "tracks": created_tracks,
                                "tags": created_tags,
                            },
                        )

                    if action == "delete":
                        # Mirror real CVAT PatchedLabeledDataSerializer contract: require full annotation objects.
                        for kind, req_fields in (
                            ("shapes", ("label_id", "type", "frame")),
                            ("tracks", ("label_id", "frame", "shapes")),
                            ("tags", ("label_id", "frame")),
                        ):
                            for item in body.get(kind) or []:
                                if not all(k in item for k in req_fields):
                                    return jresp(
                                        400,
                                        {"detail": f"DRF delete for {kind} requires full annotation object fields {req_fields}."},
                                    )
                        del_s = {int(x["id"]) for x in (body.get("shapes") or []) if "id" in x}
                        del_t = {int(x["id"]) for x in (body.get("tracks") or []) if "id" in x}
                        del_g = {int(x["id"]) for x in (body.get("tags") or []) if "id" in x}
                        bucket["shapes"] = [s for s in bucket["shapes"] if int(s["id"]) not in del_s]
                        bucket["tracks"] = [t for t in bucket["tracks"] if int(t["id"]) not in del_t]
                        bucket["tags"] = [g for g in bucket["tags"] if int(g["id"]) not in del_g]
                        return jresp(200, {"version": 1, "shapes": [], "tracks": [], "tags": []})

            return jresp(400, {"detail": f"Unsupported PATCH {path}"})

        return jresp(405, {"detail": f"Method {method} not allowed"})


class MockCVATAdapter(BaseAdapter):
    """Socket-free ``requests`` adapter routing HTTP calls directly to ``MockCVATState``."""

    def __init__(self, state: MockCVATState) -> None:
        super().__init__()
        self.state = state

    def send(
        self,
        request: requests.PreparedRequest,
        stream: bool = False,
        timeout: Any = None,
        verify: bool | str = True,
        cert: Any = None,
        proxies: Any = None,
    ) -> requests.Response:
        body = request.body
        if body is None:
            body_bytes = b""
        elif isinstance(body, str):
            body_bytes = body.encode("utf-8")
        else:
            body_bytes = bytes(body)

        status, hdrs, content = self.state.handle_request(
            request.method or "GET",
            request.url or "/",
            body_bytes,
            headers=dict(request.headers or {}),
        )
        resp = requests.Response()
        resp.status_code = status
        resp.headers = CaseInsensitiveDict(hdrs)
        resp._content = content
        resp.url = request.url or ""
        resp.request = request
        return resp

    def close(self) -> None:
        return None


def _make_handler(state: MockCVATState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            code, hdrs, content = state.handle_request(method, self.path, body)
            self.send_response(code)
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_PUT(self) -> None:  # noqa: N802
            self._dispatch("PUT")

        def do_PATCH(self) -> None:  # noqa: N802
            self._dispatch("PATCH")

    return Handler


class MockCVATServer:
    """Context manager providing a ``transport_adapter`` and ``base_url`` (real HTTP if allowed, else socketless)."""

    def __init__(self, state: Optional[MockCVATState] = None, *, start_http_server: bool = False) -> None:
        self.state = state or MockCVATState()
        self.transport_adapter = MockCVATAdapter(self.state)
        self.base_url = "http://cvat.mock.local"
        self._start_http = start_http_server
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def __enter__(self) -> "MockCVATServer":
        if self._start_http:
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
            self.base_url = f"http://127.0.0.1:{self._server.server_port}"
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
