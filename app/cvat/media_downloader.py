"""Concurrent CVAT frame downloader with OpenCV verification and cancellation support."""

from __future__ import annotations

import base64
import io
import logging
import re
import shutil
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from app.core.exceptions import CancelledError
from app.cvat.client import CVATClient

logger = logging.getLogger(__name__)

POINTCLOUD_EXTENSIONS = (".pcd", ".bin", ".ply", ".las", ".laz")


def _resolve_pointcloud_ext(frame_name: Optional[str], raw: Optional[bytes] = None) -> str:
    if frame_name:
        suffix = Path(frame_name).suffix.lower()
        if suffix in POINTCLOUD_EXTENSIONS:
            return suffix
    if raw:
        head = raw[:128]
        if b"# .PCD" in head or head.startswith(b"VERSION "):
            return ".pcd"
        if head.startswith(b"ply\n") or head.startswith(b"ply\r\n"):
            return ".ply"
    return ".bin"


def _decode_context_image_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    """Decode CVAT 3D ``context_image`` payload (raw image, ZIP archive, or base64)."""
    if not raw_bytes:
        return None
    data = raw_bytes
    if data[:4] != b"PK\x03\x04" and data.lstrip()[:5] == b"UEsDB":
        try:
            data = base64.b64decode(data.strip())
        except Exception:
            pass
    if data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                for name in sorted(zf.namelist()):
                    if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                        arr = np.frombuffer(zf.read(name), dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is not None:
                            return img
        except Exception:
            return None
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        decoded_b64 = base64.b64decode(data.strip())
        arr = np.frombuffer(decoded_b64, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _decode_all_context_images(raw_bytes: bytes) -> List[Tuple[str, np.ndarray]]:
    """Decode all images from a CVAT 3D ``context_image`` payload (ZIP archive or single image)."""
    if not raw_bytes:
        return []
    data = raw_bytes
    if data[:4] != b"PK\x03\x04" and data.lstrip()[:5] == b"UEsDB":
        try:
            data = base64.b64decode(data.strip())
        except Exception:
            pass
    if data[:4] == b"PK\x03\x04":
        decoded_list: List[Tuple[str, np.ndarray]] = []
        try:
            with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                for name in sorted(zf.namelist()):
                    if name.endswith("/") or "__MACOSX" in name:
                        continue
                    if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                        arr = np.frombuffer(zf.read(name), dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is not None and img.size > 0:
                            decoded_list.append((Path(name).stem, img))
        except Exception:
            return []
        return decoded_list

    single = _decode_context_image_bytes(data)
    if single is not None and single.size > 0:
        return [("context", single)]
    return []


@dataclass
class FrameDownloadResult:
    """Result of downloading and validating one frame from CVAT."""

    frame: int
    path: Optional[Path]
    width: int = 0
    height: int = 0
    error: Optional[str] = None
    context_image_path: Optional[Path] = None
    context_image_paths: Dict[str, Path] = field(default_factory=dict)


class MediaDownloader:
    """Downloads active CVAT frames concurrently while respecting cancellation."""

    def __init__(self, client: CVATClient, *, max_workers: int = 4) -> None:
        self.client = client
        self.max_workers = max(1, min(int(max_workers), 8))

    def _download_one(
        self,
        task_id: int,
        frame_idx: int,
        frames_dir: Path,
        quality: str,
        cancel_event: Optional[threading.Event],
        *,
        job_id: Optional[int] = None,
        use_job_endpoint: bool = False,
        is_pointcloud: bool = False,
        frame_name: Optional[str] = None,
    ) -> FrameDownloadResult:
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Download cancelled before frame fetch.")

        if is_pointcloud:
            preferred_ext = _resolve_pointcloud_ext(frame_name)
            ctx_cached = frames_dir / f"frame_{frame_idx:06d}_context.jpg"
            prefix = f"frame_{frame_idx:06d}_context_"
            ctx_multi = {
                p.stem[len(prefix) :]: p
                for p in sorted(frames_dir.glob(f"{prefix}*.jpg"))
                if p.is_file() and p.stat().st_size > 0
            }
            for ext in (preferred_ext, *POINTCLOUD_EXTENSIONS):
                cached_pc = frames_dir / f"frame_{frame_idx:06d}{ext}"
                if cached_pc.is_file() and cached_pc.stat().st_size > 0:
                    return FrameDownloadResult(
                        frame=frame_idx,
                        path=cached_pc,
                        width=0,
                        height=0,
                        context_image_path=ctx_cached if (ctx_cached.is_file() and ctx_cached.stat().st_size > 0) else None,
                        context_image_paths=ctx_multi,
                    )
        else:
            existing_jpg = frames_dir / f"frame_{frame_idx:06d}.jpg"
            existing_png = frames_dir / f"frame_{frame_idx:06d}.png"
            for cached in (existing_png, existing_jpg):
                if cached.is_file() and cached.stat().st_size > 0:
                    img = cv2.imread(str(cached), cv2.IMREAD_COLOR)
                    if img is not None:
                        h, w = img.shape[:2]
                        return FrameDownloadResult(frame=frame_idx, path=cached, width=w, height=h)

        try:
            if use_job_endpoint and job_id is not None:
                raw = self.client.download_job_frame(job_id, frame_idx, quality=quality)
            else:
                try:
                    raw = self.client.download_frame(task_id, frame_idx, quality=quality)
                except PermissionError:
                    if job_id is None:
                        raise
                    raw = self.client.download_job_frame(job_id, frame_idx, quality=quality)
        except Exception as exc:
            return FrameDownloadResult(
                frame=frame_idx,
                path=None,
                error=f"Download failed for frame {frame_idx}: {exc}",
            )

        if not raw:
            return FrameDownloadResult(
                frame=frame_idx,
                path=None,
                error=f"Empty frame payload returned for frame {frame_idx}.",
            )

        if is_pointcloud:
            ext = _resolve_pointcloud_ext(frame_name, raw)
            out_path = frames_dir / f"frame_{frame_idx:06d}{ext}"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(raw)
            ctx_path: Optional[Path] = None
            ctx_paths: Dict[str, Path] = {}
            try:
                if use_job_endpoint and job_id is not None:
                    raw_ctx = self.client.download_job_context_image(job_id, frame_idx)
                else:
                    try:
                        raw_ctx = self.client.download_context_image(task_id, frame_idx)
                    except PermissionError:
                        raw_ctx = (
                            self.client.download_job_context_image(job_id, frame_idx)
                            if job_id is not None
                            else None
                        )
                if raw_ctx:
                    for stem, ctx_img in _decode_all_context_images(raw_ctx):
                        ok_enc, buf_enc = cv2.imencode(".jpg", ctx_img)
                        if not ok_enc:
                            continue
                        safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", stem).strip("_") or "context"
                        jpg_bytes = buf_enc.tobytes()
                        if ctx_path is None:
                            ctx_path = frames_dir / f"frame_{frame_idx:06d}_context.jpg"
                            ctx_path.write_bytes(jpg_bytes)
                        named_path = frames_dir / f"frame_{frame_idx:06d}_context_{safe_stem}.jpg"
                        named_path.write_bytes(jpg_bytes)
                        ctx_paths[safe_stem] = named_path
            except Exception as exc:
                logger.debug("Optional context_image unavailable for 3D frame %s: %s", frame_idx, exc)
            return FrameDownloadResult(
                frame=frame_idx,
                path=out_path,
                width=0,
                height=0,
                context_image_path=ctx_path,
                context_image_paths=ctx_paths,
            )

        arr = np.frombuffer(raw, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is None or decoded.size == 0:
            return FrameDownloadResult(
                frame=frame_idx,
                path=None,
                error=f"Corrupt or undecodable image payload for frame {frame_idx}.",
            )

        h, w = decoded.shape[:2]
        ext = ".png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
        out_path = frames_dir / f"frame_{frame_idx:06d}{ext}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
        return FrameDownloadResult(frame=frame_idx, path=out_path, width=w, height=h)

    def download_frames(
        self,
        task_id: int,
        frame_indices: Iterable[int],
        workspace_dir: Path,
        *,
        quality: str = "original",
        cancel_event: Optional[threading.Event] = None,
        on_frame_done: Optional[Callable[[FrameDownloadResult], None]] = None,
        job_id: Optional[int] = None,
        use_job_endpoint: bool = False,
        is_pointcloud: bool = False,
        frame_names: Optional[Dict[int, str]] = None,
    ) -> Dict[int, FrameDownloadResult]:
        """Download frames concurrently with bounded worker pool and validation."""
        frames_dir = workspace_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        indices = list(frame_indices)
        results: Dict[int, FrameDownloadResult] = {}

        if not indices:
            return results

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(
                    self._download_one,
                    task_id,
                    idx,
                    frames_dir,
                    quality,
                    cancel_event,
                    job_id=job_id,
                    use_job_endpoint=use_job_endpoint,
                    is_pointcloud=is_pointcloud,
                    frame_name=(frame_names or {}).get(idx),
                ): idx
                for idx in indices
            }
            for fut in as_completed(futures):
                if cancel_event is not None and cancel_event.is_set():
                    for pending in futures:
                        pending.cancel()
                    raise CancelledError("Download cancelled by user.")
                idx = futures[fut]
                try:
                    res = fut.result()
                except CancelledError:
                    raise
                except Exception as exc:
                    res = FrameDownloadResult(frame=idx, path=None, error=str(exc))
                results[idx] = res
                if on_frame_done is not None:
                    on_frame_done(res)

        return results

    @staticmethod
    def cleanup_task_images(workspace_dir: Path) -> None:
        """Delete temporary cached frame images in ``workspace_dir / 'frames'``."""
        frames_dir = workspace_dir / "frames"
        if frames_dir.exists():
            shutil.rmtree(frames_dir, ignore_errors=True)
