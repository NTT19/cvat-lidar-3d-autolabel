"""Bounded JPEG annotation preview renderer (caps pre-rendered frames at <= 20)."""

from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np

from app.core.enums import ShapeType
from app.core.ir import CanonicalShape, CanonicalTag, CanonicalTrack, IRRecord
from app.cvat.merger import decode_cvat_rle_to_mask

MAX_PRE_RENDERED_PREVIEWS = 20

# COCO 17 skeleton edges for clean visual overlay
_COCO_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def _color_for_label(label: str) -> tuple[int, int, int]:
    h = (abs(hash(label)) % 360) / 360.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def select_preview_frames(frame_indices: Sequence[int], limit: int = MAX_PRE_RENDERED_PREVIEWS) -> List[int]:
    """Select at most ``limit`` evenly spaced frame indices for bounded gallery previews."""
    if len(frame_indices) <= limit:
        return list(frame_indices)
    step = len(frame_indices) / float(limit)
    picked: List[int] = []
    seen = set()
    for i in range(limit):
        idx = frame_indices[min(len(frame_indices) - 1, int(round(i * step)))]
        if idx not in seen:
            seen.add(idx)
            picked.append(idx)
    return picked


def render_frame_preview_bytes(
    image_path: Path,
    records: Iterable[IRRecord],
    frame_idx: int,
    *,
    max_width: int = 1280,
) -> Optional[bytes]:
    """Render overlay annotations onto a JPEG frame and return encoded JPEG bytes."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]

    for rec in records:
        color = _color_for_label(rec.label)
        if isinstance(rec, CanonicalTag) and rec.frame == frame_idx:
            cv2.putText(
                img,
                f"TAG: {rec.label}",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2,
                cv2.LINE_AA,
            )
            continue

        if isinstance(rec, CanonicalTrack):
            for kf in rec.keyframes:
                if kf.frame == frame_idx and not kf.outside and len(kf.points) >= 4:
                    x1, y1, x2, y2 = [int(round(v)) for v in kf.points[:4]]
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        img,
                        f"{rec.label} #{rec.track_key}",
                        (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                        cv2.LINE_AA,
                    )
            continue

        if not isinstance(rec, CanonicalShape) or rec.frame != frame_idx:
            continue

        if rec.shape_type == ShapeType.RECTANGLE and len(rec.points) >= 4:
            x1, y1, x2, y2 = [int(round(v)) for v in rec.points[:4]]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                img,
                f"{rec.label} ({rec.confidence:.2f})",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        elif rec.shape_type == ShapeType.POLYGON and len(rec.points) >= 6:
            pts = np.array(rec.points, dtype=np.int32).reshape(-1, 2)
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], color)
            img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
            cv2.polylines(img, [pts], True, color, 2)
            cv2.putText(img, rec.label, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        elif rec.shape_type == ShapeType.POLYLINE and len(rec.points) >= 4:
            pts = np.array(rec.points, dtype=np.int32).reshape(-1, 2)
            cv2.polylines(img, [pts], False, color, 3)
        elif rec.shape_type == ShapeType.POINTS and len(rec.points) >= 2:
            pts = np.array(rec.points, dtype=np.int32).reshape(-1, 2)
            for px, py in pts:
                cv2.circle(img, (int(px), int(py)), 4, color, -1)
        elif rec.shape_type == ShapeType.MASK and len(rec.points) >= 5:
            try:
                mask = decode_cvat_rle_to_mask(rec.points, width=w, height=h)
                overlay = img.copy()
                overlay[mask] = color
                img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
            except Exception:
                pass
        elif rec.shape_type == ShapeType.SKELETON and rec.elements:
            pts_xy: List[tuple[int, int, bool]] = []
            for el in rec.elements:
                if len(el.points) >= 2:
                    px, py = int(round(el.points[0])), int(round(el.points[1]))
                    pts_xy.append((px, py, el.outside))
                    if not el.outside:
                        cv2.circle(img, (px, py), 4, (0, 220, 255) if el.occluded else color, -1)
            if len(pts_xy) >= 17:
                for a, b in _COCO_EDGES:
                    if not pts_xy[a][2] and not pts_xy[b][2]:
                        cv2.line(img, pts_xy[a][:2], pts_xy[b][:2], color, 2)

    if w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, max(1, int(round(h * scale)))))

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    return buf.tobytes()
