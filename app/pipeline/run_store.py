"""Workspace artifact and streaming JSONL prediction storage per auto-labeling run."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from pydantic import TypeAdapter

from app.core.ir import IRRecord, UploadReceipt

_IR_ADAPTER: TypeAdapter[IRRecord] = TypeAdapter(IRRecord)


class RunStore:
    """Manages isolated per-job workspaces under ``workspaces/`` and streams ``predictions.jsonl``."""

    def __init__(self, workspaces_dir: Path) -> None:
        self.workspaces_dir = workspaces_dir
        self.workspaces_dir.mkdir(parents=True, exist_ok=True)

    def create_job_dir(self, task_id: int, job_id: Optional[str] = None) -> tuple[str, Path]:
        jid = job_id or f"run_{uuid.uuid4().hex[:10]}"
        wdir = self.workspaces_dir / f"task_{task_id}_{jid}"
        wdir.mkdir(parents=True, exist_ok=True)
        (wdir / "previews").mkdir(exist_ok=True)
        return jid, wdir

    def predictions_path(self, workspace_dir: Path) -> Path:
        return workspace_dir / "predictions.jsonl"

    def append_records(self, workspace_dir: Path, records: List[IRRecord]) -> None:
        """Append IR predictions cleanly as newline-delimited JSON without keeping all objects in RAM."""
        if not records:
            return
        pred_file = self.predictions_path(workspace_dir)
        with pred_file.open("a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(rec.model_dump_json() + "\n")

    def iter_records(self, workspace_dir: Path) -> Iterator[IRRecord]:
        """Stream IR predictions lazily from ``predictions.jsonl``."""
        pred_file = self.predictions_path(workspace_dir)
        if not pred_file.is_file():
            return
        with pred_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                yield _IR_ADAPTER.validate_json(line)

    def read_frame_records(self, workspace_dir: Path, frame_idx: int) -> List[IRRecord]:
        """Filter records matching ``frame_idx`` without materializing every record unnecessarily."""
        matched: List[IRRecord] = []
        for rec in self.iter_records(workspace_dir):
            rec_frame = getattr(rec, "frame", None)
            if rec_frame == frame_idx:
                matched.append(rec)
            elif hasattr(rec, "keyframes"):
                for kf in rec.keyframes:  # type: ignore[attr-defined]
                    if kf.frame == frame_idx and not kf.outside:
                        matched.append(rec)
                        break
        return matched

    def save_json(self, workspace_dir: Path, filename: str, data: Dict) -> Path:
        out = workspace_dir / filename
        out.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return out

    def load_latest_receipt(self, workspace_dir: Path) -> Optional[UploadReceipt]:
        path = workspace_dir / "latest_upload_receipt.json"
        if not path.is_file():
            return None
        return UploadReceipt.model_validate_json(path.read_text(encoding="utf-8"))
