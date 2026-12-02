#!/usr/bin/env python3
"""Tune Auto QC thresholds on a CVAT job with synthetic errors.

Treats the job's current annotations as correct, injects known errors (wrong size, box
moved up/down, duplicate, 180-degree flip inside a track), runs QC and prints recall per
error kind and the false-alarm rate for a grid of thresholds.

    python scripts/qc_tune.py --job-id 49            # sweep, with ground check
    python scripts/qc_tune.py --job-id 55 --no-ground --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_settings  # noqa: E402
from app.cvat.client import CVATClient  # noqa: E402
from app.modules.lidar_3d.qc_rules import QCConfig, boxes_from_cvat_annotations, run_qc  # noqa: E402
from app.modules.lidar_3d.qc_tuning import ERROR_KINDS, sweep  # noqa: E402
from app.pipeline.qc_service import _points_from_frame_bytes  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job-id", type=int, required=True)
    ap.add_argument("--no-ground", action="store_true", help="skip the floating/sunk rule (no point cloud download)")
    ap.add_argument("--rate", type=float, default=0.08, help="share of boxes injected per error kind")
    ap.add_argument("--json", type=Path, default=None, help="also write the results to this file")
    args = ap.parse_args()

    s = load_settings(root_dir=PROJECT_ROOT)
    client = CVATClient(s.cvat_host, username=s.cvat_username, password=s.cvat_password,
                        token=s.cvat_token, org=s.cvat_org, verify_ssl=s.cvat_verify_ssl)
    try:
        names = {int(l["id"]): str(l["name"]) for l in client.get_job_labels(args.job_id)}
        boxes = boxes_from_cvat_annotations(client.get_job_annotations(args.job_id), names)
        points_fn = None
        if not args.no_ground:
            cache = {f: _points_from_frame_bytes(client.download_job_frame(args.job_id, f))
                     for f in sorted({b.frame for b in boxes})}
            points_fn = cache.get
    finally:
        client.close()

    print(f"Job #{args.job_id}: {len(boxes)} boxes, {len({b.frame for b in boxes})} frames, "
          f"{len({b.track_id for b in boxes if b.track_id is not None})} tracks")
    base = run_qc(boxes, points_fn, QCConfig()).to_dict()
    print(f"Issues on the job as it is (real mistakes or false alarms): {len(base['issues'])} "
          f"{base['by_rule']}")

    rows = sweep(boxes, points_fn, rate=args.rate)
    header = f"{'gap m':>6} {'dupIoU':>6} " + " ".join(f"{k:>9}" for k in ERROR_KINDS) + f" {'false%':>7} {'#FA':>5}"
    print(header)
    print("-" * len(header))
    for r in rows:
        rec = " ".join("      n/a" if r["recall"][k] is None else f"{100 * r['recall'][k]:8.0f}%" for k in ERROR_KINDS)
        print(f"{r['float_gap_review_m']:6.2f} {r['duplicate_iou_review']:6.2f} {rec} "
              f"{100 * r['false_alarm_rate']:6.1f}% {r['new_false_alarms']:5.1f}")
    if args.json:
        args.json.write_text(json.dumps({"job_id": args.job_id, "baseline": base, "sweep": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
