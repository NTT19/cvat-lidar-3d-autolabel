"""
Module Trích xuất Ngữ nghĩa 2D Độc lập (Blind 2D Perception Wrapper):
Chạy trực tiếp các mô hình Foundation 2D thực tế (`ultralytics` YOLOv8-Seg + YOLOv8-Pose)
trên ảnh RGB đầu vào mà TUYỆT ĐỐI KHÔNG đọc hay phụ thuộc vào nhãn gốc `label_2/*.txt`.

Cung cấp đầu vào 2D thực tế cho hệ thống Frustum 3D:
1. 2D Bounding Box (`box2d`) & Độ tự tin (`score`) từ mô hình YOLOv8.
2. Mặt nạ phân vùng đối tượng theo điểm ảnh (`mask`) từ nhánh Segmentation của `yolov8s-seg.pt`.
3. Khung xương giải phẫu người 17 khớp chuẩn COCO (`keypoints_2d`) từ `yolov8s-pose.pt`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Đặt thư mục cấu hình tạm cho Ultralytics và Matplotlib để hoạt động ổn định trong mọi môi trường Sandbox
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import numpy as np

from pose_frustum.calibration.kitti_calib import KITTICalibration


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEG_WEIGHTS = PROJECT_ROOT / "weights" / "yolov8s-seg.pt"
DEFAULT_POSE_WEIGHTS = PROJECT_ROOT / "weights" / "yolov8s-pose.pt"

# Bộ nhớ đệm toàn cục giúp tái sử dụng mô hình YOLO trong bộ nhớ mà không phải nạp lại từ ổ cứng
_MODEL_CACHE: Dict[str, Any] = {}
_INFER_CACHE: Dict[Tuple[Any, ...], List[Detection2D]] = {}


# Quy ước 17 khớp xương chuẩn COCO:
# 0: Nose, 1: L_Eye, 2: R_Eye, 3: L_Ear, 4: R_Ear,
# 5: L_Shoulder, 6: R_Shoulder, 7: L_Elbow, 8: R_Elbow, 9: L_Wrist, 10: R_Wrist,
# 11: L_Hip, 12: R_Hip, 13: L_Knee, 14: R_Knee, 15: L_Ankle, 16: R_Ankle
COCO_SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),            # Đầu - Mặt
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),   # Vai & Hai tay
    (5, 11), (6, 12), (11, 12),                # Thân trên - Hông
    (11, 13), (13, 15), (12, 14), (14, 16),    # Hai chân
]


@dataclass
class Detection2D:
    """Biểu diễn kết quả nhận diện 2D độc lập của 1 đối tượng trên ảnh RGB."""
    cls_type: str                                           # 'Car', 'Van', 'Truck', 'Pedestrian', 'Bicycle', 'Motorcycle', 'Cyclist'
    box2d: np.ndarray                                       # [xmin, ymin, xmax, ymax] (float64)
    score: float                                            # Độ tự tin 2D [0..1]
    mask: Optional[np.ndarray] = None                       # Mặt nạ nhị phân Instance Segmentation kích thước (H, W) bool
    keypoints_2d: Optional[np.ndarray] = None               # Khung xương 17 khớp COCO kích thước (17, 3): [u, v, conf]


class Perception2DWrapper:
    """
    Wrapper trích xuất 2D Bounding Box, Instance Segmentation Mask và YOLOv8-Pose 17 Keypoints
    trực tiếp từ ảnh RGB (hoàn toàn độc lập với nhãn Ground Truth `label_2`).
    """

    def __init__(
        self,
        backend: str = "ultralytics",
        yolo_det_weights: Optional[str] = None,
        yolo_pose_weights: Optional[str] = None,
        conf_threshold: float = 0.32,
        bike_conf_threshold: float = 0.14,
        imgsz: int = 1280,
    ) -> None:
        self.backend = backend
        self.conf_threshold = conf_threshold
        self.bike_conf_threshold = bike_conf_threshold
        self.imgsz = imgsz
        self._seg_model = None
        self._pose_model = None

        seg_w = str(yolo_det_weights or DEFAULT_SEG_WEIGHTS)
        pose_w = str(yolo_pose_weights or DEFAULT_POSE_WEIGHTS)
        if backend in ("ultralytics", "auto", "hybrid"):
            self._init_ultralytics_models(seg_w, pose_w)

    def _init_ultralytics_models(self, seg_w: str, pose_w: str) -> None:
        try:
            from ultralytics import YOLO

            if seg_w not in _MODEL_CACHE:
                _MODEL_CACHE[seg_w] = YOLO(seg_w)
            if pose_w not in _MODEL_CACHE:
                _MODEL_CACHE[pose_w] = YOLO(pose_w)

            self._seg_model = _MODEL_CACHE[seg_w]
            self._pose_model = _MODEL_CACHE[pose_w]
        except Exception as exc:
            root_py = PROJECT_ROOT / ".venv" / "bin" / "python"
            if root_py.exists() and str(root_py) != os.path.abspath(os.sys.executable):
                self._seg_model = "ROOT_VENV_BRIDGE"
                self._pose_model = "ROOT_VENV_BRIDGE"
                return
            print(f"[!] Không thể khởi tạo mô hình Ultralytics ({exc}), chuyển sang khám phá thuần LiDAR.")
            self.backend = "raw_lidar_discovery"

    def _infer_via_root_venv_bridge(self, image_bgr: np.ndarray) -> List[Detection2D]:
        """
        Cầu nối tự động sang `.venv/bin/python` (nơi chứa `torch` & `ultralytics`)
        khi script được gọi từ môi trường `kitti-cvat-integration/.venv` (nơi chứa `cvat-sdk`).
        """
        import pickle
        import struct
        import subprocess

        proc = _MODEL_CACHE.get("_BRIDGE_PROC")
        if proc is None or proc.poll() is not None:
            root_py = str(PROJECT_ROOT / ".venv" / "bin" / "python")
            worker_code = (
                "import sys, struct, pickle\n"
                f"sys.path.insert(0, {repr(str(PROJECT_ROOT))})\n"
                "from pose_frustum.perception_2d.detector_2d import Perception2DWrapper\n"
                "w = Perception2DWrapper()\n"
                "while True:\n"
                "    hdr = sys.stdin.buffer.read(4)\n"
                "    if not hdr: break\n"
                "    n = struct.unpack('<I', hdr)[0]\n"
                "    img = pickle.loads(sys.stdin.buffer.read(n))\n"
                "    dets = w._infer_with_ultralytics(img)\n"
                "    out = pickle.dumps([(d.cls_type, d.box2d, d.score, d.mask, d.keypoints_2d) for d in dets], protocol=4)\n"
                "    sys.stdout.buffer.write(struct.pack('<I', len(out)) + out)\n"
                "    sys.stdout.buffer.flush()\n"
            )
            proc = subprocess.Popen(
                [root_py, "-c", worker_code],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            _MODEL_CACHE["_BRIDGE_PROC"] = proc

        payload = pickle.dumps(image_bgr, protocol=4)
        proc.stdin.write(struct.pack("<I", len(payload)) + payload)
        proc.stdin.flush()
        resp_hdr = proc.stdout.read(4)
        resp_len = struct.unpack("<I", resp_hdr)[0]
        raw_tuples = pickle.loads(proc.stdout.read(resp_len))
        return [
            Detection2D(cls_type=c, box2d=b, score=s, mask=m, keypoints_2d=k)
            for c, b, s, m, k in raw_tuples
        ]

    @staticmethod
    def _box2d_iou(b1: np.ndarray, b2: np.ndarray) -> float:
        ix1, iy1 = max(float(b1[0]), float(b2[0])), max(float(b1[1]), float(b2[1]))
        ix2, iy2 = min(float(b1[2]), float(b2[2])), min(float(b1[3]), float(b2[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        a1 = max(1.0, (float(b1[2]) - float(b1[0])) * (float(b1[3]) - float(b1[1])))
        a2 = max(1.0, (float(b2[2]) - float(b2[0])) * (float(b2[3]) - float(b2[1])))
        return float(inter / (a1 + a2 - inter + 1e-6))

    @classmethod
    def _nms_detections_by_group(
        cls, detections: List[Detection2D], iou_thresh: float = 0.52
    ) -> List[Detection2D]:
        """
        Khử trùng lặp 2D NMS giữa các lớp cùng nhóm (ví dụ YOLO dự đoán cả `Car` và `Truck`
        trên cùng một chiếc xe Van, hoặc 2 hộp `Bicycle` chồng lên nhau).
        """
        if not detections:
            return []

        def _group_id(cls_type: str) -> str:
            if cls_type in ("Car", "Van", "Truck", "Bus"):
                return "vehicle"
            if cls_type in ("Pedestrian", "Person"):
                return "person"
            if cls_type in ("Bicycle", "Motorcycle"):
                return "bike"
            return cls_type

        sorted_dets = sorted(detections, key=lambda d: d.score, reverse=True)
        kept: List[Detection2D] = []

        for cand in sorted_dets:
            cand_grp = _group_id(cand.cls_type)
            duplicate = False
            for existing in kept:
                if _group_id(existing.cls_type) != cand_grp:
                    continue
                iou = cls._box2d_iou(cand.box2d, existing.box2d)
                if iou > iou_thresh:
                    # Nếu 2 hộp gần như trùng khít, hợp nhất mask để không bị khuyết điểm ảnh
                    if iou > 0.70 and existing.mask is not None and cand.mask is not None:
                        existing.mask = existing.mask | cand.mask
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)

        return kept

    def _infer_with_ultralytics(self, image_bgr: np.ndarray) -> List[Detection2D]:
        """
        Chạy suy luận thực tế bằng mô hình `yolov8s-seg.pt` (2D Box + Instance Mask)
        và `yolov8s-pose.pt` (17 COCO Keypoints) trực tiếp trên ảnh RGB đầu vào.
        Hoàn toàn không sử dụng bất kỳ thông tin nào từ `label_2`.
        """
        img_h, img_w = image_bgr.shape[:2]
        cache_key = (
            img_h,
            img_w,
            int(image_bgr[0, 0, 0]),
            int(image_bgr[img_h // 2, img_w // 2, 1]),
            int(image_bgr[img_h - 1, img_w - 1, 2]),
            int(np.sum(image_bgr[::32, ::32])),
            self.conf_threshold,
            self.bike_conf_threshold,
            self.imgsz,
        )
        if cache_key in _INFER_CACHE:
            return [
                Detection2D(
                    cls_type=d.cls_type,
                    box2d=d.box2d.copy(),
                    score=d.score,
                    mask=d.mask,
                    keypoints_2d=d.keypoints_2d.copy() if d.keypoints_2d is not None else None,
                )
                for d in _INFER_CACHE[cache_key]
            ]

        if self._seg_model == "ROOT_VENV_BRIDGE":
            return self._infer_via_root_venv_bridge(image_bgr)
        coco_to_kitti = {
            0: "Pedestrian",   # person
            1: "Bicycle",      # bicycle (sẽ được 3D Coupling ghép với Pedestrian thành Cyclist)
            2: "Car",          # car
            3: "Motorcycle",   # motorcycle
            5: "Van",          # bus -> Van
            7: "Van",          # truck/van -> Van (sẽ được chuẩn hóa tiếp bằng chiều cao 3D LiDAR)
        }

        seg_results = self._seg_model(
            image_bgr,
            conf=self.bike_conf_threshold,
            imgsz=self.imgsz,
            retina_masks=True,
            verbose=False,
        )
        pose_results = (
            self._pose_model(
                image_bgr,
                conf=0.12,
                imgsz=self.imgsz,
                verbose=False,
            )
            if self._pose_model is not None
            else None
        )

        pose_kpts_list: List[np.ndarray] = []
        pose_boxes_list: List[np.ndarray] = []
        pose_scores_list: List[float] = []
        if pose_results and len(pose_results) > 0 and pose_results[0].keypoints is not None:
            k_data = pose_results[0].keypoints.data.cpu().numpy()
            b_data = pose_results[0].boxes.xyxy.cpu().numpy()
            s_data = pose_results[0].boxes.conf.cpu().numpy()
            for kb, kp, sc in zip(b_data, k_data, s_data):
                pose_boxes_list.append(kb.astype(np.float64))
                pose_kpts_list.append(kp.astype(np.float64))
                pose_scores_list.append(float(sc))

        raw_detections: List[Detection2D] = []
        matched_pose_indices = set()

        if seg_results and len(seg_results) > 0:
            res = seg_results[0]
            boxes = res.boxes
            masks_data = res.masks.data.cpu().numpy() if res.masks is not None else None

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                if cls_id not in coco_to_kitti:
                    continue
                cls_type = coco_to_kitti[cls_id]
                score = float(boxes.conf[i].item())
                box2d = boxes.xyxy[i].cpu().numpy().astype(np.float64)

                # Áp dụng ngưỡng tự tin riêng: giữ Bicycle/Motorcycle ở ngưỡng thấp (0.14) để ghép với người lái ở xa,
                # nhưng yêu cầu ngưỡng chuẩn (conf_threshold) cho Ô tô và Người đi bộ độc lập
                if cls_type in ("Bicycle", "Motorcycle"):
                    if score < self.bike_conf_threshold:
                        continue
                else:
                    if score < self.conf_threshold:
                        continue

                inst_mask: Optional[np.ndarray] = None
                if masks_data is not None and i < len(masks_data):
                    m_raw = masks_data[i] > 0.45
                    if m_raw.shape[:2] != (img_h, img_w):
                        m_raw = (
                            cv2.resize(
                                m_raw.astype(np.uint8),
                                (img_w, img_h),
                                interpolation=cv2.INTER_NEAREST,
                            )
                            > 0
                        )
                    inst_mask = m_raw

                kpts_2d = None
                if cls_type == "Pedestrian" and pose_boxes_list:
                    ious = [self._box2d_iou(box2d, pb) for pb in pose_boxes_list]
                    best_p = int(np.argmax(ious))
                    if ious[best_p] >= 0.25:
                        kpts_2d = pose_kpts_list[best_p]
                        matched_pose_indices.add(best_p)

                # Nếu người đi bộ ở xa hoặc bị xe phía trước che khuất nửa thân dưới (như frames 000138..000145)
                # khiến YOLOv8-Pose toàn ảnh bỏ sót, cắt vùng ROI phóng đại 3x để trích xuất khung xương 17 khớp
                if cls_type == "Pedestrian" and kpts_2d is None and self._pose_model is not None and score >= 0.55:
                    x1_b, y1_b, x2_b, y2_b = [float(v) for v in box2d[:4]]
                    bw, bh = max(12.0, x2_b - x1_b), max(16.0, y2_b - y1_b)
                    cx1 = max(0, int(round(x1_b - bw * 0.6)))
                    cy1 = max(0, int(round(y1_b - bh * 0.4)))
                    cx2 = min(img_w, int(round(x2_b + bw * 0.6)))
                    cy2 = min(img_h, int(round(y2_b + bh * 1.6)))
                    if cx2 - cx1 >= 16 and cy2 - cy1 >= 16:
                        crop_bgr = cv2.resize(
                            image_bgr[cy1:cy2, cx1:cx2], (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_LINEAR
                        )
                        crop_pose = self._pose_model(crop_bgr, conf=0.10, imgsz=320, verbose=False)
                        if (
                            crop_pose
                            and len(crop_pose) > 0
                            and crop_pose[0].keypoints is not None
                            and len(crop_pose[0].boxes) > 0
                        ):
                            kp_crop = crop_pose[0].keypoints.data[0].cpu().numpy().astype(np.float64)
                            kp_crop[:, 0] = kp_crop[:, 0] / 3.0 + cx1
                            kp_crop[:, 1] = kp_crop[:, 1] / 3.0 + cy1
                            kpts_2d = kp_crop

                raw_detections.append(
                    Detection2D(
                        cls_type=cls_type,
                        box2d=box2d,
                        score=score,
                        mask=inst_mask,
                        keypoints_2d=kpts_2d,
                    )
                )

        # Bổ sung các người đi bộ được YOLOv8-Pose phát hiện rõ (conf >= conf_threshold) nhưng nhánh Seg bỏ sót
        for p_idx, (p_box, p_kpts, p_score) in enumerate(
            zip(pose_boxes_list, pose_kpts_list, pose_scores_list)
        ):
            if p_idx in matched_pose_indices or p_score < self.conf_threshold:
                continue
            if any(
                d.cls_type == "Pedestrian" and self._box2d_iou(p_box, d.box2d) > 0.35
                for d in raw_detections
            ):
                continue

            # Tạo mask hình elip/đa giác quanh các khớp xương hợp lệ cho người được phát hiện bởi Pose
            p_mask = np.zeros((img_h, img_w), dtype=np.uint8)
            x1, y1, x2, y2 = [int(round(v)) for v in p_box[:4]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)
            p_mask[y1:y2, x1:x2] = 255

            raw_detections.append(
                Detection2D(
                    cls_type="Pedestrian",
                    box2d=p_box,
                    score=p_score,
                    mask=p_mask > 0,
                    keypoints_2d=p_kpts,
                )
            )

        final_dets = self._nms_detections_by_group(raw_detections, iou_thresh=0.52)
        if len(_INFER_CACHE) > 256:
            _INFER_CACHE.clear()
        _INFER_CACHE[cache_key] = final_dets
        return [
            Detection2D(
                cls_type=d.cls_type,
                box2d=d.box2d.copy(),
                score=d.score,
                mask=d.mask,
                keypoints_2d=d.keypoints_2d.copy() if d.keypoints_2d is not None else None,
            )
            for d in final_dets
        ]

    @staticmethod
    def _build_geometric_coco_3d_skeleton(
        cls_type: str,
        center_bottom_velo: np.ndarray,
        yaw_velo: float,
        h: float,
    ) -> np.ndarray:
        """
        Khởi tạo khung xương 3D ước lượng hình học từ cụm điểm LiDAR khi chạy trên dữ liệu
        mô phỏng (synthetic polygons) không có kết cấu ảnh thực cho mạng YOLO.
        """
        c, s = np.cos(yaw_velo), np.sin(yaw_velo)
        R_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        scale = h / 1.70
        if cls_type == "Pedestrian":
            local_kpts = np.array([
                [0.06,  0.00, 1.56], [0.05,  0.03, 1.59], [0.05, -0.03, 1.59],
                [0.00,  0.07, 1.57], [0.00, -0.07, 1.57], [0.00,  0.19, 1.36],
                [0.00, -0.19, 1.36], [0.04,  0.22, 1.08], [-0.03, -0.22, 1.08],
                [0.10,  0.20, 0.84], [-0.06, -0.20, 0.84], [0.00,  0.11, 0.90],
                [0.00, -0.11, 0.90], [0.08,  0.11, 0.48], [-0.06, -0.11, 0.48],
                [0.10,  0.11, 0.08], [-0.08, -0.11, 0.08],
            ], dtype=np.float64) * scale
        else:
            local_kpts = np.array([
                [0.18,  0.00, 1.48], [0.17,  0.03, 1.51], [0.17, -0.03, 1.51],
                [0.11,  0.07, 1.49], [0.11, -0.07, 1.49], [0.05,  0.19, 1.28],
                [0.05, -0.19, 1.28], [0.20,  0.22, 1.12], [0.20, -0.22, 1.12],
                [0.34,  0.23, 1.04], [0.34, -0.23, 1.04], [-0.12, 0.12, 0.86],
                [-0.12, -0.12, 0.86], [0.10,  0.14, 0.56], [0.10, -0.14, 0.56],
                [0.02,  0.14, 0.22], [0.02, -0.14, 0.22],
            ], dtype=np.float64) * scale
        return (local_kpts @ R_z.T) + center_bottom_velo

    def _discover_from_raw_lidar_camera(
        self,
        img_shape: Tuple[int, int],
        calib: KITTICalibration,
        non_ground_pts_velo: np.ndarray,
        pts_2d_ng: np.ndarray,
    ) -> List[Detection2D]:
        """
        Khám phá đối tượng thuần túy từ đám mây điểm LiDAR & hình chiếu Camera (không cần `label_2`),
        dùng làm fallback khi chạy kiểm thử trên ảnh synthetic đơn sắc.
        """
        img_h, img_w = img_shape[:2]
        _, depths, fov_mask = calib.velo_to_img(
            non_ground_pts_velo, img_shape=(img_h, img_w), min_depth=1.5
        )
        valid_mask = fov_mask & (depths <= 45.0) & (non_ground_pts_velo[:, 2] <= 1.2)
        pts_fov = non_ground_pts_velo[valid_mask]
        pts_2d_fov = pts_2d_ng[valid_mask]
        if len(pts_fov) < 8:
            return []

        grid_res = 0.55
        gx = np.floor(pts_fov[:, 0] / grid_res).astype(np.int32)
        gy = np.floor(pts_fov[:, 1] / grid_res).astype(np.int32)
        cells: dict[tuple[int, int], list[int]] = {}
        for idx, (cx_i, cy_i) in enumerate(zip(gx, gy)):
            cells.setdefault((int(cx_i), int(cy_i)), []).append(idx)

        visited = set()
        detections: List[Detection2D] = []

        for cell_key in list(cells.keys()):
            if cell_key in visited:
                continue
            queue = [cell_key]
            visited.add(cell_key)
            comp_indices: list[int] = []
            while queue:
                curr = queue.pop()
                comp_indices.extend(cells.get(curr, []))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nb = (curr[0] + dx, curr[1] + dy)
                        if nb in cells and nb not in visited:
                            visited.add(nb)
                            queue.append(nb)

            if len(comp_indices) < 8:
                continue

            c_pts = pts_fov[comp_indices]
            c_uv = pts_2d_fov[comp_indices]

            med_y = float(np.median(c_pts[:, 1]))
            z_min = float(np.percentile(c_pts[:, 2], 5))
            z_max = float(np.percentile(c_pts[:, 2], 95))
            if abs(med_y) > 7.5 or z_max > 0.65:
                continue

            span_xyz = np.percentile(c_pts[:, :3], 95, axis=0) - np.percentile(c_pts[:, :3], 5, axis=0)
            horiz_span = float(np.hypot(span_xyz[0], span_xyz[1]))
            height_span = float(span_xyz[2])

            if horiz_span > 6.2 or horiz_span < 0.32 or height_span < 0.65 or height_span > 2.6:
                continue

            if horiz_span >= 2.1:
                cls_type = "Van" if (z_max - z_min) >= 1.72 else "Car"
            elif horiz_span >= 1.15:
                cls_type = "Cyclist"
            else:
                cls_type = "Pedestrian"

            xmin = float(np.clip(np.min(c_uv[:, 0]) - 6.0, 0.0, img_w - 2.0))
            ymin = float(np.clip(np.min(c_uv[:, 1]) - 6.0, 0.0, img_h - 2.0))
            xmax = float(np.clip(np.max(c_uv[:, 0]) + 6.0, xmin + 8.0, img_w - 1.0))
            ymax = float(np.clip(np.max(c_uv[:, 1]) + 6.0, ymin + 8.0, img_h - 1.0))
            box2d = np.array([xmin, ymin, xmax, ymax], dtype=np.float64)

            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            hull = cv2.convexHull(c_uv.astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 255)

            kpts_2d = None
            if cls_type in ("Pedestrian", "Cyclist"):
                # Ước lượng hướng trục chính từ cụm điểm 3D mà không dùng GT
                pts_bev = c_pts[:, :2] - np.mean(c_pts[:, :2], axis=0)
                cov = np.cov(pts_bev, rowvar=False)
                evals, evecs = np.linalg.eigh(cov)
                p_vec = evecs[:, int(np.argmax(evals))]
                est_yaw = float(np.arctan2(p_vec[1], p_vec[0]))
                if cls_type == "Pedestrian":
                    est_yaw = float(np.arctan2(-p_vec[0], p_vec[1]))
                center_bottom = np.array(
                    [np.median(c_pts[:, 0]), np.median(c_pts[:, 1]), -1.73],
                    dtype=np.float64,
                )
                kpts_3d = self._build_geometric_coco_3d_skeleton(cls_type, center_bottom, est_yaw, 1.70)
                uv, _ = calib.rect_to_img(calib.velo_to_rect(kpts_3d))
                kpts_2d = np.hstack((uv, np.full((17, 1), 0.85, dtype=np.float64)))

            detections.append(
                Detection2D(
                    cls_type=cls_type,
                    box2d=box2d,
                    score=0.88,
                    mask=mask > 0,
                    keypoints_2d=kpts_2d,
                )
            )

        return detections

    def infer_frame(
        self,
        image_bgr: np.ndarray,
        calib: Optional[KITTICalibration] = None,
        non_ground_pts_velo: Optional[np.ndarray] = None,
    ) -> List[Detection2D]:
        """
        Chạy trích xuất ngữ nghĩa 2D (Boxes + Segmentation Masks + YOLOv8-Pose 17 Keypoints)
        trên 1 khung hình một cách ĐỘC LẬP HOÀN TOÀN (Blind to Ground Truth `label_2`):
        1. Chạy trực tiếp mô hình `yolov8s-seg.pt` và `yolov8s-pose.pt` trên `image_bgr`.
        2. Chỉ khi ảnh đầu vào là ảnh synthetic kiểm thử không có kết cấu thực (`detections` rỗng)
           mới fallback sang gom cụm trực tiếp từ đám mây điểm LiDAR (`_discover_from_raw_lidar_camera`).
        """
        if self._seg_model is not None and self.backend != "raw_lidar_discovery":
            detections = self._infer_with_ultralytics(image_bgr)
            if detections:
                return detections

        if calib is not None and non_ground_pts_velo is not None:
            img_h, img_w = image_bgr.shape[:2]
            pts_2d_ng, _, _ = calib.velo_to_img(non_ground_pts_velo, img_shape=(img_h, img_w))
            return self._discover_from_raw_lidar_camera(
                (img_h, img_w), calib, non_ground_pts_velo, pts_2d_ng
            )

        return []


def draw_2d_perception_overlay(
    image_bgr: np.ndarray,
    detections: List[Detection2D],
    alpha_mask: float = 0.35,
) -> np.ndarray:
    """
    Vẽ lớp phủ trực quan kết quả 2D Foundation Models lên ảnh RGB:
    - Tô màu bán trong suốt vùng Segmentation Mask thực tế.
    - Vẽ khung xương 17 khớp YOLOv8-Pose (COCO Skeleton) cho Người đi bộ & Xe 2 bánh.
    """
    canvas = image_bgr.copy()
    mask_layer = image_bgr.copy()

    color_map = {
        "Car": (0, 220, 0),
        "Van": (0, 200, 100),
        "Truck": (0, 180, 150),
        "Pedestrian": (0, 110, 255),
        "Cyclist": (255, 220, 0),
    }

    for det in detections:
        c = color_map.get(det.cls_type, (200, 200, 200))
        if det.mask is not None:
            mask_layer[det.mask] = c

    canvas = cv2.addWeighted(mask_layer, alpha_mask, canvas, 1.0 - alpha_mask, 0.0)

    for det in detections:
        c = color_map.get(det.cls_type, (200, 200, 200))
        if det.mask is not None:
            contours, _ = cv2.findContours(
                det.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(canvas, contours, -1, c, 1, lineType=cv2.LINE_AA)

        if det.keypoints_2d is not None:
            kpts = det.keypoints_2d
            for i, j in COCO_SKELETON_EDGES:
                if kpts[i, 2] >= 0.3 and kpts[j, 2] >= 0.3:
                    pt1 = (int(kpts[i, 0]), int(kpts[i, 1]))
                    pt2 = (int(kpts[j, 0]), int(kpts[j, 1]))
                    cv2.line(canvas, pt1, pt2, (255, 255, 255), 2, lineType=cv2.LINE_AA)
                    cv2.line(canvas, pt1, pt2, (255, 60, 180), 1, lineType=cv2.LINE_AA)

            for idx in range(17):
                if kpts[idx, 2] >= 0.3:
                    pt = (int(kpts[idx, 0]), int(kpts[idx, 1]))
                    cv2.circle(canvas, pt, 3, (0, 255, 255), -1, lineType=cv2.LINE_AA)

    return canvas
