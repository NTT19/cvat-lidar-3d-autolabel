"""
Module Đánh giá Độ chính xác Không gian 3D (Evaluation Metrics):
- BEV IoU (Rotated Bird's-Eye-View Intersection over Union)
- 3D IoU (3D Oriented Bounding Box Intersection over Union)
- mAOE (mean Average Orientation Error - Sai số góc xoay Yaw tính bằng độ [0..180°])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import cv2
import numpy as np


def _bev_intersection_area(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """
    Tính diện tích phần giao nhau trên mặt phẳng ngang BEV (X, Y) giữa 2 hộp xoay 3D
    bằng thuật toán cắt đa giác chính xác của OpenCV (cv2.rotatedRectangleIntersection).
    Mỗi hộp có định dạng: [cx, cy, cz, l, w, h, yaw_rad].
    """
    cx_a, cy_a, _, l_a, w_a, _, yaw_a = [float(x) for x in box_a[:7]]
    cx_b, cy_b, _, l_b, w_b, _, yaw_b = [float(x) for x in box_b[:7]]

    rect_a = ((cx_a, cy_a), (l_a, w_a), float(np.rad2deg(yaw_a)))
    rect_b = ((cx_b, cy_b), (l_b, w_b), float(np.rad2deg(yaw_b)))

    ret, inter_pts = cv2.rotatedRectangleIntersection(rect_a, rect_b)
    if ret == cv2.INTERSECT_NONE or inter_pts is None or len(inter_pts) < 3:
        return 0.0

    # Sắp xếp các đỉnh đa giác giao nhau theo chiều kim đồng hồ bằng convexHull để tính diện tích chuẩn
    hull = cv2.convexHull(inter_pts.astype(np.float32), returnPoints=True)
    return float(cv2.contourArea(hull))


def compute_bev_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """
    Tính chỉ số BEV IoU trong đoạn [0, 1] giữa 2 hộp 3D [cx, cy, cz, l, w, h, yaw].
    """
    inter_area = _bev_intersection_area(box_a, box_b)
    if inter_area <= 0.0:
        return 0.0

    area_a = float(box_a[3] * box_a[4])
    area_b = float(box_b[3] * box_b[4])
    union_area = area_a + area_b - inter_area
    if union_area <= 1e-8:
        return 0.0
    return float(np.clip(inter_area / union_area, 0.0, 1.0))


def compute_3d_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """
    Tính chỉ số 3D IoU chính xác trong đoạn [0, 1] giữa 2 hộp 3D xoay quanh trục Z.
    Công thức:
        Vol_inter = Area_inter_BEV * Height_inter_Z
        IoU_3D    = Vol_inter / (Vol_A + Vol_B - Vol_inter)
    """
    inter_area = _bev_intersection_area(box_a, box_b)
    if inter_area <= 0.0:
        return 0.0

    za_min = float(box_a[2] - box_a[5] / 2.0)
    za_max = float(box_a[2] + box_a[5] / 2.0)
    zb_min = float(box_b[2] - box_b[5] / 2.0)
    zb_max = float(box_b[2] + box_b[5] / 2.0)

    inter_h = max(0.0, min(za_max, zb_max) - max(za_min, zb_min))
    if inter_h <= 0.0:
        return 0.0

    inter_vol = inter_area * inter_h
    vol_a = float(box_a[3] * box_a[4] * box_a[5])
    vol_b = float(box_b[3] * box_b[4] * box_b[5])
    union_vol = vol_a + vol_b - inter_vol
    if union_vol <= 1e-8:
        return 0.0
    return float(np.clip(inter_vol / union_vol, 0.0, 1.0))


def compute_orientation_error_deg(yaw_pred: float, yaw_gt: float) -> Tuple[float, float]:
    """
    Tính sai số góc xoay Yaw (đơn vị: Độ):
    1. heading_err_deg [0..180°]: Sai số hướng có xét chiều đầu-đuôi (bắt lỗi lật ngược 180°).
    2. axis_err_deg    [0..90°]:  Sai số phương trục chính không xét chiều đầu-đuôi.
    """
    diff = float(np.arctan2(np.sin(yaw_pred - yaw_gt), np.cos(yaw_pred - yaw_gt)))
    heading_err_deg = abs(float(np.rad2deg(diff)))
    axis_err_deg = min(heading_err_deg, 180.0 - heading_err_deg)
    return heading_err_deg, axis_err_deg


@dataclass
class ClassEvalSummary:
    """Thống kê kết quả đánh giá trên 1 lớp đối tượng (Car / Pedestrian / Cyclist)."""
    cls_type: str
    num_gt: int = 0
    bev_ious: List[float] = field(default_factory=list)
    ious_3d: List[float] = field(default_factory=list)
    heading_errors_deg: List[float] = field(default_factory=list)
    axis_errors_deg: List[float] = field(default_factory=list)
    iou_threshold: float = 0.5

    @property
    def mean_bev_iou(self) -> float:
        return float(np.mean(self.bev_ious)) if self.bev_ious else 0.0

    @property
    def mean_3d_iou(self) -> float:
        return float(np.mean(self.ious_3d)) if self.ious_3d else 0.0

    @property
    def recall_3d(self) -> float:
        if self.num_gt == 0:
            return 0.0
        hits = sum(1 for v in self.ious_3d if v >= self.iou_threshold)
        return 100.0 * hits / self.num_gt

    @property
    def mAOE_deg(self) -> float:
        """Sai số góc xoay có hướng trung bình (mean Average Orientation Error - độ)."""
        return float(np.mean(self.heading_errors_deg)) if self.heading_errors_deg else 180.0

    @property
    def mean_axis_err_deg(self) -> float:
        """Sai số trục chính không xét lật 180 độ (độ)."""
        return float(np.mean(self.axis_errors_deg)) if self.axis_errors_deg else 90.0


def evaluate_dataset_predictions(
    all_gt_boxes_by_frame: List[List[Tuple[str, np.ndarray]]],
    all_pred_boxes_by_frame: List[List[Tuple[str, np.ndarray]]],
    classes: Tuple[str, ...] = ("Car", "Pedestrian", "Cyclist"),
) -> Dict[str, ClassEvalSummary]:
    """
    So khớp cặp (Matching) giữa các hộp 3D dự đoán và hộp 3D Ground Truth trên toàn bộ tập dữ liệu,
    sau đó tổng hợp các chỉ số BEV IoU, 3D IoU, Recall@IoU và mAOE (độ) cho từng lớp.
    """
    thresholds = {"Car": 0.50, "Pedestrian": 0.25, "Cyclist": 0.25}
    summaries: Dict[str, ClassEvalSummary] = {
        c: ClassEvalSummary(cls_type=c, iou_threshold=thresholds.get(c, 0.25))
        for c in classes
    }

    for gt_list, pred_list in zip(all_gt_boxes_by_frame, all_pred_boxes_by_frame):
        for cls_name in classes:
            if cls_name == "Car" and "Van" not in classes:
                gt_cls = [b for c, b in gt_list if c in ("Car", "Van")]
                pred_cls = [b for c, b in pred_list if c in ("Car", "Van")]
            else:
                gt_cls = [b for c, b in gt_list if c == cls_name]
                pred_cls = [b for c, b in pred_list if c == cls_name]

            summary = summaries[cls_name]
            summary.num_gt += len(gt_cls)

            used_preds = set()
            for gt_box in gt_cls:
                best_idx = -1
                best_dist = float("inf")
                for p_idx, pred_box in enumerate(pred_cls):
                    if p_idx in used_preds:
                        continue
                    dist = float(np.linalg.norm(gt_box[:2] - pred_box[:2]))
                    if dist < best_dist and dist < 3.0:
                        best_dist = dist
                        best_idx = p_idx

                if best_idx >= 0:
                    used_preds.add(best_idx)
                    matched_pred = pred_cls[best_idx]
                    b_iou = compute_bev_iou(matched_pred, gt_box)
                    iou_3d = compute_3d_iou(matched_pred, gt_box)
                    h_err, a_err = compute_orientation_error_deg(float(matched_pred[6]), float(gt_box[6]))

                    summary.bev_ious.append(b_iou)
                    summary.ious_3d.append(iou_3d)
                    summary.heading_errors_deg.append(h_err)
                    summary.axis_errors_deg.append(a_err)
                else:
                    summary.bev_ious.append(0.0)
                    summary.ious_3d.append(0.0)

    return summaries


def evaluate_stratified_by_distance(
    all_gt_boxes_by_frame: List[List[Tuple[str, np.ndarray]]],
    all_pred_boxes_by_frame: List[List[Tuple[str, np.ndarray]]],
    distance_bins: Tuple[Tuple[str, float, float], ...] = (
        ("Near (0-15m)", 0.0, 15.0),
        ("Medium (15-25m)", 15.0, 25.0),
        ("Far (>25m)", 25.0, 100.0),
    ),
    classes: Tuple[str, ...] = ("Car", "Pedestrian", "Cyclist"),
) -> Dict[str, Dict[str, ClassEvalSummary]]:
    """
    Đánh giá phân tầng theo khoảng cách cảm biến LiDAR d = sqrt(cx^2 + cy^2)
    để kiểm chứng độ nhạy của phương pháp theo mật độ điểm và khoảng cách.
    """
    thresholds = {"Car": 0.50, "Pedestrian": 0.25, "Cyclist": 0.25}
    stratified: Dict[str, Dict[str, ClassEvalSummary]] = {
        bin_label: {
            c: ClassEvalSummary(cls_type=c, iou_threshold=thresholds.get(c, 0.25))
            for c in classes
        }
        for bin_label, _, _ in distance_bins
    }

    for gt_list, pred_list in zip(all_gt_boxes_by_frame, all_pred_boxes_by_frame):
        for cls_name in classes:
            if cls_name == "Car" and "Van" not in classes:
                gt_cls = [b for c, b in gt_list if c in ("Car", "Van")]
                pred_cls = [b for c, b in pred_list if c in ("Car", "Van")]
            else:
                gt_cls = [b for c, b in gt_list if c == cls_name]
                pred_cls = [b for c, b in pred_list if c == cls_name]

            used_preds = set()
            for gt_box in gt_cls:
                gt_dist = float(np.linalg.norm(gt_box[:2]))
                target_bin = None
                for bin_label, d_min, d_max in distance_bins:
                    if d_min <= gt_dist < d_max:
                        target_bin = bin_label
                        break
                if target_bin is None:
                    continue

                summary = stratified[target_bin][cls_name]
                summary.num_gt += 1

                best_idx = -1
                best_dist = float("inf")
                for p_idx, pred_box in enumerate(pred_cls):
                    if p_idx in used_preds:
                        continue
                    dist = float(np.linalg.norm(gt_box[:2] - pred_box[:2]))
                    if dist < best_dist and dist < 3.0:
                        best_dist = dist
                        best_idx = p_idx

                if best_idx >= 0:
                    used_preds.add(best_idx)
                    matched_pred = pred_cls[best_idx]
                    b_iou = compute_bev_iou(matched_pred, gt_box)
                    iou_3d = compute_3d_iou(matched_pred, gt_box)
                    h_err, a_err = compute_orientation_error_deg(float(matched_pred[6]), float(gt_box[6]))

                    summary.bev_ious.append(b_iou)
                    summary.ious_3d.append(iou_3d)
                    summary.heading_errors_deg.append(h_err)
                    summary.axis_errors_deg.append(a_err)
                else:
                    summary.bev_ious.append(0.0)
                    summary.ious_3d.append(0.0)

    return stratified

