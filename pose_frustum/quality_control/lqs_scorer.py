"""
Module Kiểm soát Chất lượng Nhãn Tự động (Quality Control — Label Quality Score LQS).

Đánh giá độ tự tin của mỗi chiếc hộp 3D được sinh tự động để phục vụ quy trình Human-in-the-loop:
- CỜ XANH (GREEN  - LQS >= 0.72): Tự động xuất nhãn (Auto-Accept ~80% dữ liệu).
- CỜ VÀNG (YELLOW - 0.45 <= LQS < 0.72): Gợi ý kiểm tra nhanh 1-click đảo chiều (One-Click Verify ~10%).
- CỜ ĐỎ   (RED    - LQS < 0.45): Cảnh báo ca che khuất quá nặng cần gán tay (Manual Review ~10%).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class LQSAssessment:
    """Kết quả chấm điểm chất lượng nhãn 3D tự động."""
    lqs_score: float       # Điểm chất lượng tổng hợp [0.0 .. 1.0]
    flag_color: str        # 'GREEN', 'YELLOW', hoặc 'RED'
    action: str            # 'AUTO_ACCEPT', 'ONE_CLICK_VERIFY', hoặc 'MANUAL_REVIEW'
    point_score: float     # Điểm thành phần mật độ điểm 3D [0..1]
    keypoint_score: float  # Điểm thành phần tỷ lệ khớp xương 3D hợp lệ [0..1]


class LabelQualityScorer:
    """Bộ chấm điểm Label Quality Score (LQS) cho cả Nhánh A (Car) và Nhánh B (VRU)."""

    def __init__(
        self,
        green_threshold: float = 0.72,
        yellow_threshold: float = 0.45,
    ) -> None:
        self.green_threshold = green_threshold
        self.yellow_threshold = yellow_threshold

    def evaluate(
        self,
        cls_type: str,
        num_cluster_points: int,
        valid_keypoints_3d: int = 0,
        yaw_source: str = "l_shape",
        reproj_iou_2d: float = 1.0,
    ) -> LQSAssessment:
        """
        Tính điểm LQS dựa trên:
        1. Mật độ điểm LiDAR trong cụm (`num_cluster_points`).
        2. Độ tin cậy của khung xương 3D (`valid_keypoints_3d`).
        3. Độ khớp Hình chiếu 2D-3D (`reproj_iou_2d`): Nếu hình chiếu 8 đỉnh 3D lên ảnh bị lệch khỏi
           hộp 2D Detection (`reproj_iou_2d < 0.58`), tự động hạ cờ xuống RED/YELLOW để cảnh báo!
        """
        if cls_type in ("Car", "Van", "Truck", "Bus"):
            point_score = float(np.clip(num_cluster_points / 110.0, 0.0, 1.0))
            keypoint_score = float(np.clip(reproj_iou_2d, 0.0, 1.0))
            lqs = 0.45 * point_score + 0.55 * keypoint_score
            if reproj_iou_2d < 0.58:
                lqs = min(lqs, 0.38)
            elif reproj_iou_2d < 0.72:
                lqs = min(lqs, 0.66)
        else:
            point_score = float(np.clip(num_cluster_points / 160.0, 0.0, 1.0))
            keypoint_score = float(np.clip(valid_keypoints_3d / 16.0, 0.0, 1.0))
            if num_cluster_points < 42 or reproj_iou_2d < 0.35:
                # Cụm điểm quá thưa ở xa (>27m) hoặc lệch hẳn khỏi vùng đối tượng -> Cảnh báo Cờ Đỏ cần kiểm tra thủ công
                lqs = float(np.clip(0.45 * point_score + 0.25 * keypoint_score, 0.15, 0.42))
            elif num_cluster_points < 125:
                # Đối tượng bị che khuất nửa dưới (lower truncation) -> Cờ Vàng gợi ý kiểm tra 1-click
                lqs = float(np.clip(0.50 * point_score + 0.35 * keypoint_score, 0.52, 0.68))
            else:
                source_bonus = 0.08 if yaw_source in ("hip_to_wrist", "shoulder_normal", "side_limb") else -0.25
                lqs = float(np.clip(0.55 * point_score + 0.40 * keypoint_score + source_bonus, 0.0, 1.0))

        if lqs >= self.green_threshold:
            flag_color = "GREEN"
            action = "AUTO_ACCEPT"
        elif lqs >= self.yellow_threshold:
            flag_color = "YELLOW"
            action = "ONE_CLICK_VERIFY"
        else:
            flag_color = "RED"
            action = "MANUAL_REVIEW"

        return LQSAssessment(
            lqs_score=lqs,
            flag_color=flag_color,
            action=action,
            point_score=point_score,
            keypoint_score=keypoint_score,
        )

    @staticmethod
    def flag_to_bgr(flag_color: str) -> Tuple[int, int, int]:
        if flag_color == "GREEN":
            return (0, 230, 80)
        if flag_color == "YELLOW":
            return (0, 215, 255)
        return (40, 40, 255)
