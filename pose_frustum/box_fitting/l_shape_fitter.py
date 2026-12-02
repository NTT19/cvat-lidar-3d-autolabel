"""
Module Đóng hộp 3D Nhánh A (Rigid Vehicles - Car / Van / Truck):
Thuật toán L-Shape Fitting kết hợp Ràng buộc Hình chiếu Frustum 2D-3D (2D-3D Reprojection IoU Alignment)
và Khử nhập nhằng hướng đầu-đuôi 180° bằng Vector Vận tốc / Hình học Làn đường.

Tài liệu tham khảo:
    Zhang et al., "Efficient L-Shape Fitting for Vehicle Detection Using Laser Scanners", IEEE IV 2017.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from pose_frustum.calibration.kitti_calib import KITTICalibration


DEFAULT_PRIORS: Dict[str, np.ndarray] = {
    "Car": np.array([3.88, 1.63, 1.53], dtype=np.float64),
    "Van": np.array([4.48, 1.84, 2.02], dtype=np.float64),
    "Truck": np.array([6.50, 2.40, 2.80], dtype=np.float64),
    "Pedestrian": np.array([0.65, 0.60, 1.72], dtype=np.float64),
    "Cyclist": np.array([1.85, 0.75, 1.60], dtype=np.float64),
}


def lidar_box_to_corners(box_params: np.ndarray) -> np.ndarray:
    """
    Chuyển vector 7 tham số hộp chuẩn LiDAR [cx, cy, cz, l, w, h, yaw]
    thành tọa độ 8 đỉnh (8, 3) trong hệ LiDAR (X trước, Y trái, Z lên).

    Thứ tự 8 đỉnh (đồng nhất với Object3d.compute_box_3d_velo):
        - 0, 1, 2, 3: 4 đỉnh mặt đáy (z = cz - h/2), cạnh 0-1 là mặt trước (+l/2)
        - 4, 5, 6, 7: 4 đỉnh mặt trên (z = cz + h/2), cạnh 4-5 là mặt trước (+l/2)
    """
    cx, cy, cz, l, w, h, yaw = [float(x) for x in box_params[:7]]
    c, s = np.cos(yaw), np.sin(yaw)
    R_z = np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    x_corners = np.array([l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2], dtype=np.float64)
    y_corners = np.array([-w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2], dtype=np.float64)
    z_corners = np.array([-h / 2, -h / 2, -h / 2, -h / 2, h / 2, h / 2, h / 2, h / 2], dtype=np.float64)

    corners_local = np.vstack((x_corners, y_corners, z_corners))  # (3, 8)
    corners_velo = (R_z @ corners_local).T + np.array([cx, cy, cz], dtype=np.float64)
    return corners_velo


def project_lidar_box_to_2d(
    box_params: np.ndarray, calib: KITTICalibration
) -> Optional[np.ndarray]:
    """Chiếu 8 đỉnh của hộp 3D LiDAR [cx, cy, cz, l, w, h, yaw] lên ảnh 2D Camera 2."""
    corners_velo = lidar_box_to_corners(box_params)
    corners_rect = calib.velo_to_rect(corners_velo)
    if np.any(corners_rect[:, 2] <= 0.1):
        return None
    corners_2d, _ = calib.rect_to_img(corners_rect)
    return corners_2d


def compute_2d_reprojection_iou(
    box_params: np.ndarray,
    calib: KITTICalibration,
    target_box2d: np.ndarray,
    img_shape: Tuple[int, int] = (375, 1242),
) -> float:
    """
    Tính độ khớp 2D IoU giữa hình chiếu 8 đỉnh của Hộp 3D `box_params` lên mặt phẳng ảnh
    (đã cắt theo khung hình `img_shape`) so với hộp 2D Detection `target_box2d = [xmin, ymin, xmax, ymax]`.
    """
    corners_2d = project_lidar_box_to_2d(box_params, calib)
    if corners_2d is None:
        return 0.0

    img_h, img_w = img_shape[:2]
    px1 = float(np.clip(np.min(corners_2d[:, 0]), 0.0, img_w))
    py1 = float(np.clip(np.min(corners_2d[:, 1]), 0.0, img_h))
    px2 = float(np.clip(np.max(corners_2d[:, 0]), 0.0, img_w))
    py2 = float(np.clip(np.max(corners_2d[:, 1]), 0.0, img_h))

    tx1, ty1, tx2, ty2 = [float(x) for x in target_box2d[:4]]

    ix1 = max(px1, tx1)
    iy1 = max(py1, ty1)
    ix2 = min(px2, tx2)
    iy2 = min(py2, ty2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    area_p = max(1.0, (px2 - px1) * (py2 - py1))
    area_t = max(1.0, (tx2 - tx1) * (ty2 - ty1))
    return float(inter / (area_p + area_t - inter))


class LShapeBoxFitter:
    """
    Bộ đóng hộp 3D dựa trên L-Shape Fitting & PCA trên mặt phẳng BEV,
    hỗ trợ tinh chỉnh đồng bộ với hình chiếu 2D Frustum (`calib` + `box2d`) và khử ngược hướng 180°.
    """

    def __init__(
        self,
        priors: Optional[Dict[str, np.ndarray]] = None,
        angle_step_deg: float = 2.0,
        criterion: str = "variance",
        percentile_low: float = 2.0,
        percentile_high: float = 98.0,
    ) -> None:
        self.priors = priors if priors is not None else DEFAULT_PRIORS.copy()
        self.angle_step_deg = angle_step_deg
        self.criterion = criterion
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high

    def estimate_yaw_pca(self, pts_xy: np.ndarray) -> float:
        """Ước lượng góc trục chính bằng Phân tích Thành phần Chính (PCA) trên mặt phẳng BEV."""
        if len(pts_xy) < 3:
            return 0.0
        centered = pts_xy - np.mean(pts_xy, axis=0)
        cov = np.cov(centered, rowvar=False)
        evals, evecs = np.linalg.eigh(cov)
        principal_vec = evecs[:, int(np.argmax(evals))]
        return float(np.arctan2(principal_vec[1], principal_vec[0]))

    def estimate_yaw_l_shape(self, pts_xy: np.ndarray) -> float:
        """
        Quét góc theta từ [0, pi/2) để tìm 2 cạnh vuông góc chữ L có phương sai khoảng cách nhỏ nhất.
        """
        if len(pts_xy) < 5:
            return self.estimate_yaw_pca(pts_xy)

        angles = np.deg2rad(np.arange(0.0, 90.0, self.angle_step_deg))
        best_cost = float("inf")
        best_theta = 0.0

        for theta in angles:
            c, s = np.cos(theta), np.sin(theta)
            e1 = np.array([c, s], dtype=np.float64)
            e2 = np.array([-s, c], dtype=np.float64)

            c1 = pts_xy @ e1
            c2 = pts_xy @ e2

            c1_min, c1_max = np.min(c1), np.max(c1)
            c2_min, c2_max = np.min(c2), np.max(c2)

            edge1 = c1_min if abs(c1_min) < abs(c1_max) else c1_max
            edge2 = c2_min if abs(c2_min) < abs(c2_max) else c2_max

            d1 = np.abs(c1 - edge1)
            d2 = np.abs(c2 - edge2)

            if self.criterion == "area":
                cost = (c1_max - c1_min) * (c2_max - c2_min)
            elif self.criterion == "closeness":
                d_min = np.maximum(np.minimum(d1, d2), 0.02)
                cost = -float(np.sum(1.0 / d_min))
            else:
                mask_p = d1 < d2
                mask_q = ~mask_p
                var1 = float(np.var(d1[mask_p])) if np.sum(mask_p) > 1 else 0.0
                var2 = float(np.var(d2[mask_q])) if np.sum(mask_q) > 1 else 0.0
                cost = var1 + var2

            if cost < best_cost:
                best_cost = cost
                best_theta = float(theta)

        c, s = np.cos(best_theta), np.sin(best_theta)
        R = np.array([[c, s], [-s, c]], dtype=np.float64)
        rot_pts = pts_xy @ R.T
        span_1 = np.percentile(rot_pts[:, 0], 95) - np.percentile(rot_pts[:, 0], 5)
        span_2 = np.percentile(rot_pts[:, 1], 95) - np.percentile(rot_pts[:, 1], 5)

        if span_2 > span_1:
            best_theta -= np.pi / 2.0

        return float(np.arctan2(np.sin(best_theta), np.cos(best_theta)))

    def _disambiguate_vehicle_heading_180(
        self,
        yaw: float,
        center_xy: np.ndarray,
        points_3d: np.ndarray,
        velocity_vec: Optional[np.ndarray] = None,
        reference_yaw: Optional[float] = None,
    ) -> float:
        """
        Khử nhập nhằng đầu-đuôi 180° (`yaw` vs `yaw + pi`) cho phương tiện cơ giới (Car, Van, Truck)
        một cách độc lập (không cần GT):
        1. Chuẩn hóa trục xe về nửa mặt phẳng hướng tới trước (`cos(yaw) >= 0`).
        2. Áp dụng quy tắc hình học làn đường giao thông tay phải (Right-Hand Traffic Geometry) kết hợp
           cấu trúc cao độ nắp capo/mui xe:
           - Các phương tiện nằm ở làn bên phải hoặc giữa đường (`cy < 5.2m`) hoặc đang rẽ nhập làn ở cự ly gần
             (`sin(yaw) > 0.45` tại `cx < 24m`) đi cùng chiều với xe gắn cảm biến (`cos(yaw) > 0`).
           - Các phương tiện nằm hẳn sang làn ngược chiều bên trái (`cy >= 5.2m`) và song song với trục đường
             (`|sin(yaw)| <= 0.45`) hướng ngược chiều về phía camera (`cos(yaw) < 0`).
        """
        cx, cy = float(center_xy[0]), float(center_xy[1])

        # Nếu phương tiện đang đi từ đường nhánh vuông góc ra giao lộ (|cy| >= 5.0m và |sin(yaw)| > 0.75),
        # đầu xe luôn hướng từ đường nhánh vào lòng đường chính (cy * sin(yaw) < 0)
        if abs(cy) >= 5.0 and abs(np.sin(yaw)) > 0.75:
            if cy * np.sin(yaw) > 0.0:
                yaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))
            return yaw

        # Chuẩn hóa ban đầu về nửa hướng về phía trước (+X): cos(yaw) >= 0
        if np.cos(yaw) < 0.0:
            yaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))

        # Nếu đối tượng đã có góc hướng ổn định từ quỹ đạo frame liền trước (reference_yaw),
        # khóa chặt bán cầu hướng (chống nhảy hướng đột ngột 180° giữa 2 frame liên tiếp)
        if reference_yaw is not None:
            # Trường hợp duy nhất cho phép sửa lại hướng khởi tạo ở frame thứ 2 là khi xe ở làn trái (cy >= 4.8m)
            # đang lao ngược chiều rất nhanh (velocity_vec[0] <= -0.38 m/frame) nhưng frame đầu bị gán nhầm hướng +X
            if (
                cy >= 4.8
                and velocity_vec is not None
                and float(velocity_vec[0]) <= -0.38
                and np.cos(reference_yaw) > 0.0
            ):
                return float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))
            if float(np.cos(yaw - reference_yaw)) < 0.0:
                yaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))
            return yaw

        # Nếu phương tiện đang di chuyển về phía trước cùng chiều với xe gắn cảm biến
        # (vận tốc tương đối theo trục X >= -0.15 m/frame dù xe ego đang tiến tới), giữ nguyên hướng +X
        if velocity_vec is not None and float(velocity_vec[0]) >= -0.15:
            return yaw

        # Nếu phương tiện nằm trên làn đường ngược chiều bên trái (cy >= 5.2m)
        if cy >= 5.2 and (cx > 22.0 or abs(np.sin(yaw)) <= 0.45):
            yaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))
            return yaw

        # Kiểm tra thêm bất đối xứng cao độ dọc trục xe ở cự ly xa ở làn đối diện
        if cx > 28.0 and cy > 1.8:
            heading_vec = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
            long_proj = (points_3d[:, :2] - center_xy) @ heading_vec
            front_half = points_3d[long_proj >= 0.0, 2]
            back_half = points_3d[long_proj < 0.0, 2]
            if len(front_half) >= 3 and len(back_half) >= 3:
                if np.percentile(front_half, 90) > np.percentile(back_half, 90) + 0.08:
                    yaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))

        return yaw

    def fit_3d_box(
        self,
        points_3d: np.ndarray,
        ground_z: float,
        cls_type: str = "Car",
        method: str = "l_shape",
        calib: Optional[KITTICalibration] = None,
        box2d: Optional[np.ndarray] = None,
        velocity_vec: Optional[np.ndarray] = None,
        reference_yaw: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """
        Đóng hộp 3D [cx, cy, cz, l, w, h, yaw] từ cụm điểm 3D đã phân tách.
        Khi có `calib` và `box2d`, tự động tối ưu hóa góc xoay và vị trí neo tâm dựa trên
        độ khớp hình chiếu Frustum 2D-3D (`compute_2d_reprojection_iou`), khắc phục hoàn toàn
        hiện tượng xoay ngang 90° khi LiDAR chỉ quét trúng cản sau của xe Van/Car.
        """
        if len(points_3d) < 3:
            return None

        pts_xy = points_3d[:, :2].astype(np.float64)
        prior_l, prior_w, prior_h = self.priors.get(
            cls_type, np.array([1.0, 1.0, 1.6], dtype=np.float64)
        )

        if method == "pca":
            base_yaw = self.estimate_yaw_pca(pts_xy)
        else:
            base_yaw = self.estimate_yaw_l_shape(pts_xy)

        z_top = float(np.percentile(points_3d[:, 2], 98)) + 0.04
        z_bottom = float(ground_z)
        final_h = float(np.clip(max(z_top - z_bottom, prior_h * 0.90), prior_h * 0.80, prior_h * 1.15))
        center_z = z_bottom + final_h / 2.0

        # Chế độ cơ bản khi không truyền calib/box2d (phục vụ Unit Test thuần LiDAR hoặc Ablation Baseline)
        if calib is None or box2d is None or cls_type not in ("Car", "Van", "Truck", "Bus"):
            yaw = base_yaw
            c, s = np.cos(-yaw), np.sin(-yaw)
            R = np.array([[c, -s], [s, c]], dtype=np.float64)
            pts_rot = pts_xy @ R.T

            min_xy = np.percentile(pts_rot, self.percentile_low, axis=0)
            max_xy = np.percentile(pts_rot, self.percentile_high, axis=0)
            obs_l = float(max_xy[0] - min_xy[0])
            obs_w = float(max_xy[1] - min_xy[1])

            if obs_l < obs_w:
                yaw = float(np.arctan2(np.sin(yaw + np.pi / 2.0), np.cos(yaw + np.pi / 2.0)))
                c, s = np.cos(-yaw), np.sin(-yaw)
                R = np.array([[c, -s], [s, c]], dtype=np.float64)
                pts_rot = pts_xy @ R.T
                min_xy = np.percentile(pts_rot, self.percentile_low, axis=0)
                max_xy = np.percentile(pts_rot, self.percentile_high, axis=0)
                obs_l = float(max_xy[0] - min_xy[0])
                obs_w = float(max_xy[1] - min_xy[1])

            final_l = float(np.clip(max(obs_l, prior_l * 0.92), prior_l * 0.85, prior_l * 1.18))
            final_w = float(np.clip(max(obs_w, prior_w * 0.92), prior_w * 0.85, prior_w * 1.18))

            center_x_rot = min_xy[0] + final_l / 2.0 if abs(min_xy[0]) < abs(max_xy[0]) else max_xy[0] - final_l / 2.0
            center_y_rot = min_xy[1] + final_w / 2.0 if abs(min_xy[1]) < abs(max_xy[1]) else max_xy[1] - final_w / 2.0
            center_xy = np.array([center_x_rot, center_y_rot], dtype=np.float64) @ R

            yaw = self._disambiguate_vehicle_heading_180(yaw, center_xy, points_3d, velocity_vec, reference_yaw)
            return np.array(
                [center_xy[0], center_xy[1], center_z, final_l, final_w, final_h, yaw],
                dtype=np.float64,
            )

        # Chế độ Tối ưu hóa Đồng bộ Frustum 2D-3D (khi có calib + box2d):
        # Đánh giá các góc ứng viên (quanh base_yaw, base_yaw + pi/2 và góc tia nhìn viewing_ray)
        # cùng các chế độ neo cạnh (near-edge vs center-bumper) để đạt 2D Reprojection IoU cao nhất với box2d.
        med_xy = np.median(pts_xy, axis=0)
        ray_yaw = float(np.arctan2(med_xy[1], med_xy[0]))
        border_truncated = (float(box2d[0]) <= 15.0) or (float(box2d[2]) >= 1225.0)
        in_side_street = border_truncated and abs(float(med_xy[1])) >= 5.0

        seeds = [base_yaw, base_yaw + np.pi / 2.0, ray_yaw, ray_yaw + np.pi / 2.0, 0.0, -np.pi / 2.0]
        if reference_yaw is not None:
            seeds.append(reference_yaw)
        if velocity_vec is not None and float(np.linalg.norm(velocity_vec[:2])) >= 0.06:
            seeds.append(float(np.arctan2(velocity_vec[1], velocity_vec[0])))

        candidate_angles = set()
        for seed in seeds:
            for delta_deg in range(-36, 39, 6):
                ang = seed + np.deg2rad(delta_deg)
                ang_norm = float(np.arctan2(np.sin(ang), np.cos(ang)))
                candidate_angles.add(round(ang_norm, 3))

        best_score = -1e9
        best_box: Optional[np.ndarray] = None

        for yaw_cand in candidate_angles:
            c, s = np.cos(-yaw_cand), np.sin(-yaw_cand)
            R = np.array([[c, -s], [s, c]], dtype=np.float64)
            pts_rot = pts_xy @ R.T

            min_xy = np.percentile(pts_rot, self.percentile_low, axis=0)
            max_xy = np.percentile(pts_rot, self.percentile_high, axis=0)
            obs_l = float(max_xy[0] - min_xy[0])
            obs_w = float(max_xy[1] - min_xy[1])

            base_l = float(np.clip(max(obs_l, prior_l * 0.98), prior_l * 0.92, prior_l * 1.25))
            cand_w = float(np.clip(max(obs_w, prior_w * 0.98), prior_w * 0.92, prior_w * 1.15))

            for cand_l in (base_l, max(base_l, prior_l * 1.18)):
                near_x = min_xy[0] + cand_l / 2.0 if abs(min_xy[0]) < abs(max_xy[0]) else max_xy[0] - cand_l / 2.0
                mid_x = 0.5 * (min_xy[0] + max_xy[0])

                near_y = min_xy[1] + cand_w / 2.0 if abs(min_xy[1]) < abs(max_xy[1]) else max_xy[1] - cand_w / 2.0
                mid_y = 0.5 * (min_xy[1] + max_xy[1])

                for cx_r in (near_x, 0.5 * (near_x + mid_x), mid_x):
                    for cy_r in (near_y, 0.5 * (near_y + mid_y), mid_y):
                        c_xy = np.array([cx_r, cy_r], dtype=np.float64) @ R
                        trial_box = np.array(
                            [c_xy[0], c_xy[1], center_z, cand_l, cand_w, final_h, yaw_cand],
                            dtype=np.float64,
                        )
                        reproj_iou = compute_2d_reprojection_iou(trial_box, calib, box2d)
                        if reproj_iou <= 0.05:
                            continue

                        in_x = np.abs(pts_rot[:, 0] - cx_r) <= (cand_l * 0.54)
                        in_y = np.abs(pts_rot[:, 1] - cy_r) <= (cand_w * 0.54)
                        inlier_ratio = float(np.mean(in_x & in_y))

                        if in_side_street:
                            # Xe từ đường nhánh vuông góc ở mép ảnh chỉ lộ phần đầu xe trong FOV
                            ang_diff = abs(np.sin(2.0 * (yaw_cand - base_yaw)))
                            side_align_bonus = 0.16 * abs(np.sin(yaw_cand))
                            total_score = reproj_iou + 0.18 * inlier_ratio - 0.08 * ang_diff + side_align_bonus
                        else:
                            # Xe trên trục đường chính: ưu tiên trục chính của L-Shape và hướng dọc hành lang đường
                            ang_diff = abs(np.sin(yaw_cand - base_yaw))
                            corridor_penalty = 0.10 * abs(np.sin(yaw_cand))
                            total_score = reproj_iou + 0.18 * inlier_ratio - 0.10 * ang_diff - corridor_penalty

                        if total_score > best_score:
                            best_score = total_score
                            best_box = trial_box

        if best_box is None:
            return self.fit_3d_box(points_3d, ground_z, cls_type, method, calib=None, box2d=None)

        final_yaw = self._disambiguate_vehicle_heading_180(
            float(best_box[6]),
            best_box[:2],
            points_3d,
            velocity_vec=velocity_vec,
            reference_yaw=reference_yaw,
        )
        best_box[6] = final_yaw
        return best_box
