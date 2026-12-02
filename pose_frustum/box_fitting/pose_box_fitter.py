"""
Module Cốt lõi Giai đoạn 3 (Nhánh B): Pose-Guided Kinematic 3D Box Fitting cho nhóm VRU
(Người đi bộ - Pedestrian, Người đi xe đạp/xe máy - Cyclist/Motorcyclist).

Giải quyết trực diện 3 Khoảng trống Nghiên cứu (Research Gaps):
1. Gap 1 (3D Spatial-Semantic Coupling):
   Kiểm tra khoảng cách ngang BEV (< 0.75m) và chênh lệch độ cao Z (0.15m < dZ < 1.20m) để quyết định
   hợp nhất cặp thực thể `Person + Bike` thành 1 thực thể `Cyclist` hay giữ nguyên 2 thực thể độc lập.
2. Gap 2 (Viewpoint-Adaptive Pose-Guided Yaw & 3-Layer Anti-Flip):
   - Nâng 17 khớp xương 2D chuẩn COCO lên 3D bằng Mini-Frustum Median Filtering.
   - Ước lượng góc xoay Yaw từ vector giải phẫu (Hông -> Cổ tay cho Cyclist; Pháp tuyến 2 Vai cho Pedestrian;
     Fallback Hông -> Chi trước khi nhìn ngang Side-view).
   - Ba lớp bảo vệ chống lật ngược hướng 180° (Lớp 1: Quy tắc Trái-Phải 2D & Khớp mặt; Lớp 2: Hình học
     vươn chi phía trước; Lớp 3: Đồng thuận vector vận tốc giữa các frame liên tiếp).
3. Gap 3 (Anthropometric Center Anchor & Ground-Snap Completion):
   Neo tâm hộp 3D theo khớp Hông 3D (dịch về phía cổ tay +0.15m cho xe 2 bánh) và ép đáy hộp chạm mặt phẳng
   đất RANSAC (Z_ground) để khôi phục hộp 3D Amodal hoàn chỉnh ngay cả khi bị che khuất nửa dưới.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


# Chỉ số 17 khớp xương chuẩn COCO
NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SH, R_SH = 5, 6
L_ELB, R_ELB = 7, 8
L_WR, R_WR = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANK, R_ANK = 15, 16


@dataclass
class PoseBoxFitResult:
    """Kết quả đóng hộp 3D của nhánh Pose-Guided kèm thông tin chẩn đoán khung xương 3D."""
    box_3d: np.ndarray                 # [cx, cy, cz, l, w, h, yaw] trong hệ LiDAR (7,)
    keypoints_3d: np.ndarray           # Tọa độ 17 khớp xương 3D (17, 3), chứa NaN ở các khớp bị khuất
    valid_keypoints_count: int         # Số lượng khớp xương 3D nâng thành công
    yaw_source: str                    # Nguồn tính góc xoay: 'hip_to_wrist', 'shoulder_normal', 'side_limb', 'pca_fallback'
    anti_flip_triggered: List[str]     # Danh sách các lớp bảo vệ Anti-Flip đã kích hoạt sửa hướng 180°


class PoseGuided3DBoxFitter:
    """
    Bộ đóng hộp 3D định hướng bởi Khung xương Tư thế (Pose-Guided 3D Box Fitter - Nhánh B).
    Hệ tọa độ chuẩn LiDAR: X (Trước), Y (Trái), Z (Lên).
    """

    def __init__(
        self,
        priors: Optional[Dict[str, np.ndarray]] = None,
        pixel_radius: float = 12.0,
        max_body_radius_3d: float = 0.75,
        side_view_shoulder_px_thresh: float = 15.0,
        cyclist_forward_shift_m: float = 0.12,
    ) -> None:
        self.priors: Dict[str, np.ndarray] = priors or {
            "Pedestrian": np.array([0.84, 0.72, 1.71], dtype=np.float64),
            "Cyclist": np.array([1.85, 0.75, 1.60], dtype=np.float64),
            "pedestrian": np.array([0.84, 0.72, 1.71], dtype=np.float64),
            "cyclist": np.array([1.85, 0.75, 1.60], dtype=np.float64),
        }
        self.pixel_radius = pixel_radius
        self.max_body_radius_3d = max_body_radius_3d
        self.side_view_shoulder_px_thresh = side_view_shoulder_px_thresh
        self.cyclist_forward_shift_m = cyclist_forward_shift_m

    # =========================================================================
    # GAP 1: Liên kết Không gian 3D Người lái - Xe 2 bánh (3D Spatial Coupling)
    # =========================================================================
    @staticmethod
    def check_rider_bike_coupling(
        rider_pts_3d: np.ndarray,
        bike_pts_3d: np.ndarray,
        rider_kpts_3d: Optional[np.ndarray] = None,
        max_bev_dist: float = 0.75,
        min_z_diff: float = 0.15,
        max_z_diff: float = 1.20,
    ) -> bool:
        """
        Kiểm tra điều kiện hình học 3D để quyết định một cụm điểm Người (`Person`) và một cụm điểm
        Xe 2 bánh (`Motorcycle/Bicycle`) có thực sự là Người đang ngồi lái chiếc xe đó hay không.

        Tránh lỗi gộp nhầm người đi bộ đứng trên vỉa hè phía sau chiếc xe máy đang đỗ trên đường.
        """
        if len(rider_pts_3d) < 5 or len(bike_pts_3d) < 5:
            return False

        rider_center = np.median(rider_pts_3d[:, :3], axis=0)
        bike_center = np.median(bike_pts_3d[:, :3], axis=0)

        bev_dist = float(np.linalg.norm(rider_center[:2] - bike_center[:2]))
        z_diff = float(rider_center[2] - bike_center[2])

        if not (bev_dist < max_bev_dist and (min_z_diff < z_diff < max_z_diff)):
            return False

        # Nếu có thông tin khớp xương 3D, kiểm tra thêm độ cao khớp Hông nằm hợp lý ngay trên yên xe
        if rider_kpts_3d is not None:
            hips = [rider_kpts_3d[i] for i in (L_HIP, R_HIP) if not np.isnan(rider_kpts_3d[i, 0])]
            if hips:
                hip_mid = np.mean(hips, axis=0)
                hip_to_bike_bev = float(np.linalg.norm(hip_mid[:2] - bike_center[:2]))
                if hip_to_bike_bev > max_bev_dist:
                    return False

        return True

    # =========================================================================
    # MODULE 1: Nâng Khung xương 2D lên 3D chống bắn trượt (Robust Keypoint Lifting)
    # =========================================================================
    def lift_keypoints_to_3d(
        self,
        kpts_2d: np.ndarray,
        points_3d: np.ndarray,
        points_2d_proj: np.ndarray,
        pixel_radius: Optional[float] = None,
        ground_z: Optional[float] = None,
    ) -> np.ndarray:
        """
        Nâng 17 khớp xương 2D (u_k, v_k, conf_k) lên không gian 3D LiDAR (X_k, Y_k, Z_k)
        bằng bộ lọc trung vị trong hình nón con (Mini-Frustum Median Lifting).
        """
        kpts_3d = np.full((17, 3), np.nan, dtype=np.float64)
        if kpts_2d is None or len(points_3d) < 3:
            return kpts_3d

        sh_px_dist = abs(float(kpts_2d[L_SH, 0] - kpts_2d[R_SH, 0]))
        if pixel_radius is not None:
            rad_px = pixel_radius
        elif sh_px_dist > 4.0:
            # Đảm bảo bán kính Mini-Frustum không vượt quá 42% khoảng cách 2 vai để 2 vai không trộn lẫn điểm ở xa
            rad_px = float(np.clip(0.42 * sh_px_dist, 3.5, self.pixel_radius))
        else:
            rad_px = self.pixel_radius
        pts_xyz = points_3d[:, :3].astype(np.float64)
        body_center = np.median(pts_xyz, axis=0)

        dist_3d_to_center = np.linalg.norm(pts_xyz - body_center, axis=1)
        in_body_sphere = dist_3d_to_center <= self.max_body_radius_3d

        # Tỷ lệ chiều cao giải phẫu tương đối (tính từ mặt phẳng đất ground_z) cho 17 khớp COCO
        rel_heights = np.array([
            0.92, 0.94, 0.94, 0.93, 0.93,  # 0..4: Nose, Eyes, Ears
            0.80, 0.80,                    # 5..6: Shoulders
            0.64, 0.64,                    # 7..8: Elbows
            0.55, 0.55,                    # 9..10: Wrists
            0.53, 0.53,                    # 11..12: Hips
            0.29, 0.29,                    # 13..14: Knees
            0.06, 0.06,                    # 15..16: Ankles
        ], dtype=np.float64)
        z_base = float(ground_z) if ground_z is not None else float(np.percentile(pts_xyz[:, 2], 2))
        z_top = float(np.percentile(pts_xyz[:, 2], 98))
        est_h = max(1.62, z_top - z_base)

        for i in range(min(17, len(kpts_2d))):
            u, v, conf = [float(x) for x in kpts_2d[i, :3]]
            if conf < 0.30:
                continue

            expected_z = z_base + rel_heights[i] * est_h
            z_band_mask = np.abs(pts_xyz[:, 2] - expected_z) <= 0.28 * est_h

            # Tách nửa mặt phẳng ngang cho cặp khớp Vai/Hông đối xứng để tránh trộn điểm giữa lưng
            side_split_mask = np.ones(len(pts_xyz), dtype=bool)
            if i in (L_SH, R_SH) and kpts_2d[L_SH, 2] >= 0.30 and kpts_2d[R_SH, 2] >= 0.30:
                u_l, u_r = float(kpts_2d[L_SH, 0]), float(kpts_2d[R_SH, 0])
                if abs(u_l - u_r) > 6.0:
                    u_mid = 0.5 * (u_l + u_r)
                    if (i == L_SH and u_l < u_r) or (i == R_SH and u_r < u_l):
                        side_split_mask = points_2d_proj[:, 0] <= (u_mid + 1.5)
                    else:
                        side_split_mask = points_2d_proj[:, 0] >= (u_mid - 1.5)
            elif i in (L_HIP, R_HIP) and kpts_2d[L_HIP, 2] >= 0.30 and kpts_2d[R_HIP, 2] >= 0.30:
                u_l, u_r = float(kpts_2d[L_HIP, 0]), float(kpts_2d[R_HIP, 0])
                if abs(u_l - u_r) > 5.0:
                    u_mid = 0.5 * (u_l + u_r)
                    if (i == L_HIP and u_l < u_r) or (i == R_HIP and u_r < u_l):
                        side_split_mask = points_2d_proj[:, 0] <= (u_mid + 1.5)
                    else:
                        side_split_mask = points_2d_proj[:, 0] >= (u_mid - 1.5)

            dist_2d = np.linalg.norm(points_2d_proj - np.array([u, v], dtype=np.float64), axis=1)
            valid_mask = (dist_2d <= rad_px) & in_body_sphere & z_band_mask & side_split_mask

            if np.sum(valid_mask) >= 1:
                kpts_3d[i] = np.median(pts_xyz[valid_mask], axis=0)
            else:
                relaxed_mask = (dist_2d <= rad_px * 1.6) & in_body_sphere & (np.abs(pts_xyz[:, 2] - expected_z) <= 0.38 * est_h)
                if np.sum(relaxed_mask) >= 1:
                    sub_idx = np.where(relaxed_mask)[0]
                    nearest_k = sub_idx[np.argsort(dist_2d[sub_idx])[:3]]
                    kpts_3d[i] = np.median(pts_xyz[nearest_k], axis=0)

        return kpts_3d

    # =========================================================================
    # MODULE 2 & 3: Ước lượng Góc xoay Đa tầng & 3 Lớp Chống lật hướng 180 độ
    # =========================================================================
    def _apply_three_layer_anti_flip(
        self,
        forward_vec: np.ndarray,
        kpts_3d: np.ndarray,
        kpts_2d: np.ndarray,
        body_center_xy: np.ndarray,
        velocity_vec: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Ba lớp bảo vệ khóa chặt chiều dương của vector hướng mặt (chống lỗi lật 180 độ theta vs. theta + pi):
        - Lớp 1 (2D Anatomical Left-Right & Facial Confidence Check):
          Dựa trên hình học phép chiếu phối cảnh từ gốc cảm biến (0, 0) tới vị trí người (X_c, Y_c):
           tích có hướng 2D giữa tia nhìn cảm biến `ray = (X_c, Y_c)` và vector hướng mặt `F = (F_x, F_y)`
          hoặc vị trí ngang trên ảnh 2D giữa Vai Trái (u_L) và Vai Phải (u_R) kết hợp độ tự tin Mũi/Mắt.
        - Lớp 2 (3D Anterior Limb & Nose Kinematics Check):
          Khớp Mũi (Nose) và Cổ tay cầm lái / vươn ra trước (Wrists) nằm ở nửa trước mặt phẳng trán (Coronal plane)
          so với trục Hông/Vai.
        - Lớp 3 (Temporal Velocity Consistency Check):
          Khi đối tượng di chuyển với vận tốc ||v|| > 0.20 m/frame, tích vô hướng F . v phải dương.
        """
        triggered: List[str] = []
        f_vec = forward_vec.astype(np.float64).copy()
        norm_f = np.linalg.norm(f_vec)
        if norm_f < 1e-6:
            return f_vec, triggered
        f_vec /= norm_f

        # ---------------------------------------------------------------------
        # LỚP 1: Kiểm tra Quy tắc Giải phẫu Trái-Phải trên ảnh 2D & Độ tự tin Mặt
        # ---------------------------------------------------------------------
        # Tia nhìn từ cảm biến (0, 0) tới tâm đối tượng trên mặt phẳng BEV: ray = (X_c, Y_c)
        dist_m = max(5.0, float(np.linalg.norm(body_center_xy)))
        ray_xy = body_center_xy / dist_m
        adaptive_sh_thresh = float(np.clip(115.0 / dist_m, 4.5, self.side_view_shoulder_px_thresh))
        u_l_sh, conf_l_sh = float(kpts_2d[L_SH, 0]), float(kpts_2d[L_SH, 2])
        u_r_sh, conf_r_sh = float(kpts_2d[R_SH, 0]), float(kpts_2d[R_SH, 2])
        face_conf = float(np.mean(kpts_2d[[NOSE, L_EYE, R_EYE], 2]))

        layer1_locked = False
        if conf_l_sh >= 0.3 and conf_r_sh >= 0.3 and abs(u_l_sh - u_r_sh) > adaptive_sh_thresh:
            # Nếu u_L_SH > u_R_SH (Vai trái nằm bên phải ảnh 2D) -> Đối tượng đang QUAY MẶT về phía camera
            # Khi quay mặt về phía camera, tích vô hướng dot(f_vec, ray_xy) bắt buộc phải < 0!
            facing_camera_by_2d = (u_l_sh > u_r_sh) and (face_conf >= 0.35)
            facing_away_by_2d = (u_l_sh < u_r_sh)

            radial_dot = float(np.dot(f_vec, ray_xy))
            if facing_camera_by_2d:
                layer1_locked = True
                if radial_dot > 0.10:
                    f_vec = -f_vec
                    triggered.append("Layer1_Facial_And_2D_Shoulder_Order")
            elif facing_away_by_2d:
                if conf_l_sh >= 0.50 and conf_r_sh >= 0.50 and face_conf < 0.30:
                    layer1_locked = True
                if radial_dot < -0.10:
                    f_vec = -f_vec
                    triggered.append("Layer1_BackView_2D_Shoulder_Order")

        # ---------------------------------------------------------------------
        # LỚP 2: Kiểm tra Hình học Vươn chi phía trước 3D (3D Limb Bending Geometry)
        # Chỉ kích hoạt khi Lớp 1 chưa khóa chặt góc nhìn lưng (vì khi nhìn từ sau lưng,
        # cổ tay phía trước bị thân người che khuất đối với tia LiDAR).
        # ---------------------------------------------------------------------
        if not layer1_locked:
            trunk_pts = [kpts_3d[i, :2] for i in (L_HIP, R_HIP, L_SH, R_SH) if not np.isnan(kpts_3d[i, 0])]
            anterior_pts = [kpts_3d[i, :2] for i in (NOSE, L_WR, R_WR) if not np.isnan(kpts_3d[i, 0])]
            if trunk_pts and anterior_pts:
                trunk_center = np.mean(trunk_pts, axis=0)
                anterior_center = np.mean(anterior_pts, axis=0)
                limb_vec = anterior_center - trunk_center
                if np.linalg.norm(limb_vec) > 0.08:
                    if float(np.dot(f_vec, limb_vec)) < -0.04:
                        f_vec = -f_vec
                        triggered.append("Layer2_3D_Anterior_Limb_Geometry")

        # ---------------------------------------------------------------------
        # LỚP 3: Đồng thuận Vector Vận tốc theo Thời gian (Temporal Velocity Check)
        # Chỉ kích hoạt ở cự ly xa (> 20m) hoặc khi độ tự tin khớp vai thấp (< 0.65)
        # nhằm bảo toàn hướng giải phẫu chính xác cho người đi bộ đứng yên khi xe ego di chuyển.
        # ---------------------------------------------------------------------
        if (
            velocity_vec is not None
            and np.linalg.norm(velocity_vec[:2]) > 0.20
            and dist_m > 20.0
        ):
            if float(np.dot(f_vec, velocity_vec[:2])) < 0.0:
                f_vec = -f_vec
                triggered.append("Layer3_Temporal_Velocity_Consistency")

        return f_vec, triggered

    def estimate_yaw_from_skeleton(
        self,
        kpts_3d: np.ndarray,
        kpts_2d: np.ndarray,
        obj_type: str = "Pedestrian",
        body_center_xy: Optional[np.ndarray] = None,
        velocity_vec: Optional[np.ndarray] = None,
        enable_anti_flip: bool = True,
    ) -> Tuple[Optional[float], str, List[str]]:
        """
        Ước lượng góc xoay Yaw từ khung xương 3D đã nâng:
        1. Nhánh Cyclist/Motorcyclist: Dùng vector từ Trung điểm 2 Hông -> Trung điểm 2 Cổ tay cầm ghi-đông.
        2. Nhánh Pedestrian (Nhìn Trước/Sau/Chéo): Dùng pháp tuyến (-90 độ) của vector nối Vai Phải -> Vai Trái.
        3. Nhánh Fallback Nhìn ngang (Side-view): Dùng vector từ Hông -> Đầu gối / Cổ tay / Mũi.
        """
        obj_lower = obj_type.lower()
        forward_vec: Optional[np.ndarray] = None
        yaw_source = "none"

        # 1. Ưu tiên Vector Hông -> Cổ tay (hoặc Khuỷu tay) cho người lái xe 2 bánh (Cyclist)
        if obj_lower in ("cyclist", "motorcyclist", "bicycle", "motorcycle"):
            hips_valid = [kpts_3d[i, :2] for i in (L_HIP, R_HIP) if not np.isnan(kpts_3d[i, 0])]
            hands_valid = [kpts_3d[i, :2] for i in (L_WR, R_WR) if not np.isnan(kpts_3d[i, 0])]
            if not hands_valid:
                hands_valid = [kpts_3d[i, :2] for i in (L_ELB, R_ELB) if not np.isnan(kpts_3d[i, 0])]

            if hips_valid and hands_valid:
                hip_mid = np.mean(hips_valid, axis=0)
                hand_mid = np.mean(hands_valid, axis=0)
                vec = hand_mid - hip_mid
                if np.linalg.norm(vec) > 0.12:
                    forward_vec = vec
                    yaw_source = "hip_to_wrist"

        # 2. Dùng trục vuông góc 2 bờ vai (Khi góc nhìn Trước/Sau/Chéo có |u_L - u_R| > ngưỡng thích ứng theo khoảng cách)
        if forward_vec is None and kpts_2d is not None:
            dist_m = float(np.linalg.norm(body_center_xy)) if body_center_xy is not None else 10.0
            adaptive_sh_thresh = float(np.clip(115.0 / max(5.0, dist_m), 4.5, self.side_view_shoulder_px_thresh))
            if max(float(kpts_2d[L_SH, 0]), float(kpts_2d[R_SH, 0])) >= 1210.0 or min(float(kpts_2d[L_SH, 0]), float(kpts_2d[R_SH, 0])) <= 30.0:
                adaptive_sh_thresh = min(adaptive_sh_thresh, 6.5)
            shoulder_px_width = abs(float(kpts_2d[L_SH, 0] - kpts_2d[R_SH, 0]))
            if (
                shoulder_px_width > adaptive_sh_thresh
                and not np.isnan(kpts_3d[L_SH, 0])
                and not np.isnan(kpts_3d[R_SH, 0])
            ):
                # Vector từ Vai Phải (R_SH) sang Vai Trái (L_SH): V_sh = (dX, dY)
                # Kết hợp thêm trục Xương chậu (R_HIP -> L_HIP) nếu hợp lệ để ổn định mặt phẳng thân trên
                v_sh = kpts_3d[L_SH, :2] - kpts_3d[R_SH, :2]
                v_torso = v_sh.copy()
                if not np.isnan(kpts_3d[L_HIP, 0]) and not np.isnan(kpts_3d[R_HIP, 0]):
                    v_hip = kpts_3d[L_HIP, :2] - kpts_3d[R_HIP, :2]
                    if np.linalg.norm(v_hip) > 0.06 and float(np.dot(v_sh, v_hip)) > 0.0:
                        v_torso = 0.72 * v_sh + 0.28 * v_hip
                if np.linalg.norm(v_torso) > 0.08:
                    # Vector hướng mặt vuông góc -90 độ trong hệ LiDAR (X trước, Y trái): F = (dY, -dX)
                    forward_vec = np.array([v_torso[1], -v_torso[0]], dtype=np.float64)
                    yaw_source = "shoulder_normal"

        # 3. Fallback góc nhìn ngang (Side-view Degeneracy khi 2 vai trùng nhau trên tia nhìn camera)
        if forward_vec is None:
            hips_valid = [kpts_3d[i, :2] for i in (L_HIP, R_HIP) if not np.isnan(kpts_3d[i, 0])]
            front_limbs = [
                kpts_3d[i, :2]
                for i in (L_KNEE, R_KNEE, L_WR, R_WR)
                if not np.isnan(kpts_3d[i, 0])
            ]
            if hips_valid and front_limbs:
                hip_mid = np.mean(hips_valid, axis=0)
                limb_mid = np.mean(front_limbs, axis=0)
                vec = limb_mid - hip_mid
                if np.linalg.norm(vec) > 0.10:
                    forward_vec = vec
                    yaw_source = "side_limb"

            # Khi 2 chân/tay đối xứng triệt tiêu nhau ở góc nhìn ngang, dùng hướng Đầu-Mũi so với Tai-Hông trên mặt phẳng ngang
            if forward_vec is None and kpts_2d is not None and body_center_xy is not None:
                u_front = [kpts_2d[i, 0] for i in (NOSE, L_EYE, R_EYE) if kpts_2d[i, 2] >= 0.3]
                u_back = [kpts_2d[i, 0] for i in (L_EAR, R_EAR, L_HIP, R_HIP) if kpts_2d[i, 2] >= 0.3]
                if u_front and u_back:
                    du = float(np.mean(u_front) - np.mean(u_back))
                    if abs(du) > 1.5:
                        ray_norm = max(1e-6, float(np.linalg.norm(body_center_xy)))
                        tangent_right = np.array([body_center_xy[1], -body_center_xy[0]], dtype=np.float64) / ray_norm
                        forward_vec = tangent_right if du > 0 else -tangent_right
                        yaw_source = "side_limb"

        if forward_vec is None:
            return None, "pca_fallback", []

        triggered_layers: List[str] = []
        if enable_anti_flip:
            center_xy = body_center_xy if body_center_xy is not None else np.array([10.0, 0.0])
            forward_vec, triggered_layers = self._apply_three_layer_anti_flip(
                forward_vec=forward_vec,
                kpts_3d=kpts_3d,
                kpts_2d=kpts_2d,
                body_center_xy=center_xy,
                velocity_vec=velocity_vec,
            )

        # Khử hiệu ứng bẹt độ sâu trên bề mặt trụ tròn của thân người (Cylindrical Surface Foreshortening Compensation)
        # và hợp nhất với vector vươn chi trước (Anterior Limb Kinematics) cho Người đi bộ:
        if (
            obj_lower == "pedestrian"
            and body_center_xy is not None
            and not np.isnan(kpts_3d[L_SH, 0])
            and not np.isnan(kpts_3d[R_SH, 0])
        ):
            sh_span_3d = float(np.linalg.norm(kpts_3d[L_SH, :2] - kpts_3d[R_SH, :2]))
            # Chỉ kích hoạt khi đám mây điểm thực tế bị nén bề ngang 3D (< 0.34m so với chuẩn giải phẫu 0.38m)
            if sh_span_3d < 0.34:
                f_unit = forward_vec / max(1e-6, float(np.linalg.norm(forward_vec)))
                trunk_pts = [kpts_3d[i, :2] for i in (L_SH, R_SH, L_HIP, R_HIP) if not np.isnan(kpts_3d[i, 0])]
                ant_pts = [kpts_3d[i, :2] for i in (NOSE, L_WR, R_WR, L_ELB, R_ELB) if not np.isnan(kpts_3d[i, 0])]
                v_ant = (
                    (np.mean(ant_pts, axis=0) - np.mean(trunk_pts, axis=0))
                    if (trunk_pts and ant_pts)
                    else np.zeros(2, dtype=np.float64)
                )
                ant_len = float(np.linalg.norm(v_ant))

                if sh_span_3d <= 0.22 and ant_len >= 0.075:
                    # Góc nhìn chéo 3/4 (Oblique view): 2 vai bị foreshorten, trong khi tay/đầu vươn rõ ra phía trước
                    ant_unit = v_ant / ant_len
                    if float(np.dot(f_unit, ant_unit)) > 0.10:
                        w_ant = float(np.clip((0.23 - sh_span_3d) / 0.12, 0.45, 0.68))
                        f_blend = (1.0 - w_ant) * f_unit + w_ant * ant_unit
                        if np.linalg.norm(f_blend) > 1e-6:
                            forward_vec = f_blend / np.linalg.norm(f_blend)
                else:
                    # Góc nhìn Trước/Sau lệch tâm tia nhìn: độ chênh sâu 2 vai bị giảm trên mặt trụ tròn LiDAR,
                    # làm pháp tuyến 2 vai bị hút về phía tia nhìn ray_xy -> bù lại độ lệch góc khỏi tia nhìn
                    ray_norm = max(1e-6, float(np.linalg.norm(body_center_xy)))
                    ray_unit = body_center_xy / ray_norm
                    ray_signed = ray_unit if float(np.dot(f_unit, ray_unit)) >= 0.0 else -ray_unit
                    ray_ang = float(np.arctan2(ray_signed[1], ray_signed[0]))
                    raw_ang = float(np.arctan2(f_unit[1], f_unit[0]))
                    delta_ang = float(np.arctan2(np.sin(raw_ang - ray_ang), np.cos(raw_ang - ray_ang)))

                    if np.deg2rad(2.0) <= abs(delta_ang) <= np.deg2rad(26.0):
                        debias_gain = 1.0 + 1.55 * (1.0 - np.clip(sh_span_3d / 0.35, 0.35, 1.0))
                        corr_delta = float(np.clip(debias_gain * delta_ang, -np.deg2rad(42.0), np.deg2rad(42.0)))
                        corr_ang = ray_ang + corr_delta
                        f_unit = np.array([np.cos(corr_ang), np.sin(corr_ang)], dtype=np.float64)

                    if (
                        velocity_vec is not None
                        and float(np.linalg.norm(velocity_vec[:2])) >= 0.45
                    ):
                        v_unit = velocity_vec[:2] / float(np.linalg.norm(velocity_vec[:2]))
                        if float(np.dot(f_unit, v_unit)) > 0.50:
                            f_unit = 0.72 * f_unit + 0.28 * v_unit
                            f_unit /= max(1e-6, float(np.linalg.norm(f_unit)))

                    forward_vec = f_unit

        yaw = float(np.arctan2(forward_vec[1], forward_vec[0]))
        return yaw, yaw_source, triggered_layers

    # =========================================================================
    # MODULE 4: Đóng hộp Amodal, Neo Tâm Hông & Ground-Snap Completion
    # =========================================================================
    def fit_3d_box_detailed(
        self,
        points_3d: np.ndarray,
        kpts_2d: Optional[np.ndarray],
        points_2d_proj: np.ndarray,
        ground_z: float,
        obj_type: str = "Pedestrian",
        velocity_vec: Optional[np.ndarray] = None,
        enable_anti_flip: bool = True,
        enable_ground_snap: bool = True,
    ) -> PoseBoxFitResult:
        """
        Thực hiện trọn vẹn quy trình Nhánh B (Nâng khớp 3D -> Ước lượng Yaw + Anti-Flip -> Neo tâm & Ground-Snap).
        """
        pts_xyz = points_3d[:, :3].astype(np.float64)
        body_median_xy = np.median(pts_xyz[:, :2], axis=0)

        if kpts_2d is not None:
            kpts_3d = self.lift_keypoints_to_3d(kpts_2d, pts_xyz, points_2d_proj, ground_z=ground_z)
        else:
            kpts_3d = np.full((17, 3), np.nan, dtype=np.float64)

        valid_kpts_count = int(np.sum(~np.isnan(kpts_3d[:, 0])))

        yaw, yaw_source, triggered = self.estimate_yaw_from_skeleton(
            kpts_3d=kpts_3d,
            kpts_2d=kpts_2d,
            obj_type=obj_type,
            body_center_xy=body_median_xy,
            velocity_vec=velocity_vec,
            enable_anti_flip=enable_anti_flip,
        )

        # Fallback về PCA nếu đối tượng bị che khuất hoàn toàn không nâng được bất kỳ khớp xương nào
        if yaw is None:
            pts_bev = pts_xyz[:, :2] - np.mean(pts_xyz[:, :2], axis=0)
            cov = np.cov(pts_bev, rowvar=False)
            evals, evecs = np.linalg.eigh(cov)
            principal_axis = evecs[:, int(np.argmax(evals))]
            if obj_type.lower() == "pedestrian":
                # Chỉ lấy pháp tuyến khi nhìn trực diện Trước/Sau (bề ngang 2 vai trên ảnh rộng);
                # nếu ở mép ảnh hoặc góc nhìn nghiêng, trục sải chân hoặc vector vận tốc mới là hướng đi
                is_frontal_or_back = True
                if kpts_2d is not None:
                    sh_w_px = abs(float(kpts_2d[L_SH, 0] - kpts_2d[R_SH, 0]))
                    if sh_w_px < 12.0:
                        is_frontal_or_back = False
                if is_frontal_or_back:
                    principal_axis = np.array([principal_axis[1], -principal_axis[0]], dtype=np.float64)
            if enable_anti_flip and kpts_2d is not None:
                principal_axis, triggered = self._apply_three_layer_anti_flip(
                    forward_vec=principal_axis,
                    kpts_3d=kpts_3d,
                    kpts_2d=kpts_2d,
                    body_center_xy=body_median_xy,
                    velocity_vec=velocity_vec,
                )
            yaw = float(np.arctan2(principal_axis[1], principal_axis[0]))
        elif obj_type.lower() in ("cyclist", "motorcyclist") and len(pts_xyz) >= 15:
            # Kết hợp hướng giải phẫu của người lái với trục dọc khung xe 2 bánh (đã khóa chiều theo Pose)
            pts_bev = pts_xyz[:, :2] - np.mean(pts_xyz[:, :2], axis=0)
            cov = np.cov(pts_bev, rowvar=False)
            evals, evecs = np.linalg.eigh(cov)
            ratio = float(np.max(evals) / max(1e-6, np.min(evals)))
            if ratio >= 1.8:
                bike_axis = evecs[:, int(np.argmax(evals))]
                pose_vec = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
                if float(np.dot(bike_axis, pose_vec)) < 0.0:
                    bike_axis = -bike_axis
                blended = 0.60 * pose_vec + 0.40 * bike_axis
                yaw = float(np.arctan2(blended[1], blended[0]))

        c, s = np.cos(-yaw), np.sin(-yaw)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        pts_rotated = pts_xyz[:, :2] @ R.T

        prior_l, prior_w, prior_h = self.priors.get(
            obj_type, self.priors.get("Pedestrian")
        )
        min_xy = np.percentile(pts_rotated, 4, axis=0)
        max_xy = np.percentile(pts_rotated, 96, axis=0)

        obs_l = float(max_xy[0] - min_xy[0])
        obs_w = float(max_xy[1] - min_xy[1])
        final_l = float(np.clip(max(obs_l, prior_l), prior_l * 0.90, prior_l * 1.15))
        final_w = float(np.clip(max(obs_w, prior_w), prior_w * 0.90, prior_w * 1.15))

        # Neo tâm hộp (X, Y) theo giải phẫu học (Anthropometric Center Anchor):
        torso_joints = [kpts_3d[i, :2] for i in (L_HIP, R_HIP, L_SH, R_SH) if not np.isnan(kpts_3d[i, 0])]
        bbox_center_xy = ((min_xy + max_xy) / 2.0) @ R

        if enable_ground_snap and torso_joints:
            anatomical_xy = np.mean(torso_joints, axis=0)
            if obj_type.lower() in ("cyclist", "motorcyclist"):
                heading_unit = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
                anatomical_xy = anatomical_xy + self.cyclist_forward_shift_m * heading_unit
            center_xy = 0.65 * anatomical_xy + 0.35 * bbox_center_xy
        else:
            center_xy = bbox_center_xy

        # Ép đáy hộp chạm mặt phẳng đất RANSAC (Ground-Snap Completion) hoặc dùng biên điểm thô nếu tắt
        z_top = float(np.percentile(pts_xyz[:, 2], 98)) + 0.04
        if enable_ground_snap:
            z_bottom = float(ground_z)
            final_h = float(np.clip(max(z_top - z_bottom, prior_h * 0.95), prior_h * 0.85, prior_h * 1.12))
        else:
            z_bottom = float(np.percentile(pts_xyz[:, 2], 2))
            final_h = float(np.clip(z_top - z_bottom, 0.40, prior_h * 1.15))
        center_z = z_bottom + final_h / 2.0

        box_3d = np.array(
            [center_xy[0], center_xy[1], center_z, final_l, final_w, final_h, yaw],
            dtype=np.float64,
        )
        return PoseBoxFitResult(
            box_3d=box_3d,
            keypoints_3d=kpts_3d,
            valid_keypoints_count=valid_kpts_count,
            yaw_source=yaw_source,
            anti_flip_triggered=triggered,
        )

    def fit_3d_box(
        self,
        points_3d: np.ndarray,
        kpts_2d: Optional[np.ndarray],
        points_2d_proj: np.ndarray,
        ground_z: float,
        obj_type: str = "Pedestrian",
        velocity_vec: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Hàm giao diện chuẩn trả về trực tiếp vector 7 tham số hộp 3D [cx, cy, cz, l, w, h, yaw]."""
        res = self.fit_3d_box_detailed(
            points_3d=points_3d,
            kpts_2d=kpts_2d,
            points_2d_proj=points_2d_proj,
            ground_z=ground_z,
            obj_type=obj_type,
            velocity_vec=velocity_vec,
        )
        return res.box_3d
