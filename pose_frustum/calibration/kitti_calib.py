"""
Module Toán học Hiệu chuẩn (Calibration) & Phép chiếu Không gian 2D <-> 3D trên tập dữ liệu KITTI.

Quy ước Hệ trục tọa độ chuẩn của KITTI:
1. Hệ tọa độ LiDAR (Velodyne):
   - X_velo: Hướng về phía trước đầu xe (Forward)
   - Y_velo: Hướng sang bên trái xe (Left)
   - Z_velo: Hướng thẳng đứng lên trời (Up)
2. Hệ tọa độ Camera đã hiệu chỉnh đồng phẳng (Rectified Camera - cam_0 / cam_2):
   - X_rect: Hướng sang bên phải (Right)
   - Y_rect: Hướng thẳng xuống đất (Down)
   - Z_rect: Hướng về phía trước theo trục quang học (Forward / Depth)
3. Hệ tọa độ Ảnh 2D (Pixel):
   - u: Cột pixel từ trái sang phải [0, W)
   - v: Hàng pixel từ trên xuống dưới [0, H)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np


class KITTICalibration:
    """
    Đọc file hiệu chuẩn (calib/*.txt) của KITTI và thực hiện các phép biến đổi
    tọa độ giữa Không gian 3D LiDAR (Velodyne) <-> 3D Camera (Rectified) <-> Ảnh 2D (Pixel).

    Công thức cốt lõi:
        p_rect (4x1) = R0_rect_4x4 @ Tr_velo_to_cam_4x4 @ p_velo (4x1)
        y_hom  (3x1) = P2 (3x4) @ p_rect (4x1)
        (u, v)       = (y_hom[0] / y_hom[2], y_hom[1] / y_hom[2])
    """

    def __init__(self, calib_Input: Union[str, Path, Dict[str, np.ndarray]]) -> None:
        if isinstance(calib_Input, (str, Path)):
            calib_dict = self._read_calib_file(Path(calib_Input))
        elif isinstance(calib_Input, dict):
            calib_dict = calib_Input
        else:
            raise TypeError(f"calib_Input phải là đường dẫn file hoặc dict, nhận được: {type(calib_Input)}")

        # Ma trận chiếu nội tham số + dịch chuyển của Camera màu bên trái (Camera 2): kích thước (3, 4)
        self.P2: np.ndarray = calib_dict["P2"].reshape(3, 4).astype(np.float64)

        # Ma trận xoay hiệu chỉnh đồng phẳng R0_rect: kích thước (3, 3)
        r0_key = "R0_rect" if "R0_rect" in calib_dict else "R_rect"
        self.R0_rect: np.ndarray = calib_dict[r0_key].reshape(3, 3).astype(np.float64)

        # Ma trận ngoại tham số chuyển từ LiDAR sang Camera 0 chưa hiệu chỉnh: kích thước (3, 4)
        tr_key = "Tr_velo_to_cam" if "Tr_velo_to_cam" in calib_dict else "Tr_velo_cam"
        self.Tr_velo_to_cam: np.ndarray = calib_dict[tr_key].reshape(3, 4).astype(np.float64)

        # Mở rộng lên ma trận đồng nhất (Homogeneous 4x4) để nhân chuỗi biến đổi
        self.R0_rect_4x4: np.ndarray = np.eye(4, dtype=np.float64)
        self.R0_rect_4x4[:3, :3] = self.R0_rect

        self.Tr_velo_to_cam_4x4: np.ndarray = np.eye(4, dtype=np.float64)
        self.Tr_velo_to_cam_4x4[:3, :4] = self.Tr_velo_to_cam

        # Ma trận tổng hợp chuyển trực tiếp từ 3D LiDAR (Velodyne) -> 3D Rectified Camera (4x4)
        self.Velo_to_Rect_4x4: np.ndarray = self.R0_rect_4x4 @ self.Tr_velo_to_cam_4x4

        # Ma trận nghịch đảo chuyển từ 3D Rectified Camera -> 3D LiDAR (Velodyne) (4x4)
        self.Rect_to_Velo_4x4: np.ndarray = np.linalg.inv(self.Velo_to_Rect_4x4)

        # Ma trận chiếu tổng hợp 3x4 từ 3D LiDAR (Velodyne) -> Tọa độ đồng nhất trên Ảnh 2D Camera 2:
        # P_velo_to_img = P2 (3x4) @ R0_rect (4x4) @ Tr_velo_to_cam (4x4)
        self.P_velo_to_img: np.ndarray = self.P2 @ self.Velo_to_Rect_4x4

        # Trích xuất tiêu cự và tâm quang học từ P2
        self.f_u: float = float(self.P2[0, 0])
        self.f_v: float = float(self.P2[1, 1])
        self.c_u: float = float(self.P2[0, 2])
        self.c_v: float = float(self.P2[1, 2])

    @staticmethod
    def _read_calib_file(filepath: Path) -> Dict[str, np.ndarray]:
        """Đọc file text hiệu chuẩn chuẩn KITTI thành dictionary các mảng NumPy."""
        if not filepath.exists():
            raise FileNotFoundError(f"Không tìm thấy file hiệu chuẩn: {filepath}")

        data: Dict[str, np.ndarray] = {}
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or ":" not in line:
                    continue
                key, value = line.split(":", 1)
                key = key.strip()
                try:
                    vals = [float(x) for x in value.strip().split()]
                except ValueError:
                    # Bỏ qua các dòng metadata chuỗi ngày giờ như 'calib_time: 09-Jan-2012 13:57:47'
                    continue
                data[key] = np.array(vals, dtype=np.float64)
        return data

    @staticmethod
    def cart_to_hom(pts: np.ndarray) -> np.ndarray:
        """
        Chuyển tọa độ Descartes (N, 3) sang tọa độ đồng nhất Homogeneous (N, 4) bằng cách ghép cột 1.
        """
        if pts.ndim != 2 or pts.shape[1] < 3:
            raise ValueError(f"Đầu vào cart_to_hom phải có chiều (N, >=3), nhận được {pts.shape}")
        ones = np.ones((pts.shape[0], 1), dtype=pts.dtype)
        return np.hstack((pts[:, :3], ones))

    # =========================================================================
    # Các phép biến đổi hệ tọa độ 3D <-> 3D và 3D -> 2D
    # =========================================================================

    def velo_to_rect(self, pts_velo: np.ndarray) -> np.ndarray:
        """
        Biến đổi đám điểm từ hệ LiDAR (X trước, Y trái, Z lên) sang hệ Camera Rectified (X phải, Y xuống, Z sâu).
        Công thức: X_rect = (R0_rect_4x4 @ Tr_velo_to_cam_4x4 @ X_velo_hom^T)^T

        Args:
            pts_velo: Mảng (N, 3) hoặc (N, 4) chứa [X, Y, Z, (intensity)].
        Returns:
            pts_rect: Mảng (N, 3) chứa [X_rect, Y_rect, Z_rect].
        """
        pts_velo_hom = self.cart_to_hom(pts_velo)
        pts_rect_hom = pts_velo_hom @ self.Velo_to_Rect_4x4.T
        return pts_rect_hom[:, :3]

    def rect_to_velo(self, pts_rect: np.ndarray) -> np.ndarray:
        """
        Biến đổi đám điểm từ hệ Camera Rectified (X phải, Y xuống, Z sâu) ngược về hệ LiDAR (X trước, Y trái, Z lên).

        Args:
            pts_rect: Mảng (N, 3) trong hệ tọa độ Camera Rectified.
        Returns:
            pts_velo: Mảng (N, 3) trong hệ tọa độ LiDAR Velodyne.
        """
        pts_rect_hom = self.cart_to_hom(pts_rect)
        pts_velo_hom = pts_rect_hom @ self.Rect_to_Velo_4x4.T
        return pts_velo_hom[:, :3]

    def rect_to_img(self, pts_rect: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Chiếu các điểm 3D trong hệ Camera Rectified lên mặt phẳng ảnh 2D của Camera 2 (P2).

        Args:
            pts_rect: Mảng (N, 3) [X_rect, Y_rect, Z_rect].
        Returns:
            pts_2d: Mảng (N, 2) chứa tọa độ pixel [u, v].
            depths: Mảng (N,) chứa độ sâu Z_rect (khoảng cách theo trục quang học của camera).
        """
        pts_rect_hom = self.cart_to_hom(pts_rect)
        pts_2d_hom = pts_rect_hom @ self.P2.T  # (N, 3)

        # Tránh chia cho 0 khi điểm nằm ngay mặt phẳng tâm quang học
        w = np.where(np.abs(pts_2d_hom[:, 2]) < 1e-8, 1e-8, pts_2d_hom[:, 2])
        u = pts_2d_hom[:, 0] / w
        v = pts_2d_hom[:, 1] / w
        pts_2d = np.column_stack((u, v))
        depths = pts_rect[:, 2]
        return pts_2d, depths

    def velo_to_img(
        self,
        pts_velo: np.ndarray,
        img_shape: Optional[Tuple[int, int]] = None,
        min_depth: float = 0.1,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Chiếu trực tiếp đám mây điểm 3D LiDAR (Velodyne) lên ảnh 2D Camera 2 và trả về mặt nạ lọc góc nhìn (FOV).

        Args:
            pts_velo: Mảng (N, 3) hoặc (N, 4) điểm LiDAR.
            img_shape: Tuple (H, W) của ảnh RGB để lọc các điểm rơi vào khung hình. Nếu None, chỉ lọc Z_rect > min_depth.
            min_depth: Độ sâu tối thiểu phía trước camera (m), mặc định 0.1m.

        Returns:
            pts_2d: Mảng (N, 2) tọa độ pixel [u, v] cho mọi điểm đầu vào.
            depths: Mảng (N,) độ sâu Z_rect (m).
            fov_mask: Mảng boolean (N,) đánh dấu các điểm hợp lệ nằm phía trước camera và trong khung ảnh (H, W).
        """
        pts_rect = self.velo_to_rect(pts_velo)
        pts_2d, depths = self.rect_to_img(pts_rect)

        fov_mask = depths >= min_depth
        if img_shape is not None:
            img_h, img_w = img_shape[:2]
            fov_mask &= (
                (pts_2d[:, 0] >= 0.0)
                & (pts_2d[:, 0] < float(img_w))
                & (pts_2d[:, 1] >= 0.0)
                & (pts_2d[:, 1] < float(img_h))
            )

        return pts_2d, depths, fov_mask


class Object3d:
    """
    Biểu diễn một nhãn đối tượng Ground Truth trong file label_2/*.txt của KITTI.

    Định dạng chuẩn mỗi dòng trong KITTI label_2 (15 cột):
        type, truncated, occluded, alpha,
        bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax,
        h, w, l,
        x, y, z,
        ry
    Lưu ý:
        - (x, y, z) trong file KITTI là tọa độ TÂM MẶT ĐÁY của hộp 3D trong hệ Camera Rectified.
        - ry là góc xoay quanh trục Y_rect (hướng xuống) trong khoảng [-pi, pi].
    """

    def __init__(self, line: str) -> None:
        parts = line.strip().split()
        if len(parts) < 15:
            raise ValueError(f"Dòng label KITTI không hợp lệ (cần >= 15 trường): {line}")

        self.cls_type: str = parts[0]
        self.truncation: float = float(parts[1])
        self.occlusion: int = int(float(parts[2]))
        self.alpha: float = float(parts[3])

        # Hộp 2D trên ảnh [xmin, ymin, xmax, ymax]
        self.box2d: np.ndarray = np.array([float(x) for x in parts[4:8]], dtype=np.float64)

        # Kích thước 3D (mét)
        self.h: float = float(parts[8])   # Chiều cao (Height)
        self.w: float = float(parts[9])   # Chiều rộng (Width)
        self.l: float = float(parts[10])  # Chiều dài (Length)

        # Tọa độ tâm đáy hộp trong hệ Camera Rectified (X_rect, Y_rect, Z_rect)
        self.t_rect: np.ndarray = np.array([float(x) for x in parts[11:14]], dtype=np.float64)

        # Góc xoay quanh trục Y_rect của Camera [-pi, pi]
        self.ry: float = float(parts[14])
        self.score: float = float(parts[15]) if len(parts) >= 16 else 1.0

    def compute_box_3d_rect(self) -> np.ndarray:
        """
        Tính tọa độ 8 đỉnh của hộp 3D trong hệ tọa độ Camera Rectified.

        Thứ tự 8 đỉnh:
            - 0, 1, 2, 3: 4 đỉnh mặt đáy (0-1 là cạnh mặt trước hướng đầu xe)
            - 4, 5, 6, 7: 4 đỉnh mặt trên tương ứng với 0, 1, 2, 3
        Returns:
            corners_rect: Mảng (8, 3) trong hệ Camera Rectified.
        """
        c, s = np.cos(self.ry), np.sin(self.ry)
        R_y = np.array([
            [c,  0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ], dtype=np.float64)

        l, w, h = self.l, self.w, self.h
        # Đỉnh 0, 1, 4, 5 nằm ở mặt trước (+l/2 theo hướng xe)
        x_corners = np.array([l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2], dtype=np.float64)
        # Trong hệ Camera Rectified, trục Y hướng xuống dưới nên đỉnh trên có y = -h
        y_corners = np.array([0.0, 0.0, 0.0, 0.0, -h, -h, -h, -h], dtype=np.float64)
        z_corners = np.array([w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2], dtype=np.float64)

        corners_local = np.vstack((x_corners, y_corners, z_corners))  # (3, 8)
        corners_rect = (R_y @ corners_local).T + self.t_rect          # (8, 3)
        return corners_rect

    def compute_box_3d_velo(self, calib: KITTICalibration) -> np.ndarray:
        """
        Tính tọa độ 8 đỉnh của hộp 3D trong hệ tọa độ LiDAR (Velodyne).

        Returns:
            corners_velo: Mảng (8, 3) trong hệ LiDAR (X trước, Y trái, Z lên).
        """
        corners_rect = self.compute_box_3d_rect()
        return calib.rect_to_velo(corners_rect)

    def to_lidar_box_params(self, calib: KITTICalibration) -> np.ndarray:
        """
        Chuyển thông số hộp từ chuẩn Camera KITTI sang vector 7 tham số chuẩn LiDAR:
            [center_x, center_y, center_z, l, w, h, yaw_velo]
        Trong đó:
            - (center_x, center_y, center_z) là tâm hình học chính giữa hộp trong hệ LiDAR.
            - yaw_velo = -ry - pi/2 (chuẩn hóa về [-pi, pi]).
        """
        # Tâm hình học trong hệ Camera Rectified là [x, y - h/2, z]
        center_rect = np.array([[self.t_rect[0], self.t_rect[1] - self.h / 2.0, self.t_rect[2]]], dtype=np.float64)
        center_velo = calib.rect_to_velo(center_rect)[0]

        yaw_velo = -self.ry - np.pi / 2.0
        yaw_velo = float(np.arctan2(np.sin(yaw_velo), np.cos(yaw_velo)))
        return np.array([center_velo[0], center_velo[1], center_velo[2], self.l, self.w, self.h, yaw_velo], dtype=np.float64)

    def project_to_2d_image(
        self, calib: KITTICalibration
    ) -> Optional[np.ndarray]:
        """
        Chiếu 8 đỉnh của hộp 3D lên mặt phẳng ảnh 2D Camera 2.
        Trả về None nếu bất kỳ đỉnh nào của hộp nằm phía sau mặt phẳng camera (Z_rect <= 0.1m).

        Returns:
            corners_2d: Mảng (8, 2) tọa độ pixel [u, v] hoặc None.
        """
        corners_rect = self.compute_box_3d_rect()
        if np.any(corners_rect[:, 2] <= 0.1):
            return None
        corners_2d, _ = calib.rect_to_img(corners_rect)
        return corners_2d


def read_label_file(
    label_path: Union[str, Path],
    valid_classes: Optional[List[str]] = None,
) -> List[Object3d]:
    """
    Đọc toàn bộ các đối tượng 3D Ground Truth từ một file label_2/*.txt của KITTI.

    Args:
        label_path: Đường dẫn tới file .txt.
        valid_classes: Danh sách các class muốn giữ lại (ví dụ: ['Car', 'Pedestrian', 'Cyclist']).
                       Nếu None, giữ lại tất cả các đối tượng khác 'DontCare'.
    """
    path = Path(label_path)
    if not path.exists():
        return []

    objects: List[Object3d] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = Object3d(line)
            if valid_classes is not None:
                if obj.cls_type not in valid_classes:
                    continue
            elif obj.cls_type == "DontCare":
                continue
            objects.append(obj)
    return objects
