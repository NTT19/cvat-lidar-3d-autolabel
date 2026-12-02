"""
Module Tách mặt đất 3D (3D Ground Plane Removal) bằng thuật toán RANSAC.

Tìm phương trình mặt phẳng đường đi:
    a*X + b*Y + c*Z + d = 0   (với ||(a, b, c)|| = 1, c > 0 hướng lên trên)
Giúp:
1. Loại bỏ toàn bộ điểm mặt đường trước khi đưa vào phân cụm DBSCAN (ngăn các vật thể bị nối dính qua mặt đất).
2. Cung cấp hàm tính độ cao mặt đất cục bộ Z_ground(X, Y) = -(a*X + b*Y + d) / c để neo đáy hộp 3D (Ground-Snap).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class GroundPlaneResult:
    """Kết quả tách mặt phẳng mặt đất bằng RANSAC."""
    plane_model: np.ndarray        # Vector 4 hệ số [a, b, c, d] của mặt phẳng aX + bY + cZ + d = 0
    ground_mask: np.ndarray        # Mảng boolean (N,) đánh dấu các điểm thuộc mặt đất
    non_ground_points: np.ndarray  # Các điểm vật thể trên mặt đất (M, C)
    ground_points: np.ndarray      # Các điểm thuộc mặt phẳng đất (K, C)

    def get_ground_z(self, x: float, y: float) -> float:
        """Tính cao độ mặt đất Z_ground tại vị trí (x, y) bất kỳ trong hệ LiDAR."""
        a, b, c, d = self.plane_model
        if abs(c) < 1e-6:
            return -1.73
        return float(-(a * x + b * y + d) / c)


class RANSACGroundRemover:
    """
    Thuật toán RANSAC tìm và tách mặt phẳng mặt đất từ đám mây điểm LiDAR.
    Hỗ trợ tăng tốc bằng C++ của Open3D (segment_plane) kết hợp bộ lọc pháp tuyến thẳng đứng
    và cơ chế RANSAC NumPy dự phòng đảm bảo mặt phẳng tìm được luôn là mặt đường thực tế.
    """

    def __init__(
        self,
        distance_threshold: float = 0.15,
        ransac_n: int = 3,
        num_iterations: int = 300,
        min_normal_z: float = 0.85,
        sensor_height: float = 1.73,
        seed: int = 42,
    ) -> None:
        self.distance_threshold = distance_threshold
        self.ransac_n = ransac_n
        self.num_iterations = num_iterations
        self.min_normal_z = min_normal_z
        self.sensor_height = sensor_height
        self.seed = seed

    def filter_ground_candidates(self, points_velo: np.ndarray) -> np.ndarray:
        """
        Chỉ lấy các điểm ứng viên ở vùng thấp gần mặt đường (-2.6m <= Z <= -1.1m và X < 45m)
        để RANSAC không bị hút nhầm vào mặt tường tòa nhà hoặc sườn xe tải lớn.
        """
        z = points_velo[:, 2]
        x = points_velo[:, 0]
        y = points_velo[:, 1]
        return (
            (z >= -self.sensor_height - 0.85)
            & (z <= -self.sensor_height + 0.55)
            & (x >= -15.0)
            & (x <= 50.0)
            & (np.abs(y) <= 25.0)
        )

    def _fit_plane_numpy_ransac(self, candidate_pts: np.ndarray) -> np.ndarray:
        """Thuật toán RANSAC thuần NumPy có kiểm tra pháp tuyến thẳng đứng |c| >= min_normal_z."""
        n_pts = len(candidate_pts)
        if n_pts < 10:
            return np.array([0.0, 0.0, 1.0, self.sensor_height], dtype=np.float64)

        rng = np.random.default_rng(self.seed)
        best_inliers = -1
        best_model = np.array([0.0, 0.0, 1.0, self.sensor_height], dtype=np.float64)

        xyz = candidate_pts[:, :3].astype(np.float64)
        for _ in range(self.num_iterations):
            idx = rng.choice(n_pts, size=3, replace=False)
            p1, p2, p3 = xyz[idx[0]], xyz[idx[1]], xyz[idx[2]]

            normal = np.cross(p2 - p1, p3 - p1)
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-8:
                continue
            normal /= norm_len
            if normal[2] < 0:
                normal = -normal

            # Loại ngay mặt phẳng nghiêng hoặc tường đứng
            if normal[2] < self.min_normal_z:
                continue

            d = -float(np.dot(normal, p1))
            dists = np.abs(xyz @ normal + d)
            inlier_count = int(np.sum(dists <= self.distance_threshold))

            if inlier_count > best_inliers:
                best_inliers = inlier_count
                best_model = np.array([normal[0], normal[1], normal[2], d], dtype=np.float64)

        # Tinh chỉnh lại mặt phẳng bằng SVD trên tập inliers tốt nhất
        a, b, c, d = best_model
        inlier_mask = np.abs(xyz @ np.array([a, b, c]) + d) <= self.distance_threshold
        if np.sum(inlier_mask) >= 6:
            inlier_pts = xyz[inlier_mask]
            centroid = np.mean(inlier_pts, axis=0)
            _, _, vh = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
            normal = vh[-1, :]
            if normal[2] < 0:
                normal = -normal
            if normal[2] >= self.min_normal_z:
                d_refined = -float(np.dot(normal, centroid))
                best_model = np.array([normal[0], normal[1], normal[2], d_refined], dtype=np.float64)

        return best_model

    def process(self, points_velo: np.ndarray) -> GroundPlaneResult:
        """
        Tách mặt phẳng mặt đất khỏi đám mây điểm LiDAR.

        Args:
            points_velo: Mảng (N, 3) hoặc (N, 4) chứa điểm LiDAR.
        Returns:
            GroundPlaneResult chứa hệ số mặt phẳng [a, b, c, d], mặt nạ điểm đất và các tập điểm đã tách.
        """
        cand_mask = self.filter_ground_candidates(points_velo)
        candidates = points_velo[cand_mask, :3]

        plane_model = None
        if len(candidates) >= 20:
            try:
                import open3d as o3d

                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(candidates.astype(np.float64))
                model, _ = pcd.segment_plane(
                    distance_threshold=self.distance_threshold,
                    ransac_n=self.ransac_n,
                    num_iterations=self.num_iterations,
                )
                model = np.array(model, dtype=np.float64)
                if model[2] < 0:
                    model = -model
                if model[2] >= self.min_normal_z:
                    plane_model = model
            except Exception:
                plane_model = None

        if plane_model is None:
            plane_model = self._fit_plane_numpy_ransac(candidates)

        # Tính khoảng cách từ toàn bộ điểm LiDAR tới mặt phẳng đất vừa tìm được
        a, b, c, d = plane_model
        xyz = points_velo[:, :3].astype(np.float64)
        signed_dists = xyz @ np.array([a, b, c], dtype=np.float64) + d
        ground_mask = np.abs(signed_dists) <= self.distance_threshold

        return GroundPlaneResult(
            plane_model=plane_model,
            ground_mask=ground_mask,
            non_ground_points=points_velo[~ground_mask],
            ground_points=points_velo[ground_mask],
        )
