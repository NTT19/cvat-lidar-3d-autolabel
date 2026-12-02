"""
Module đọc và quản lý tập dữ liệu chuẩn KITTI 3D Object Detection.

Cấu trúc thư mục chuẩn của KITTI:
    data/kitti/training/
    ├── image_2/      # Ảnh màu RGB Camera bên trái (.png)
    ├── velodyne/     # Đám mây điểm LiDAR 4 kênh [X, Y, Z, reflectance] (.bin, float32)
    ├── calib/        # Ma trận hiệu chuẩn P0..P3, R0_rect, Tr_velo_to_cam (.txt)
    └── label_2/      # Nhãn hộp 2D & 3D Ground Truth (.txt)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union
import cv2
import numpy as np

from .kitti_calib import KITTICalibration, Object3d, read_label_file


@dataclass
class KITTIFrameData:
    """Chứa toàn bộ dữ liệu đồng bộ của 1 khung hình (frame) trên KITTI."""
    sample_id: str
    image_bgr: np.ndarray            # Ảnh màu BGR kích thước (H, W, 3) uint8
    points_velo: np.ndarray          # Đám điểm LiDAR (N, 4) float32: [X, Y, Z, intensity]
    calib: KITTICalibration          # Đối tượng chứa các ma trận hiệu chuẩn 2D <-> 3D
    objects_gt: List[Object3d]       # Danh sách nhãn hộp 3D Ground Truth


class KITTIDataset:
    """Trình đọc dữ liệu KITTI 3D Object Detection."""

    def __init__(
        self,
        root_dir: Union[str, Path],
        valid_classes: Optional[List[str]] = None,
        load_gt: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.image_dir = self.root_dir / "image_2"
        self.velo_dir = self.root_dir / "velodyne"
        self.calib_dir = self.root_dir / "calib"
        self.label_dir = self.root_dir / "label_2"
        self.valid_classes = valid_classes
        self.load_gt = load_gt

        if not self.velo_dir.exists():
            raise FileNotFoundError(
                f"Không tìm thấy thư mục LiDAR tại '{self.velo_dir}'.\n"
                f"Hãy chạy: python3 scripts/download_kitti_sample.py để tải hoặc khởi tạo dữ liệu mẫu."
            )

        self.sample_ids: List[str] = sorted(
            [p.stem for p in self.velo_dir.glob("*.bin")]
        )
        if not self.sample_ids:
            raise RuntimeError(f"Không có file .bin nào trong '{self.velo_dir}'.")

    def __len__(self) -> int:
        return len(self.sample_ids)

    @staticmethod
    def load_velodyne_bin(bin_path: Union[str, Path]) -> np.ndarray:
        """
        Đọc file nhị phân .bin của LiDAR Velodyne HDL-64E.
        Mỗi điểm gồm 4 số thực float32: [X (m), Y (m), Z (m), Reflectance [0..1]].
        """
        scan = np.fromfile(str(bin_path), dtype=np.float32)
        return scan.reshape((-1, 4))

    @staticmethod
    def load_image(img_path: Union[str, Path]) -> np.ndarray:
        """Đọc ảnh RGB (.png / .jpg) bằng OpenCV (trả về định dạng BGR)."""
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Không thể đọc file ảnh: {img_path}")
        return img

    def get_frame(self, idx_or_id: Union[int, str], load_gt: Optional[bool] = None) -> KITTIFrameData:
        """Lấy dữ liệu đồng bộ của frame theo chỉ số index hoặc chuỗi ID (ví dụ '000000')."""
        if isinstance(idx_or_id, int):
            sample_id = self.sample_ids[idx_or_id]
        else:
            sample_id = str(idx_or_id)

        velo_path = self.velo_dir / f"{sample_id}.bin"
        calib_path = self.calib_dir / f"{sample_id}.txt"
        label_path = self.label_dir / f"{sample_id}.txt"

        # Hỗ trợ cả đuôi .png và .jpg
        img_path = self.image_dir / f"{sample_id}.png"
        if not img_path.exists():
            img_path = self.image_dir / f"{sample_id}.jpg"

        points_velo = self.load_velodyne_bin(velo_path)
        image_bgr = self.load_image(img_path)
        calib = KITTICalibration(calib_path)

        should_load_gt = self.load_gt if load_gt is None else load_gt
        if should_load_gt and label_path.exists():
            objects_gt = read_label_file(label_path, valid_classes=self.valid_classes)
        else:
            objects_gt = []

        return KITTIFrameData(
            sample_id=sample_id,
            image_bgr=image_bgr,
            points_velo=points_velo,
            calib=calib,
            objects_gt=objects_gt,
        )
