"""
Kiến trúc Hệ thống 2 Nhánh Tự thích ứng (Adaptive Dual-Branch 3D Auto-Labeling Pipeline):
- Nhánh A (Rigid Vehicles - Car / Truck / Bus): L-Shape Fitting trên mặt phẳng BEV.
- Nhánh B (Vulnerable Road Users - Pedestrian / Cyclist / Motorcyclist):
  3D Rider-Bike Coupling + Mini-Frustum Keypoint Lifting + Pose-Guided Yaw + 3-Layer Anti-Flip + Ground-Snap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from pose_frustum.calibration.kitti_dataset import KITTIFrameData
from pose_frustum.perception_2d.detector_2d import Detection2D, Perception2DWrapper
from pose_frustum.pointcloud_proc.frustum_cluster import FrustumDBSCANClusterer
from pose_frustum.pointcloud_proc.ground_removal import GroundPlaneResult, RANSACGroundRemover
from pose_frustum.quality_control.lqs_scorer import LabelQualityScorer, LQSAssessment

from .l_shape_fitter import LShapeBoxFitter, compute_2d_reprojection_iou
from .pose_box_fitter import PoseBoxFitResult, PoseGuided3DBoxFitter


@dataclass
class AutoLabeledObject3D:
    """Thông tin đầy đủ của 1 đối tượng được gán nhãn 3D tự động bởi hệ thống Dual-Branch."""
    cls_type: str
    box_3d: np.ndarray                         # [cx, cy, cz, l, w, h, yaw] trong hệ LiDAR (7,)
    branch_used: str                           # 'Branch_A_LShape' hoặc 'Branch_B_PoseGuided'
    cluster_points_3d: np.ndarray              # Cụm điểm 3D sau khi lọc DBSCAN (K, 4)
    detection_2d: Detection2D                  # Kết quả 2D Mask + 2D Pose tương ứng
    lqs: LQSAssessment                         # Điểm chất lượng nhãn LQS & Cờ Xanh/Vàng/Đỏ
    keypoints_3d: Optional[np.ndarray] = None  # Tọa độ 17 khớp xương 3D (17, 3) cho VRU
    yaw_source: str = "l_shape"
    anti_flip_triggered: List[str] = field(default_factory=list)
    track_id: int = -1                         # ID theo vết đa khung hình (3D Multi-Object Track ID)


@dataclass
class _TrackState3D:
    """Trạng thái theo vết 3D BEV & Khung xương (Skeleton Keypoints) của một đối tượng qua chuỗi khung hình liên tiếp."""
    track_id: int
    cls_group: str
    cls_type: str
    last_xy: np.ndarray
    velocity_xy: np.ndarray
    last_yaw: float
    missed_frames: int = 0
    hits: int = 1
    last_box2d: Optional[np.ndarray] = None
    last_keypoints_2d: Optional[np.ndarray] = None
    last_keypoints_3d: Optional[np.ndarray] = None
    last_med_xy: Optional[np.ndarray] = None


class AdaptiveDualBranchPipeline:
    """
    Hệ thống Tự động Gán nhãn 3D Đa nhánh (Dual-Branch Auto-Labeling Pipeline) tích hợp 3D Multi-Object Tracking.
    Hỗ trợ cấu hình bật/tắt từng thành phần để chạy thực nghiệm Ablation Study khách quan.
    """

    def __init__(
        self,
        use_sam_mask: bool = True,
        enable_pose_branch: bool = True,
        enable_anti_flip: bool = True,
        enable_ground_snap: bool = True,
        enable_rider_bike_coupling: bool = True,
        base_fitting_method: str = "l_shape",
        max_track_age: int = 5,
    ) -> None:
        self.use_sam_mask = use_sam_mask
        self.enable_pose_branch = enable_pose_branch
        self.enable_anti_flip = enable_anti_flip
        self.enable_ground_snap = enable_ground_snap
        self.enable_rider_bike_coupling = enable_rider_bike_coupling
        self.base_fitting_method = base_fitting_method
        self.max_track_age = max_track_age

        self.ground_remover = RANSACGroundRemover()
        self.perception_2d = Perception2DWrapper(backend="auto")
        self.clusterer = FrustumDBSCANClusterer(eps=0.65, min_samples=5, mask_erosion_pixels=2)
        self.l_shape_fitter = LShapeBoxFitter()
        self.pose_fitter = PoseGuided3DBoxFitter()
        self.lqs_scorer = LabelQualityScorer()

        # Bộ quản lý quỹ đạo 3D Multi-Object Tracking (3D MOT) xuyên suốt chuỗi frame
        self._active_tracks: List[_TrackState3D] = []
        self._next_track_id: int = 1

    def reset_temporal_state(self) -> None:
        self._active_tracks.clear()
        self._next_track_id = 1

    @staticmethod
    def _class_group(cls_type: str) -> str:
        if cls_type in ("Car", "Van", "Truck", "Bus"):
            return "vehicle"
        if cls_type in ("Cyclist", "Bicycle", "Motorcycle"):
            return "cyclist"
        return "pedestrian"

    @classmethod
    def _gate_distance(cls, cls_type: str) -> float:
        grp = cls._class_group(cls_type)
        if grp == "vehicle":
            return 3.8
        if grp == "cyclist":
            return 2.2
        return 1.6

    def _find_matching_track(
        self,
        cls_type: str,
        current_xy: np.ndarray,
        box2d: Optional[np.ndarray] = None,
    ) -> Optional[_TrackState3D]:
        grp = self._class_group(cls_type)
        candidates = [t for t in self._active_tracks if t.cls_group == grp]
        if not candidates:
            return None
        curr_u = 0.5 * float(box2d[0] + box2d[2]) if box2d is not None else None
        costs = []
        raw_dists = []
        for t in candidates:
            pred_xy = (t.last_med_xy if t.last_med_xy is not None else t.last_xy) + t.velocity_xy
            d_xy = float(np.linalg.norm(current_xy - pred_xy))
            raw_dists.append(d_xy)
            u_pen = 0.0
            if curr_u is not None and t.last_box2d is not None:
                prev_u = 0.5 * float(t.last_box2d[0] + t.last_box2d[2])
                u_pen = 0.005 * abs(curr_u - prev_u)
            costs.append(d_xy + u_pen)
        best_idx = int(np.argmin(costs))
        if raw_dists[best_idx] < self._gate_distance(cls_type):
            return candidates[best_idx]
        return None

    def _estimate_velocity_vec(
        self,
        cls_type: str,
        current_xy: np.ndarray,
        box2d: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        tr = self._find_matching_track(cls_type, current_xy, box2d=box2d)
        if tr is not None:
            ref_xy = tr.last_med_xy if tr.last_med_xy is not None else tr.last_xy
            raw_vel = (current_xy - ref_xy) / float(max(1, tr.missed_frames + 1))
            return 0.6 * raw_vel + 0.4 * tr.velocity_xy if tr.hits >= 2 else raw_vel
        return None

    @staticmethod
    def _pre_smooth_detection_keypoints_2d(tr: _TrackState3D, det: Detection2D) -> None:
        """
        Làm mượt và khôi phục sớm các khớp 2D bị rớt/yếu từ Track liền trước TRƯỚC khi nâng lên 3D
        và đóng hộp Cuboid, ngăn chặn việc rớt khớp ở biên ảnh kéo sai góc Cuboid.
        """
        if tr.last_keypoints_2d is None or tr.last_box2d is None or tr.missed_frames > 2:
            return
        curr_k2d = det.keypoints_2d
        curr_box2d = det.box2d
        prev_k2d = tr.last_keypoints_2d
        du = 0.5 * float(curr_box2d[0] + curr_box2d[2]) - 0.5 * float(tr.last_box2d[0] + tr.last_box2d[2])
        dv = 0.5 * float(curr_box2d[1] + curr_box2d[3]) - 0.5 * float(tr.last_box2d[1] + tr.last_box2d[3])

        if curr_k2d is not None:
            k2d = curr_k2d.copy()
            for j in range(min(len(k2d), len(prev_k2d))):
                c_conf = float(k2d[j, 2])
                p_conf = float(prev_k2d[j, 2])
                pred_u = float(prev_k2d[j, 0]) + du
                pred_v = float(prev_k2d[j, 1]) + dv
                if c_conf >= 0.30 and p_conf >= 0.30:
                    k2d[j, 0] = 0.75 * float(k2d[j, 0]) + 0.25 * pred_u
                    k2d[j, 1] = 0.75 * float(k2d[j, 1]) + 0.25 * pred_v
                elif c_conf < 0.30 and p_conf >= 0.40:
                    k2d[j, 0] = pred_u
                    k2d[j, 1] = pred_v
                    k2d[j, 2] = round(0.75 * p_conf, 3)
            det.keypoints_2d = k2d
        else:
            k2d = prev_k2d.copy()
            k2d[:, 0] += du
            k2d[:, 1] += dv
            k2d[:, 2] *= 0.80
            det.keypoints_2d = k2d

    @staticmethod
    def _smooth_and_propagate_keypoints(tr: _TrackState3D, obj: AutoLabeledObject3D) -> None:
        """
        Theo vết và làm mượt khung xương 17 khớp (2D & 3D Skeleton Keypoint Tracking) liên khung hình:
        - Nếu đối tượng VRU có khớp xương ở frame trước và frame hiện tại: làm mượt EMA tọa độ khớp
          theo độ dịch chuyển của tâm hộp 2D/3D để khử rung (jitter) giữa các frame.
        - Nếu một số khớp xương bị che khuất tạm thời ở frame hiện tại (`conf < 0.25`) nhưng rõ ở frame trước
          (`conf >= 0.35`), tự động nội suy/khôi phục vị trí khớp từ quỹ đạo frame trước.
        """
        curr_k2d = obj.detection_2d.keypoints_2d
        curr_box2d = obj.detection_2d.box2d

        if curr_k2d is not None and tr.last_keypoints_2d is not None and tr.last_box2d is not None and tr.missed_frames <= 2:
            k2d = curr_k2d.copy()
            prev_k2d = tr.last_keypoints_2d
            prev_cx = 0.5 * float(tr.last_box2d[0] + tr.last_box2d[2])
            prev_cy = 0.5 * float(tr.last_box2d[1] + tr.last_box2d[3])
            curr_cx = 0.5 * float(curr_box2d[0] + curr_box2d[2])
            curr_cy = 0.5 * float(curr_box2d[1] + curr_box2d[3])
            du = curr_cx - prev_cx
            dv = curr_cy - prev_cy

            for j in range(min(len(k2d), len(prev_k2d))):
                c_conf = float(k2d[j, 2])
                p_conf = float(prev_k2d[j, 2])
                pred_u = float(prev_k2d[j, 0]) + du
                pred_v = float(prev_k2d[j, 1]) + dv
                if c_conf >= 0.25 and p_conf >= 0.25:
                    k2d[j, 0] = 0.75 * float(k2d[j, 0]) + 0.25 * pred_u
                    k2d[j, 1] = 0.75 * float(k2d[j, 1]) + 0.25 * pred_v
                elif c_conf < 0.25 and p_conf >= 0.35:
                    k2d[j, 0] = pred_u
                    k2d[j, 1] = pred_v
                    k2d[j, 2] = round(0.75 * p_conf, 3)
            obj.detection_2d.keypoints_2d = k2d
        elif curr_k2d is None and tr.last_keypoints_2d is not None and tr.last_box2d is not None and tr.missed_frames <= 2:
            # Toàn bộ pose 2D bị rớt ở frame hiện tại -> dịch chuyển khung xương từ frame trước theo hộp 2D
            prev_k2d = tr.last_keypoints_2d.copy()
            du = 0.5 * float(curr_box2d[0] + curr_box2d[2]) - 0.5 * float(tr.last_box2d[0] + tr.last_box2d[2])
            dv = 0.5 * float(curr_box2d[1] + curr_box2d[3]) - 0.5 * float(tr.last_box2d[1] + tr.last_box2d[3])
            prev_k2d[:, 0] += du
            prev_k2d[:, 1] += dv
            prev_k2d[:, 2] *= 0.75
            obj.detection_2d.keypoints_2d = prev_k2d

        if obj.keypoints_3d is not None and tr.last_keypoints_3d is not None and tr.missed_frames <= 2:
            k3d = obj.keypoints_3d.copy()
            prev_k3d = tr.last_keypoints_3d
            d_xy = obj.box_3d[:2] - tr.last_xy
            for j in range(min(len(k3d), len(prev_k3d))):
                c_valid = not np.any(np.isnan(k3d[j]))
                p_valid = not np.any(np.isnan(prev_k3d[j]))
                if c_valid and p_valid:
                    pred_xyz = prev_k3d[j].copy()
                    pred_xyz[:2] += d_xy
                    k3d[j] = 0.75 * k3d[j] + 0.25 * pred_xyz
                elif (not c_valid) and p_valid:
                    pred_xyz = prev_k3d[j].copy()
                    pred_xyz[:2] += d_xy
                    k3d[j] = pred_xyz
            obj.keypoints_3d = k3d

        if obj.detection_2d.keypoints_2d is not None:
            tr.last_keypoints_2d = obj.detection_2d.keypoints_2d.copy()
        if obj.keypoints_3d is not None:
            tr.last_keypoints_3d = obj.keypoints_3d.copy()
        tr.last_box2d = obj.detection_2d.box2d.copy()

    def _assign_3d_tracks(self, objects: List[AutoLabeledObject3D]) -> None:
        """
        Gán `track_id` liên khung hình cho các đối tượng 3D trên frame hiện tại bằng thuật toán
        so khớp khoảng cách 3D BEV có dự đoán vận tốc (Constant-Velocity 3D BEV Association).
        """
        for tr in self._active_tracks:
            tr.missed_frames += 1

        unmatched_obj_indices = set(range(len(objects)))
        avail_track_indices = set(range(len(self._active_tracks)))

        # Tạo danh sách tất cả các cặp (dist, track_idx, obj_idx) hợp lệ cùng nhóm đối tượng
        # (Cho phép liên kết cả trường hợp Cyclist vừa mới ghép được xe đạp ở frame hiện tại với Track VRU liền trước)
        candidate_pairs: List[Tuple[float, int, int]] = []
        for t_idx in avail_track_indices:
            tr = self._active_tracks[t_idx]
            pred_xy = tr.last_xy + tr.velocity_xy
            for o_idx in unmatched_obj_indices:
                obj = objects[o_idx]
                obj_grp = self._class_group(obj.cls_type)
                same_group = obj_grp == tr.cls_group
                vru_upgrade = (tr.cls_group == "pedestrian" and obj_grp == "cyclist")
                if not (same_group or vru_upgrade):
                    continue
                dist = float(np.linalg.norm(obj.box_3d[:2] - pred_xy))
                gate = 1.25 if vru_upgrade else self._gate_distance(obj.cls_type)
                if dist <= gate:
                    # Ưu tiên khớp đúng nhóm và đúng vị trí ngang trên ảnh 2D (tránh đảo ID khi 2 người đi sát cạnh nhau)
                    u_pen = 0.0
                    if tr.last_box2d is not None and obj.detection_2d is not None:
                        prev_u = 0.5 * float(tr.last_box2d[0] + tr.last_box2d[2])
                        curr_u = 0.5 * float(obj.detection_2d.box2d[0] + obj.detection_2d.box2d[2])
                        u_pen = 0.018 * abs(curr_u - prev_u)
                    sort_cost = dist + u_pen + (0.0 if same_group else 0.35)
                    candidate_pairs.append((sort_cost, t_idx, o_idx))

        candidate_pairs.sort(key=lambda x: x[0])
        for _, t_idx, o_idx in candidate_pairs:
            if t_idx not in avail_track_indices or o_idx not in unmatched_obj_indices:
                continue
            avail_track_indices.remove(t_idx)
            unmatched_obj_indices.remove(o_idx)

            tr = self._active_tracks[t_idx]
            obj = objects[o_idx]
            self._smooth_and_propagate_keypoints(tr, obj)
            new_xy = obj.box_3d[:2].copy()
            dt = max(1, tr.missed_frames)
            inst_vel = (new_xy - tr.last_xy) / float(dt)
            tr.velocity_xy = 0.65 * inst_vel + 0.35 * tr.velocity_xy if tr.hits >= 2 else inst_vel
            tr.last_xy = new_xy
            if len(obj.cluster_points_3d) > 0:
                tr.last_med_xy = np.median(obj.cluster_points_3d[:, :2], axis=0).astype(np.float64)

            # Khóa bán cầu 180° & làm mượt góc xoay Yaw theo quỹ đạo (Circular EMA) cho cả Ô tô và VRU
            curr_yaw = float(obj.box_3d[6])
            if self.enable_anti_flip and tr.hits >= 1:
                yaw_diff = float(np.arctan2(np.sin(curr_yaw - tr.last_yaw), np.cos(curr_yaw - tr.last_yaw)))
                # Nếu góc mới bị lật ngược > 90° (hiện tượng nhảy 180° giữa 2 frame liên tiếp), đảo lại về cùng chiều với Track
                allow_second_frame_oncoming_fix = (
                    tr.hits == 1
                    and float(obj.box_3d[1]) >= 4.8
                    and float(inst_vel[0]) <= -0.35
                    and np.cos(curr_yaw) < 0.0
                )
                if abs(yaw_diff) > np.deg2rad(95.0) and not allow_second_frame_oncoming_fix:
                    curr_yaw = float(np.arctan2(np.sin(curr_yaw + np.pi), np.cos(curr_yaw + np.pi)))
                    yaw_diff = float(np.arctan2(np.sin(curr_yaw - tr.last_yaw), np.cos(curr_yaw - tr.last_yaw)))
                if abs(yaw_diff) <= np.deg2rad(50.0):
                    alpha_y = 0.35 if obj.yaw_source == "pca_fallback" else 0.65
                    curr_yaw = float(
                        np.arctan2(
                            alpha_y * np.sin(curr_yaw) + (1.0 - alpha_y) * np.sin(tr.last_yaw),
                            alpha_y * np.cos(curr_yaw) + (1.0 - alpha_y) * np.cos(tr.last_yaw),
                        )
                    )
                elif obj.yaw_source == "pca_fallback":
                    curr_yaw = tr.last_yaw
                obj.box_3d[6] = curr_yaw
            tr.last_yaw = curr_yaw
            if obj.cls_type == "Cyclist" or tr.cls_type == "Cyclist":
                tr.cls_type = "Cyclist"
                tr.cls_group = "cyclist"
                obj.cls_type = "Cyclist"
            elif tr.cls_group == "vehicle" and (obj.cls_type == "Van" or tr.cls_type == "Van"):
                tr.cls_type = "Van"
                obj.cls_type = "Van"
            else:
                tr.cls_type = obj.cls_type
            tr.missed_frames = 0
            tr.hits += 1
            obj.track_id = tr.track_id

        # Khởi tạo Track mới cho các đối tượng mới xuất hiện
        for o_idx in sorted(unmatched_obj_indices):
            obj = objects[o_idx]
            tid = self._next_track_id
            self._next_track_id += 1
            obj.track_id = tid
            init_med_xy = (
                np.median(obj.cluster_points_3d[:, :2], axis=0).astype(np.float64)
                if len(obj.cluster_points_3d) > 0
                else obj.box_3d[:2].copy()
            )
            self._active_tracks.append(
                _TrackState3D(
                    track_id=tid,
                    cls_group=self._class_group(obj.cls_type),
                    cls_type=obj.cls_type,
                    last_xy=obj.box_3d[:2].copy(),
                    velocity_xy=np.zeros(2, dtype=np.float64),
                    last_yaw=float(obj.box_3d[6]),
                    missed_frames=0,
                    hits=1,
                    last_box2d=obj.detection_2d.box2d.copy(),
                    last_keypoints_2d=obj.detection_2d.keypoints_2d.copy() if obj.detection_2d.keypoints_2d is not None else None,
                    last_keypoints_3d=obj.keypoints_3d.copy() if obj.keypoints_3d is not None else None,
                    last_med_xy=init_med_xy,
                )
            )

        # Xóa các Track đã biến mất quá `max_track_age` khung hình
        self._active_tracks = [
            tr for tr in self._active_tracks if tr.missed_frames <= self.max_track_age
        ]

    def process_frame(
        self, frame: KITTIFrameData
    ) -> Tuple[List[AutoLabeledObject3D], GroundPlaneResult, List[Detection2D]]:
        """
        Chạy toàn bộ luồng gán nhãn 3D tự động trên 1 khung hình KITTI.
        """
        img_h, img_w = frame.image_bgr.shape[:2]

        # 1. Tách mặt phẳng mặt đất 3D bằng RANSAC
        ground_res = self.ground_remover.process(frame.points_velo)
        non_ground_pts = ground_res.non_ground_points

        # 2. Trích xuất 2D Detections (Boxes + YOLOv8-Seg Masks + YOLOv8-Pose Keypoints)
        # Chạy độc lập 100% (blind) với nhãn Ground Truth label_2
        detections_2d = self.perception_2d.infer_frame(
            frame.image_bgr,
            frame.calib,
            non_ground_pts,
        )

        # 3. Chiếu điểm non-ground lên ảnh 2D và phân cụm Frustum DBSCAN cho từng đối tượng
        pts_2d_ng, _, fov_mask_ng = frame.calib.velo_to_img(
            non_ground_pts, img_shape=(img_h, img_w), min_depth=0.1
        )

        # Tạo mặt nạ tổng hợp của nhóm VRU (Pedestrian / Bicycle / Motorcycle) để loại trừ khi trích xuất
        # frustum của các xe ô tô đỗ phía sau bị người đi bộ/xe đạp che khuất một phần trên ảnh 2D
        vru_union_mask = np.zeros((img_h, img_w), dtype=bool)
        for d in detections_2d:
            if d.cls_type in ("Pedestrian", "Person", "Bicycle", "Motorcycle", "Cyclist") and d.mask is not None:
                vru_union_mask |= d.mask

        candidate_clusters = []
        for det in detections_2d:
            is_vehicle = det.cls_type in ("Car", "Van", "Truck", "Bus")
            eff_mask = (det.mask & (~vru_union_mask)) if (is_vehicle and det.mask is not None) else det.mask

            f_mask = self.clusterer.extract_frustum_mask(
                pts_2d=pts_2d_ng,
                fov_mask=fov_mask_ng,
                box2d=det.box2d,
                seg_mask_2d=eff_mask,
                use_mask=self.use_sam_mask,
            )
            f_pts_3d = non_ground_pts[f_mask]
            f_pts_2d = pts_2d_ng[f_mask]

            c_res = self.clusterer.cluster_and_select_foreground(f_pts_3d, f_pts_2d, det.box2d)
            if len(c_res.cluster_points_3d) < 4 and (
                det.cls_type in ("Bicycle", "Motorcycle") or det.score >= 0.60
            ):
                # Đối tượng ở xa (30-40m) hoặc nan hoa xe đạp mảnh dễ mất điểm khi co mask 2px -> lấy trong box2d
                f_mask_box = self.clusterer.extract_frustum_mask(
                    pts_2d=pts_2d_ng,
                    fov_mask=fov_mask_ng,
                    box2d=det.box2d,
                    seg_mask_2d=None,
                    use_mask=False,
                )
                if is_vehicle:
                    u_i = np.clip(np.round(pts_2d_ng[:, 0]).astype(np.int32), 0, img_w - 1)
                    v_i = np.clip(np.round(pts_2d_ng[:, 1]).astype(np.int32), 0, img_h - 1)
                    f_mask_box = f_mask_box & (~vru_union_mask[v_i, u_i])
                c_res = self.clusterer.cluster_and_select_foreground(
                    non_ground_pts[f_mask_box], pts_2d_ng[f_mask_box], det.box2d
                )
            if len(c_res.cluster_points_3d) < 3:
                continue
            candidate_clusters.append((det, c_res.cluster_points_3d, c_res.cluster_points_2d))

        # 4. Bước liên kết Không gian 3D Người - Xe 2 bánh (3D Spatial-Semantic Coupling)
        #    kết hợp Khóa nhãn liên khung hình từ 3D Multi-Object Tracking (chống rớt nhãn Cyclist/Pedestrian)
        if self.enable_rider_bike_coupling:
            candidate_clusters = self._couple_riders_and_bikes(candidate_clusters)
            candidate_clusters = self._propagate_cyclist_tracks(
                candidate_clusters, non_ground_pts, pts_2d_ng
            )
            if self.enable_anti_flip:
                candidate_clusters = self._propagate_pedestrian_border_tracks(
                    candidate_clusters, non_ground_pts, pts_2d_ng, fov_mask_ng, (img_h, img_w)
                )
        else:
            # Loại bỏ xe đạp/xe máy dựng không người lái trên vỉa hè
            candidate_clusters = [
                item for item in candidate_clusters
                if item[0].cls_type not in ("Bicycle", "Motorcycle")
            ]

        # Loại trừ điểm LiDAR của cụm VRU khỏi cụm điểm của các xe ô tô nằm phía sau bị che khuất
        vru_centers_xy = [
            np.median(pts3d[:, :2], axis=0)
            for d_item, pts3d, _ in candidate_clusters
            if d_item.cls_type in ("Pedestrian", "Person", "Cyclist")
        ]

        # 5. Phân nhánh Đóng hộp 3D (Dual-Branch Box Fitting)
        results: List[AutoLabeledObject3D] = []

        for det, obj_pts_3d, obj_pts_2d in candidate_clusters:
            if det.cls_type in ("Car", "Van", "Truck", "Bus") and vru_centers_xy:
                # Nếu cụm điểm của xe bị dính điểm của người đi bộ/xe đạp đứng chắn phía trước, lọc bỏ điểm VRU
                keep_non_vru = np.ones(len(obj_pts_3d), dtype=bool)
                for vc in vru_centers_xy:
                    keep_non_vru &= np.linalg.norm(obj_pts_3d[:, :2] - vc, axis=1) > 1.15
                if np.sum(keep_non_vru) >= 4:
                    obj_pts_3d = obj_pts_3d[keep_non_vru]
                    obj_pts_2d = obj_pts_2d[keep_non_vru]
                elif any(float(np.linalg.norm(np.median(obj_pts_3d[:, :2], axis=0) - vc)) <= 1.25 for vc in vru_centers_xy):
                    # Cụm điểm hoàn toàn trùng với VRU phía trước -> tái trích xuất cụm phía sau VRU trong frustum
                    f_mask_bg = self.clusterer.extract_frustum_mask(
                        pts_2d=pts_2d_ng, fov_mask=fov_mask_ng, box2d=det.box2d, seg_mask_2d=None, use_mask=False
                    )
                    bg_3d = non_ground_pts[f_mask_bg]
                    bg_2d = pts_2d_ng[f_mask_bg]
                    far_mask = np.ones(len(bg_3d), dtype=bool)
                    for vc in vru_centers_xy:
                        far_mask &= np.linalg.norm(bg_3d[:, :2] - vc, axis=1) > 1.50
                    if np.sum(far_mask) >= 4:
                        c_bg = self.clusterer.cluster_and_select_foreground(bg_3d[far_mask], bg_2d[far_mask], det.box2d)
                        if len(c_bg.cluster_points_3d) >= 4:
                            obj_pts_3d = c_bg.cluster_points_3d
                            obj_pts_2d = c_bg.cluster_points_2d
                        else:
                            continue
                    else:
                        continue

            med_xy = np.median(obj_pts_3d[:, :2], axis=0)
            local_ground_z = ground_res.get_ground_z(float(med_xy[0]), float(med_xy[1]))
            h_obs = float(np.percentile(obj_pts_3d[:, 2], 98) - local_ground_z)
            z_min_rel = float(np.percentile(obj_pts_3d[:, 2], 5) - local_ground_z)
            z_span = float(h_obs - z_min_rel)
            box_h_px = max(1.0, float(det.box2d[3] - det.box2d[1]))
            h_proj = box_h_px * float(med_xy[0]) / max(1.0, float(frame.calib.f_v))

            # Lọc nhiễu nền ở quá xa hoặc độ cao bất thường
            if float(med_xy[0]) > 46.0 or abs(float(med_xy[1])) > 18.0 or h_obs < 0.45 or h_obs > 3.60:
                continue

            if det.cls_type in ("Car", "Van", "Truck", "Bus") or not self.enable_pose_branch:
                if det.cls_type in ("Car", "Van", "Truck", "Bus"):
                    # Loại bỏ mẩu cản xe đã đi khuất >90% khỏi góc mép dưới màn hình (như Car ở frame 000005)
                    if z_span < 0.25 and h_proj < 0.35:
                        continue
                    min_pts_req = 4 if det.score >= 0.65 else 8
                    if len(obj_pts_3d) < min_pts_req:
                        continue
                    if float(med_xy[0]) > 36.0 and det.score < 0.55 and len(obj_pts_3d) < 20:
                        continue
                    # Phân tách Car và Van thuần túy từ chiều cao 3D LiDAR so với mặt đất RANSAC
                    if det.cls_type in ("Car", "Van"):
                        det.cls_type = "Van" if h_obs >= 1.69 else "Car"
                    elif det.cls_type == "Truck" and h_obs < 2.35:
                        det.cls_type = "Van" if h_obs >= 1.69 else "Car"

                # NHÁNH A: Đóng hộp L-Shape / PCA cho Ô tô (hoặc khi tắt nhánh Pose trong Ablation)
                matched_tr_veh = (
                    self._find_matching_track(det.cls_type, med_xy, box2d=det.box2d)
                    if self.enable_anti_flip
                    else None
                )
                vel_vec = (
                    self._estimate_velocity_vec(det.cls_type, med_xy, box2d=det.box2d)
                    if self.enable_anti_flip
                    else None
                )
                ref_yaw = (
                    matched_tr_veh.last_yaw
                    if (matched_tr_veh is not None and matched_tr_veh.hits >= 1)
                    else None
                )
                box_3d = self.l_shape_fitter.fit_3d_box(
                    points_3d=obj_pts_3d,
                    ground_z=local_ground_z,
                    cls_type=det.cls_type,
                    method=self.base_fitting_method,
                    calib=frame.calib if self.enable_pose_branch else None,
                    box2d=det.box2d if self.enable_pose_branch else None,
                    velocity_vec=vel_vec,
                    reference_yaw=ref_yaw,
                )
                if box_3d is None:
                    continue
                reproj_iou = compute_2d_reprojection_iou(box_3d, frame.calib, det.box2d)
                lqs = self.lqs_scorer.evaluate(
                    cls_type=det.cls_type,
                    num_cluster_points=len(obj_pts_3d),
                    valid_keypoints_3d=0,
                    yaw_source=self.base_fitting_method,
                    reproj_iou_2d=reproj_iou,
                )
                results.append(
                    AutoLabeledObject3D(
                        cls_type=det.cls_type,
                        box_3d=box_3d,
                        branch_used="Branch_A_LShape",
                        cluster_points_3d=obj_pts_3d,
                        detection_2d=det,
                        lqs=lqs,
                        keypoints_3d=None,
                        yaw_source=self.base_fitting_method,
                    )
                )
            else:
                if len(obj_pts_3d) < 5:
                    continue
                # Lọc nhiễu VRU ở quá xa ngoài tầm LiDAR (> 37.0m) hoặc hộp 2D quá nhỏ (< 35px theo chuẩn KITTI)
                if float(med_xy[0]) > 37.0 or box_h_px < 35.0:
                    continue
                if float(med_xy[0]) > 32.2 and box_h_px < 37.5:
                    continue
                # Lọc bỏ tranh/ảnh chân dung người in trên biển quảng cáo vỉa hè (ví dụ frame 000013..000017 góc trái):
                # Chiều cao 3D quy đổi từ hộp 2D ở cự ly LiDAR quá thấp (< 1.05m) VÀ độ trải cao cụm điểm 3D mỏng (< 0.75m)
                if h_proj < 1.05 and z_span < 0.75:
                    continue

                # NHÁNH B: Đóng hộp Pose-Guided cho nhóm VRU (Pedestrian, Cyclist)
                matched_tr = (
                    self._find_matching_track(det.cls_type, med_xy, box2d=det.box2d)
                    if self.enable_anti_flip
                    else None
                )
                is_border_truncated = (float(det.box2d[2]) >= img_w - 12.0) or (float(det.box2d[0]) <= 12.0)
                if matched_tr is not None and not is_border_truncated:
                    self._pre_smooth_detection_keypoints_2d(matched_tr, det)
                vel_vec = (
                    self._estimate_velocity_vec(det.cls_type, med_xy, box2d=det.box2d)
                    if self.enable_anti_flip
                    else None
                )
                fit_res: PoseBoxFitResult = self.pose_fitter.fit_3d_box_detailed(
                    points_3d=obj_pts_3d,
                    kpts_2d=None if (is_border_truncated and matched_tr is not None and matched_tr.hits >= 3 and (det.box2d[2] - det.box2d[0]) < 60.0) else det.keypoints_2d,
                    points_2d_proj=obj_pts_2d,
                    ground_z=local_ground_z,
                    obj_type=det.cls_type,
                    velocity_vec=vel_vec,
                    enable_anti_flip=self.enable_anti_flip,
                    enable_ground_snap=self.enable_ground_snap,
                )
                box_3d = fit_res.box_3d.copy()
                if (
                    self.enable_anti_flip
                    and matched_tr is not None
                    and matched_tr.hits >= 2
                    and (fit_res.yaw_source == "pca_fallback" or is_border_truncated)
                ):
                    if fit_res.yaw_source == "pca_fallback" or (det.box2d[2] - det.box2d[0]) < 60.0:
                        box_3d[6] = matched_tr.last_yaw
                    else:
                        box_3d[6] = float(
                            np.arctan2(
                                0.35 * np.sin(box_3d[6]) + 0.65 * np.sin(matched_tr.last_yaw),
                                0.35 * np.cos(box_3d[6]) + 0.65 * np.cos(matched_tr.last_yaw),
                            )
                        )
                reproj_iou = compute_2d_reprojection_iou(box_3d, frame.calib, det.box2d)

                lqs = self.lqs_scorer.evaluate(
                    cls_type=det.cls_type,
                    num_cluster_points=len(obj_pts_3d),
                    valid_keypoints_3d=fit_res.valid_keypoints_count,
                    yaw_source=fit_res.yaw_source,
                    reproj_iou_2d=reproj_iou,
                )
                results.append(
                    AutoLabeledObject3D(
                        cls_type=det.cls_type,
                        box_3d=box_3d,
                        branch_used="Branch_B_PoseGuided",
                        cluster_points_3d=obj_pts_3d,
                        detection_2d=det,
                        lqs=lqs,
                        keypoints_3d=fit_res.keypoints_3d,
                        yaw_source=fit_res.yaw_source,
                        anti_flip_triggered=fit_res.anti_flip_triggered if self.enable_anti_flip else [],
                    )
                )

        results = self._nms_3d_results(results)
        self._assign_3d_tracks(results)
        return results, ground_res, detections_2d

    @staticmethod
    def _nms_3d_results(results: List[AutoLabeledObject3D]) -> List[AutoLabeledObject3D]:
        """
        Khử các hộp 3D trùng lặp trong không gian BEV (ưu tiên điểm chất lượng LQS và số điểm 3D).
        Bảo toàn 2 người đi bộ sóng đôi sát cạnh nhau (~0.55m - 0.78m) khi 2 hộp 2D tách biệt (`iou_2d < 0.20`).
        """
        if len(results) <= 1:
            return results
        order = sorted(
            range(len(results)),
            key=lambda i: (results[i].lqs.lqs_score, len(results[i].cluster_points_3d)),
            reverse=True,
        )
        kept: List[AutoLabeledObject3D] = []
        for idx in order:
            cand = results[idx]
            is_Rigid = cand.cls_type in ("Car", "Van", "Truck", "Bus")
            suppress = False
            for prev in kept:
                prev_rigid = prev.cls_type in ("Car", "Van", "Truck", "Bus")
                if is_Rigid != prev_rigid:
                    continue
                dist_xy = float(np.linalg.norm(cand.box_3d[:2] - prev.box_3d[:2]))
                if is_Rigid:
                    min_dist = 2.10
                else:
                    iou_2d = Perception2DWrapper._box2d_iou(
                        cand.detection_2d.box2d, prev.detection_2d.box2d
                    )
                    # Nếu 2 người có hộp 2D tách rời nhau trên ảnh (đi bộ song song cạnh nhau),
                    # chỉ khử trùng khi tâm 3D chồng lên nhau (< 0.42m)
                    min_dist = 0.80 if iou_2d >= 0.20 else 0.42
                if dist_xy < min_dist:
                    suppress = True
                    break
            if not suppress:
                kept.append(cand)
        return kept

    def _couple_riders_and_bikes(self, candidate_clusters: list) -> list:
        """
        Kiểm tra tất cả các cặp cụm `Person/Pedestrian` và `Bicycle/Motorcycle` rời rạc.
        Nếu thỏa mãn điều kiện hình học 3D hoặc chồng lấp dọc 2D + cận kề 3D BEV,
        hợp nhất thành 1 thực thể `Cyclist`. Các xe đạp không người lái sẽ bị loại bỏ.
        """
        persons = [
            (i, item) for i, item in enumerate(candidate_clusters)
            if item[0].cls_type in ("Person", "Pedestrian")
        ]
        bikes = [
            (i, item) for i, item in enumerate(candidate_clusters)
            if item[0].cls_type in ("Bicycle", "Motorcycle")
        ]
        if not bikes:
            return candidate_clusters

        merged_indices = set()
        output_clusters = []

        for p_idx, (p_det, p_pts_3d, p_pts_2d) in persons:
            p_med_xy = np.median(p_pts_3d[:, :2], axis=0)
            p_cx = 0.5 * float(p_det.box2d[0] + p_det.box2d[2])
            p_w = max(10.0, float(p_det.box2d[2] - p_det.box2d[0]))
            p_h = max(20.0, float(p_det.box2d[3] - p_det.box2d[1]))

            for b_idx, (b_det, b_pts_3d, b_pts_2d) in bikes:
                if b_idx in merged_indices:
                    continue
                b_med_xy = np.median(b_pts_3d[:, :2], axis=0)
                bev_dist = float(np.linalg.norm(p_med_xy - b_med_xy))

                b_cx = 0.5 * float(b_det.box2d[0] + b_det.box2d[2])
                b_w = max(10.0, float(b_det.box2d[2] - b_det.box2d[0]))
                horiz_aligned = abs(p_cx - b_cx) <= 0.65 * max(p_w, b_w)
                bottom_aligned = abs(float(p_det.box2d[3]) - float(b_det.box2d[3])) <= 0.45 * p_h

                is_coupled = self.pose_fitter.check_rider_bike_coupling(p_pts_3d, b_pts_3d) or (
                    horiz_aligned and bottom_aligned and bev_dist <= 1.45
                )
                if is_coupled:
                    merged_indices.add(p_idx)
                    merged_indices.add(b_idx)
                    merged_box2d = np.array([
                        min(p_det.box2d[0], b_det.box2d[0]),
                        min(p_det.box2d[1], b_det.box2d[1]),
                        max(p_det.box2d[2], b_det.box2d[2]),
                        max(p_det.box2d[3], b_det.box2d[3]),
                    ], dtype=np.float64)
                    merged_mask = (
                        (p_det.mask | b_det.mask)
                        if (p_det.mask is not None and b_det.mask is not None)
                        else (p_det.mask if p_det.mask is not None else b_det.mask)
                    )
                    # Chỉ gộp các điểm của xe đạp nằm gần người lái (< 1.25m) để tránh dính nền
                    b_near_mask = np.linalg.norm(b_pts_3d[:, :2] - p_med_xy, axis=1) <= 1.25
                    if np.any(b_near_mask):
                        merged_pts_3d = np.vstack((p_pts_3d, b_pts_3d[b_near_mask]))
                        merged_pts_2d = np.vstack((p_pts_2d, b_pts_2d[b_near_mask]))
                    else:
                        merged_pts_3d = p_pts_3d
                        merged_pts_2d = p_pts_2d

                    merged_det = Detection2D(
                        cls_type="Cyclist",
                        box2d=merged_box2d,
                        score=max(float(p_det.score), float(b_det.score)),
                        mask=merged_mask,
                        keypoints_2d=p_det.keypoints_2d,
                    )
                    output_clusters.append((merged_det, merged_pts_3d, merged_pts_2d))
                    break

        for idx, item in enumerate(candidate_clusters):
            if idx not in merged_indices:
                # Loại bỏ xe đạp/xe máy dựng trên vỉa hè không có người ngồi lái
                if item[0].cls_type in ("Bicycle", "Motorcycle"):
                    continue
                output_clusters.append(item)

        return output_clusters

    def _propagate_cyclist_tracks(
        self,
        candidate_clusters: list,
        non_ground_pts: np.ndarray,
        pts_2d_ng: np.ndarray,
    ) -> list:
        """
        Khôi phục nhãn `Cyclist` liên khung hình nhờ 3D Tracking:
        Khi người đi xe đạp đã được xác nhận là `Cyclist` ở các frame trước nhưng ở frame hiện tại
        mô hình 2D bị sót mask chiếc xe đạp (chỉ phát hiện `Pedestrian`/`Person`), tự động đối chiếu
        vị trí 3D BEV dự đoán của quỹ đạo `Cyclist` để giữ nguyên nhãn `Cyclist` và gom điểm 3D của xe.
        """
        cyclist_tracks = [
            tr for tr in self._active_tracks
            if tr.cls_group == "cyclist" and tr.missed_frames <= 2
        ]
        if not cyclist_tracks:
            return candidate_clusters

        # Đánh dấu các quỹ đạo Cyclist đã có thực thể Cyclist khớp ở frame hiện tại
        used_track_ids = set()
        for det, pts_3d, _ in candidate_clusters:
            if det.cls_type == "Cyclist":
                c_xy = np.median(pts_3d[:, :2], axis=0)
                for tr in cyclist_tracks:
                    pred_xy = tr.last_xy + tr.velocity_xy
                    if float(np.linalg.norm(c_xy - pred_xy)) <= 1.50:
                        used_track_ids.add(tr.track_id)

        avail_tracks = [tr for tr in cyclist_tracks if tr.track_id not in used_track_ids]
        if not avail_tracks:
            return candidate_clusters

        updated_clusters = []
        for det, pts_3d, pts_2d in candidate_clusters:
            if det.cls_type in ("Person", "Pedestrian") and avail_tracks:
                p_xy = np.median(pts_3d[:, :2], axis=0)
                dists = [float(np.linalg.norm(p_xy - (tr.last_xy + tr.velocity_xy))) for tr in avail_tracks]
                best_idx = int(np.argmin(dists))
                if dists[best_idx] <= 1.25:
                    avail_tracks.pop(best_idx)
                    det.cls_type = "Cyclist"
                    # Thu thập bổ sung các điểm LiDAR của khung/bánh xe đạp nằm ngay dưới chân người lái (< 0.90m BEV)
                    near_bike_mask = np.linalg.norm(non_ground_pts[:, :2] - p_xy, axis=1) <= 0.90
                    if np.sum(near_bike_mask) > len(pts_3d):
                        pts_3d = non_ground_pts[near_bike_mask]
                        pts_2d = pts_2d_ng[near_bike_mask]
            updated_clusters.append((det, pts_3d, pts_2d))

        return updated_clusters

    def _propagate_pedestrian_border_tracks(
        self,
        candidate_clusters: list,
        non_ground_pts: np.ndarray,
        pts_2d_ng: np.ndarray,
        fov_mask_ng: np.ndarray,
        img_shape: Tuple[int, int],
    ) -> list:
        """
        Khôi phục cụm điểm và quỹ đạo `Pedestrian` khi đối tượng đi sát mép khung hình Camera
        (bị cắt một phần hình ảnh 2D làm mask 2D bị thu hẹp hoặc bị sót ở frame kế tiếp,
        trong khi đám mây điểm LiDAR 3D vẫn quét đầy đủ 100% cơ thể).
        """
        img_h, img_w = img_shape[:2]
        ped_tracks = [
            tr for tr in self._active_tracks
            if tr.cls_group == "pedestrian" and tr.hits >= 3 and tr.missed_frames <= 1
        ]
        if not ped_tracks:
            return candidate_clusters

        matched_track_ids = set()
        updated_clusters = []

        for det, pts_3d, pts_2d in candidate_clusters:
            if det.cls_type in ("Person", "Pedestrian"):
                p_xy = np.median(pts_3d[:, :2], axis=0)
                for tr in ped_tracks:
                    pred_xy = tr.last_xy + tr.velocity_xy
                    if float(np.linalg.norm(p_xy - pred_xy)) <= 1.25:
                        matched_track_ids.add(tr.track_id)
                        # Nếu người đi bộ ở sát biên ảnh bị co mask làm thiếu điểm, gom đầy đủ cụm điểm 3D quanh vị trí dự đoán
                        if (float(det.box2d[2]) >= img_w - 15.0 or float(det.box2d[0]) <= 15.0) and len(pts_3d) < 80:
                            near_mask = (
                                fov_mask_ng
                                & (non_ground_pts[:, 2] <= 0.45)
                                & (np.linalg.norm(non_ground_pts[:, :2] - pred_xy, axis=1) <= 0.60)
                            )
                            if int(np.sum(near_mask)) > len(pts_3d):
                                pts_3d = non_ground_pts[near_mask]
                                pts_2d = pts_2d_ng[near_mask]
                        break
            updated_clusters.append((det, pts_3d, pts_2d))

        # Với các quỹ đạo Pedestrian đã xác lập đi sát rìa ảnh (bị YOLO bỏ sót ở frame sát mép),
        # kiểm tra trực tiếp đám mây điểm LiDAR tại vị trí dự đoán pred_xy = last_xy + velocity_xy
        for tr in ped_tracks:
            if tr.track_id in matched_track_ids or tr.last_box2d is None:
                continue
            near_border = (float(tr.last_box2d[2]) >= img_w - 95.0) or (float(tr.last_box2d[0]) <= 95.0)
            if not near_border:
                continue
            pred_xy = tr.last_xy + tr.velocity_xy
            near_mask = (
                fov_mask_ng
                & (non_ground_pts[:, 2] <= 0.45)
                & (np.linalg.norm(non_ground_pts[:, :2] - pred_xy, axis=1) <= 0.65)
            )
            if int(np.sum(near_mask)) < 20:
                continue
            c_pts_3d = non_ground_pts[near_mask]
            c_pts_2d = pts_2d_ng[near_mask]
            z_span = float(np.percentile(c_pts_3d[:, 2], 98) - np.percentile(c_pts_3d[:, 2], 2))
            if not (0.75 <= z_span <= 2.15):
                continue

            box2d_proj = np.array([
                float(np.clip(np.min(c_pts_2d[:, 0]) - 4.0, 0.0, img_w - 2.0)),
                float(np.clip(np.min(c_pts_2d[:, 1]) - 4.0, 0.0, img_h - 2.0)),
                float(np.clip(np.max(c_pts_2d[:, 0]) + 4.0, 1.0, img_w - 1.0)),
                float(np.clip(np.max(c_pts_2d[:, 1]) + 4.0, 1.0, img_h - 1.0)),
            ], dtype=np.float64)
            prop_det = Detection2D(
                cls_type="Pedestrian",
                box2d=box2d_proj,
                score=0.75,
                mask=None,
                keypoints_2d=None,
            )
            updated_clusters.append((prop_det, c_pts_3d, c_pts_2d))

        return updated_clusters
