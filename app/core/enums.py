"""Enumerations for data types, annotation methods, backends, and upload behavior."""

from __future__ import annotations

from enum import Enum


class DataType(str, Enum):
    """Supported CVAT task data types detected from Task/DataMeta."""

    IMAGE_2D = "2d_image"
    VIDEO_2D = "2d_video"
    POINTCLOUD_3D = "3d_pointcloud"


class SceneDomain(str, Enum):
    """Top-level vehicle perception domain."""

    IN_CABIN = "in_cabin"
    EXTERIOR = "exterior"


class SceneBranch(str, Enum):
    """Sub-branch under each perception domain."""

    DMS = "dms"
    OMS = "oms"
    EXTERIOR_2D = "exterior_2d"
    EXTERIOR_3D = "exterior_3d"


class AnnotationMethod(str, Enum):
    """Supported auto-labeling annotation methods."""

    OBJECT_DETECTION_2D = "object_detection_2d"
    INSTANCE_SEGMENTATION_2D = "instance_segmentation_2d"
    SEMANTIC_SEGMENTATION_2D = "semantic_segmentation_2d"
    KEYPOINT_POSE_2D = "keypoint_pose_2d"
    OBJECT_TRACKING_2D = "object_tracking_2d"
    ROAD_SCENE_2D = "road_scene_2d"
    DETECTION_3D = "detection_3d"
    SEGMENTATION_3D = "segmentation_3d"


class BackendType(str, Enum):
    """Inference backend category (Local Models only)."""

    LOCAL = "local"


class ShapeType(str, Enum):
    """CVAT-compatible annotation shape types."""

    RECTANGLE = "rectangle"
    POLYGON = "polygon"
    POLYLINE = "polyline"
    POINTS = "points"
    MASK = "mask"
    SKELETON = "skeleton"
    CUBOID = "cuboid"


class MergeMode(str, Enum):
    """Non-destructive CVAT annotation upload strategies."""

    SAFE_APPEND = "safe_append"
    SKIP_ANNOTATED_FRAMES = "skip_annotated_frames"
    REPLACE_AUTO_ONLY = "replace_auto_only"


class JobState(str, Enum):
    """Lifecycle states for background auto-labeling runs."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    UPLOADED = "uploaded"
    ROLLED_BACK = "rolled_back"
