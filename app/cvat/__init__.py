"""CVAT REST API client, task inspector, media downloader, and non-destructive merger."""

from app.cvat.client import CVATClient
from app.cvat.media_downloader import FrameDownloadResult, MediaDownloader
from app.cvat.merger import AnnotationMerger, compute_iou
from app.cvat.task_service import (
    CVATAttributeSpec,
    CVATLabelInfo,
    CVATSublabelInfo,
    TaskMetadata,
    TaskService,
)

__all__ = [
    "AnnotationMerger",
    "CVATAttributeSpec",
    "CVATClient",
    "CVATLabelInfo",
    "CVATSublabelInfo",
    "FrameDownloadResult",
    "MediaDownloader",
    "TaskMetadata",
    "TaskService",
    "compute_iou",
]
