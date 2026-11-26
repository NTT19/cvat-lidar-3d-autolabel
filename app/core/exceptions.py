"""Typed exceptions for Super Ultra Auto Labeling Tool."""

from __future__ import annotations


class AutoLabelError(Exception):
    """Base exception for the auto-labeling platform."""


class ConfigurationError(AutoLabelError):
    """Raised when configuration or user parameters are invalid."""


class CVATConnectionError(AutoLabelError):
    """Raised on CVAT network, auth, or API HTTP errors."""


class CVATCompatibilityError(AutoLabelError):
    """Raised when task structure, labels, or schema are incompatible with CVAT."""


class ModelNotInstalledError(AutoLabelError):
    """Raised when a local model weight is missing on disk (no silent downloads)."""


class InferenceError(AutoLabelError):
    """Raised when a model fails during inference on a frame or batch."""


class ValidationError(AutoLabelError):
    """Raised when generated predictions fail pre-upload CVAT integrity checks."""


class CancelledError(AutoLabelError):
    """Raised when an active download or inference job is stopped by the user."""
