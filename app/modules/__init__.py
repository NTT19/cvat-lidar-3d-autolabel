"""Modular auto-labeling adapters and capability registry."""

from app.modules.base_adapter import (
    AdapterCapability,
    ModuleAdapter,
    ParameterSpec,
    PreflightReport,
)
from app.modules.registry import CapabilityRegistry

__all__ = [
    "AdapterCapability",
    "CapabilityRegistry",
    "ModuleAdapter",
    "ParameterSpec",
    "PreflightReport",
]
