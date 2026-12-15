"""Shared engine vocabulary: tasks, errors and value status markers."""

from __future__ import annotations

from enum import StrEnum


class Task(StrEnum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    CLUSTERING = "clustering"


class ValueKind(StrEnum):
    """Provenance of a reported number. Every benchmark/metric value carries one."""

    MEASURED = "measured"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"


class EngineError(Exception):
    """Base class for errors the engine reports to users (message is user-facing)."""

    code = "engine_error"


class DatasetError(EngineError):
    code = "dataset_error"


class ConfigError(EngineError):
    code = "invalid_config"


class UnsupportedError(EngineError):
    code = "unsupported"


class UntrustedModelError(EngineError):
    code = "untrusted_model"


class ResourceError(EngineError):
    code = "insufficient_resources"


class Cancelled(EngineError):
    code = "cancelled"
