"""
Base contracts for stage-oriented orchestration.

These contracts are a compatibility-safe foundation for a future
NModelInference orchestrator. DualModelInference remains the active runtime path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from bakery_runtime.core.scheduled_model import ScheduledModel, ScheduledInferResult


@runtime_checkable
class StageDecoded(Protocol):
    """Marker protocol for decoded stage outputs."""


@dataclass(frozen=True)
class ScheduledStage:
    """
    Named orchestration stage bound to one ScheduledModel.

    `role` is intentionally constrained to known stage categories for now.
    Future NModelInference can expand this contract without changing callers.
    """

    name: str
    role: Literal["segmentation", "pose", "generic"]
    model: ScheduledModel

    def infer(self, tensor: Any, metadata: Any, frame_id: int) -> ScheduledInferResult:
        return self.model.infer(tensor, metadata, frame_id)
