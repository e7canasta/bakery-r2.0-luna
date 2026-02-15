"""
NModelInference - internal stage-oriented orchestrator.

Experimental internal building block for orchestrating N scheduled stages while
preserving the stable DualModelInference public API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, TYPE_CHECKING

import numpy as np

from bakery_runtime.core.stages import ScheduledStage
from bakery_runtime.core.types import InferenceMetadata
from bakery_runtime.processing.image import PreprocessCache, PreprocessResult
from bakery_runtime.processing.postprocessors import SegmentationDecoded, PoseDecoded
from bakery_runtime.filtering import (
    filter_detections,
    filter_pose_detections,
    filter_keypoints,
)

if TYPE_CHECKING:
    from bakery_runtime.filtering.policy import FilterPolicy


@dataclass(frozen=True)
class StageExecutionResult:
    """Execution envelope for a single stage in one processed frame."""

    stage_name: str
    output: object
    source_frame_id: int
    did_run: bool
    metadata: InferenceMetadata


@dataclass(frozen=True)
class NInferenceOutput:
    """Aggregated output for one frame across all configured stages."""

    frame_id: int
    by_stage: Dict[str, StageExecutionResult]


class NModelInference:
    """
    Internal N-stage inference orchestrator.

    Responsibilities:
    - Shared preprocessing reuse by input-shape groups
    - Stage scheduling/caching via ScheduledModel proxy
    - Optional post-NMS filtering for known stage roles
    - Per-stage run metrics based on ScheduledInferResult.did_run
    """

    __slots__ = (
        "_stages",
        "_filter_policy",
        "_preprocess_cache",
        "_stage_runs",
        "_total_frames",
    )

    def __init__(
        self,
        stages: Sequence[ScheduledStage],
        filter_policy: FilterPolicy | None = None,
    ) -> None:
        if len(stages) == 0:
            raise ValueError("NModelInference requires at least one stage")

        names = [stage.name for stage in stages]
        if len(set(names)) != len(names):
            raise ValueError("Stage names must be unique")

        self._stages = tuple(stages)
        self._filter_policy = filter_policy
        self._preprocess_cache = PreprocessCache()
        self._stage_runs = {stage.name: 0 for stage in self._stages}
        self._total_frames = 0

    def process(self, image: np.ndarray, frame_id: int) -> NInferenceOutput:
        """
        Process one frame through all stages.

        Returns stage outputs in model-input space. Coordinate unscale remains
        the caller's responsibility via InferenceMetadata.
        """
        self._total_frames += 1

        by_shape = self._compute_preprocess_by_shape(image, frame_id)
        by_stage: Dict[str, StageExecutionResult] = {}

        for stage in self._stages:
            shape = stage.model.get_input_shape()
            prep = by_shape[shape]
            infer = stage.infer(prep.tensor, prep.metadata, frame_id)
            if infer.did_run:
                self._stage_runs[stage.name] += 1

            output = self._apply_stage_filter(stage.role, infer.output)
            by_stage[stage.name] = StageExecutionResult(
                stage_name=stage.name,
                output=output,
                source_frame_id=infer.source_frame_id,
                did_run=infer.did_run,
                metadata=InferenceMetadata.from_preprocess(prep.metadata),
            )

        return NInferenceOutput(frame_id=frame_id, by_stage=by_stage)

    def _compute_preprocess_by_shape(
        self,
        image: np.ndarray,
        frame_id: int,
    ) -> Dict[tuple[int, int], PreprocessResult]:
        """
        Compute/reuse one PreprocessResult per unique input shape across all stages.

        Stages sharing the same input shape receive the same PreprocessResult object
        (zero extra allocation, same tensor reference).
        """
        by_shape: Dict[tuple[int, int], PreprocessResult] = {}
        for stage in self._stages:
            shape = stage.model.get_input_shape()
            if shape in by_shape:
                continue
            by_shape[shape] = self._preprocess_cache.get_or_compute_single(
                image, frame_id, shape, stream_id=("nmodel", shape)
            )
        return by_shape

    def _apply_stage_filter(self, role: str, output: object) -> object:
        if self._filter_policy is None:
            return output

        if role == "segmentation":
            if not isinstance(output, SegmentationDecoded):
                raise TypeError("Segmentation stage must return SegmentationDecoded")
            boxes, scores, class_ids, masks = filter_detections(
                output.boxes,
                output.scores,
                output.class_ids,
                output.masks,
                self._filter_policy,
            )
            return SegmentationDecoded(
                boxes=boxes,
                scores=scores,
                class_ids=class_ids,
                masks=masks,
            )

        if role == "pose":
            if not isinstance(output, PoseDecoded):
                raise TypeError("Pose stage must return PoseDecoded")
            keypoints, boxes, scores = filter_pose_detections(
                output.keypoints,
                output.boxes,
                output.scores,
                self._filter_policy,
            )
            if len(keypoints) > 0 and self._filter_policy.has_keypoint_filter:
                keypoints, boxes, scores = filter_keypoints(
                    keypoints,
                    boxes,
                    scores,
                    self._filter_policy,
                )
            return PoseDecoded(
                boxes=boxes,
                scores=scores,
                class_ids=np.zeros(len(boxes), dtype=np.int64),
                keypoints=keypoints,
            )

        return output

    def reset(self) -> None:
        for stage in self._stages:
            stage.model.reset()
        self._preprocess_cache.invalidate()

    @property
    def stage_runs(self) -> Dict[str, int]:
        return dict(self._stage_runs)

    @property
    def total_frames(self) -> int:
        return self._total_frames

    def reset_metrics(self) -> None:
        self._stage_runs = {stage.name: 0 for stage in self._stages}
        self._total_frames = 0

    @property
    def stages(self) -> Sequence[ScheduledStage]:
        """Return the sequence of configured stages."""
        return self._stages
