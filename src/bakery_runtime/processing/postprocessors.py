"""
Postprocessor strategy — pluggable postprocessing for model outputs.

Replaces the enum dispatch in ModelInstance.postprocess() with an injected
Strategy. Adding a new model architecture (RT-DETR, YOLOv10, YOLO-World)
means creating a new Postprocessor dataclass — ModelInstance never changes.

All implementations are @dataclass(frozen=True) value objects: no state,
pure (outputs, metadata, confidence) → tuple transformations.

Usage:
    # Injected at ModelInstance construction (via from_info factory)
    instance = ModelInstance(info, engine, SegmentationPostprocessor())

    # Or directly for custom architectures:
    instance = ModelInstance(info, engine, RTDETRPostprocessor())
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Protocol, Tuple, runtime_checkable, TYPE_CHECKING

import numpy as np

from bakery_runtime.processing.results import postprocess_segmentation, postprocess_pose

if TYPE_CHECKING:
    from bakery_runtime.processing.image import PreprocessMetadata


@dataclass(frozen=True)
class SegmentationDecoded:
    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    masks: np.ndarray


@dataclass(frozen=True)
class PoseDecoded:
    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    keypoints: np.ndarray


def _format_output_shapes(raw_outputs: Dict[str, np.ndarray]) -> str:
    parts = []
    for key, value in raw_outputs.items():
        shape = getattr(value, "shape", None)
        parts.append(f"{key}={shape}")
    return ", ".join(parts)


def _get_input_shape(metadata: "PreprocessMetadata | dict") -> Tuple[int, int]:
    """Resolve input_shape from typed or dict metadata.
    Both PreprocessMetadata (via __getitem__) and dict support key-based access.
    """
    return metadata["input_shape"]


def _select_segmentation_outputs(
    raw_outputs: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resolve segmentation tensors robustly from raw outputs.

    Contract expected by postprocess_segmentation:
    - output_boxes: rank-3 tensor, e.g. [1, 116, 2100]
    - output_masks: rank-4 tensor, e.g. [1, 32, 160, 160]
    """
    if len(raw_outputs) < 2:
        raise ValueError(
            "SegmentationPostprocessor expects at least 2 outputs "
            f"(boxes + masks), got {len(raw_outputs)}: {_format_output_shapes(raw_outputs)}"
        )

    # Canonical OpenVINO fallback names.
    if "output0" in raw_outputs and "output1" in raw_outputs:
        out0 = raw_outputs["output0"]
        out1 = raw_outputs["output1"]
        if out0.ndim == 3 and out1.ndim == 4:
            return out0, out1
        if out0.ndim == 4 and out1.ndim == 3:
            return out1, out0

    rank3 = [value for value in raw_outputs.values() if value.ndim == 3]
    rank4 = [value for value in raw_outputs.values() if value.ndim == 4]

    if len(rank3) == 1 and len(rank4) == 1:
        return rank3[0], rank4[0]

    raise ValueError(
        "Could not resolve segmentation outputs unambiguously. "
        "Expected exactly one rank-3 tensor (boxes) and one rank-4 tensor (masks). "
        f"Received: {_format_output_shapes(raw_outputs)}"
    )


def _select_pose_output(raw_outputs: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Resolve pose tensor robustly from raw outputs.

    Contract expected by postprocess_pose:
    - output_data: rank-3 tensor, typically shape containing 56.
    """
    if len(raw_outputs) == 1:
        return next(iter(raw_outputs.values()))

    if "output0" in raw_outputs:
        return raw_outputs["output0"]

    candidates = [
        value for value in raw_outputs.values()
        if value.ndim == 3 and 56 in value.shape
    ]
    if len(candidates) == 1:
        return candidates[0]

    raise ValueError(
        "Could not resolve pose output unambiguously. "
        "Expected a single rank-3 pose tensor. "
        f"Received: {_format_output_shapes(raw_outputs)}"
    )


@runtime_checkable
class Postprocessor(Protocol):
    """
    Strategy for decoding raw model outputs into structured tuples.

    Stateless: no model state, no frame state.
    Pure: (outputs, metadata, confidence) → tuple.

    Any frozen dataclass with this method satisfies the protocol.
    """

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: "PreprocessMetadata | dict",
        confidence: float,
    ) -> "SegmentationDecoded | PoseDecoded":
        """
        Decode raw model outputs.

        Args:
            raw_outputs: Dict from engine.infer_tensor() — keys are output layer names
            metadata: Preprocess metadata (ratio, pad_w, pad_h, orig_w, orig_h, input_shape)
            confidence: Detection confidence threshold

        Returns:
            Typed decoded output:
            - SegmentationDecoded(boxes, scores, class_ids, masks)
            - PoseDecoded(boxes, scores, class_ids, keypoints)
        """
        ...


@dataclass(frozen=True)
class SegmentationPostprocessor:
    """
    YOLOv8/11-seg postprocessor.

    Expects two outputs:
    - output0: [1, 116, 2100]  (4 box + 80 cls + 32 mask coeff)
    - output1: [1, 32, H, W]   (prototype masks)

    Returns: (boxes[N,4], scores[N], class_ids[N], masks[N,H,W])
    """

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: "PreprocessMetadata | dict",
        confidence: float,
    ) -> SegmentationDecoded:
        output_boxes, output_masks = _select_segmentation_outputs(raw_outputs)
        boxes, scores, class_ids, masks = postprocess_segmentation(
            output_boxes,
            output_masks,
            _get_input_shape(metadata),
            conf_threshold=confidence,
        )
        return SegmentationDecoded(
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            masks=masks,
        )


@dataclass(frozen=True)
class PosePostprocessor:
    """
    YOLOv8/11-pose postprocessor.

    Expects one output:
    - output0: [1, 56, 2100]  (4 box + 1 conf + 51 kp = 17×3)

    Returns: (boxes[N,4], scores[N], class_ids[N]=[0]*N, keypoints[N,17,3])
    """

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: "PreprocessMetadata | dict",
        confidence: float,
    ) -> PoseDecoded:
        output_data = _select_pose_output(raw_outputs)
        boxes, scores, class_ids, keypoints = postprocess_pose(
            output_data,
            _get_input_shape(metadata),
            conf_threshold=confidence,
        )
        return PoseDecoded(
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            keypoints=keypoints,
        )
