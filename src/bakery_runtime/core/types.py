"""
Data Transfer Objects for inference results.

These are value objects that cross the runtime → application boundary.
They carry raw model outputs (model-space coordinates) plus the metadata
needed to undo the letterbox transformation.

Naming convention: "Output" not "Result" — the runtime produces outputs,
the application layer converts them to domain entities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from bakery_runtime.processing.image import PreprocessMetadata


@dataclass(frozen=True)
class InferenceMetadata:
    """
    Letterbox geometry — everything needed to undo preprocessing.

    Stored alongside every inference output so the consumer can
    transform model-space coordinates back to the original image space.

    This is the single source of truth for coordinate unscaling.
    """

    ratio: float               # Letterbox scale factor
    pad_w: float               # Horizontal padding (each side)
    pad_h: float               # Vertical padding (each side)
    orig_w: int                # Original image width
    orig_h: int                # Original image height
    input_shape: tuple[int, int]  # Model input (H, W)

    # ── Coordinate transforms ────────────────────────────────────────

    def unscale_boxes(self, boxes: np.ndarray) -> np.ndarray:
        """
        Transform boxes from model-space to original image-space.

        Args:
            boxes: [N, 4] xyxy in model-input space

        Returns:
            [N, 4] xyxy in original image space, clipped to frame boundaries
        """
        out = boxes.copy()
        out[:, [0, 2]] = (out[:, [0, 2]] - self.pad_w) / self.ratio
        out[:, [1, 3]] = (out[:, [1, 3]] - self.pad_h) / self.ratio
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, self.orig_w)
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, self.orig_h)
        return out

    def unscale_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """
        Transform keypoints from model-space to original image-space.

        Args:
            keypoints: [N, K, 3] with (x, y, confidence) per keypoint

        Returns:
            [N, K, 3] in original image space, x/y clipped, confidence unchanged
        """
        out = keypoints.copy()
        out[:, :, 0] = (out[:, :, 0] - self.pad_w) / self.ratio
        out[:, :, 1] = (out[:, :, 1] - self.pad_h) / self.ratio
        out[:, :, 0] = np.clip(out[:, :, 0], 0, self.orig_w)
        out[:, :, 1] = np.clip(out[:, :, 1], 0, self.orig_h)
        return out

    # ── Factory ──────────────────────────────────────────────────────

    @classmethod
    def from_preprocess(cls, meta: "PreprocessMetadata | dict") -> InferenceMetadata:
        """Build from typed or dict preprocess metadata.

        Both PreprocessMetadata and dict support [] access, so a single path
        handles both. PreprocessMetadata.__getitem__ proxies to getattr.
        """
        return cls(
            ratio=meta["ratio"],
            pad_w=meta["pad_w"],
            pad_h=meta["pad_h"],
            orig_w=meta["orig_w"],
            orig_h=meta["orig_h"],
            input_shape=meta["input_shape"],
        )

    @classmethod
    def from_preprocess_dict(cls, meta: dict) -> InferenceMetadata:
        """Backwards-compatible alias for dict preprocess metadata."""
        return cls.from_preprocess(meta)


@dataclass(frozen=True)
class SegmentationOutput:
    """
    Raw output from segmentation model inference.

    Arrays are in model-input space (640×640 with letterbox padding).
    Use InferenceMetadata to transform to original image coordinates.
    """

    frame_id: int
    metadata: InferenceMetadata
    boxes: np.ndarray       # [N, 4] xyxy in model-input space
    scores: np.ndarray      # [N]
    class_ids: np.ndarray   # [N]
    masks: np.ndarray       # [N, H, W] float masks in model-input space

    @property
    def num_detections(self) -> int:
        return len(self.boxes) if self.boxes.size > 0 else 0

    @classmethod
    def empty(cls, frame_id: int, metadata: InferenceMetadata) -> SegmentationOutput:
        return cls(
            frame_id=frame_id,
            metadata=metadata,
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty(0, dtype=np.float32),
            class_ids=np.empty(0, dtype=np.int64),
            masks=np.empty((0, 0, 0), dtype=np.float32),
        )

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other


@dataclass(frozen=True)
class PoseOutput:
    """
    Raw output from pose estimation model inference.

    Arrays are in model-input space (640×640 with letterbox padding).
    """

    frame_id: int
    metadata: InferenceMetadata
    boxes: np.ndarray       # [N, 4] xyxy in model-input space
    scores: np.ndarray      # [N]
    keypoints: np.ndarray   # [N, 17, 3] COCO format (x, y, confidence)

    @property
    def num_detections(self) -> int:
        return len(self.boxes) if self.boxes.size > 0 else 0

    @classmethod
    def empty(cls, frame_id: int, metadata: InferenceMetadata) -> PoseOutput:
        return cls(
            frame_id=frame_id,
            metadata=metadata,
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty(0, dtype=np.float32),
            keypoints=np.empty((0, 17, 3), dtype=np.float32),
        )

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other


@dataclass(frozen=True)
class DualInferenceOutput:
    """
    Combined output from dual-model inference.

    This is the single return type from DualModelInference.process().
    Contains both segmentation and pose outputs for a single frame.
    """

    segmentation: SegmentationOutput
    pose: PoseOutput
    frame_id: int

    def __rich__(self):
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        from rich.console import Group

        # 1. Main Summary (Counts)
        summary_table = Table(box=None, padding=(0, 2), show_header=False)
        summary_table.add_column("Key", style="cyan bold")
        summary_table.add_column("Value", style="yellow")

        seg_count = self.segmentation.num_detections
        pose_count = self.pose.num_detections

        summary_table.add_row("Segmentation", f"{seg_count} detections")
        summary_table.add_row("Pose", f"{pose_count} skeletons")

        # 2. Metadata (Transformation context)
        meta = self.segmentation.metadata
        
        meta_text = Text.assemble(
            ("Input: ", "dim"), (f"{meta.input_shape}", "dim bold"),
            (" | Original: ", "dim"), (f"{meta.orig_w}x{meta.orig_h}", "dim bold"),
            ("\nScaling: ", "dim"), 
            (f"ratio={meta.ratio:.3f}, pad=({meta.pad_w:.1f}, {meta.pad_h:.1f})", "dim italic")
        )

        elements = [summary_table, Text(""), meta_text]

        # 3. Sample Box (Visual verification of coordinate space)
        if seg_count > 0:
            box = self.segmentation.boxes[0]
            sample_text = Text.from_markup(
                f"\n[dim italic]Sample Box (Model Space): "
                f"[{box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}][/dim italic]"
            )
            elements.append(sample_text)

        return Panel(
            Group(*elements),
            title=f"[bold blue]Frame {self.frame_id}[/bold blue]",
            subtitle="[dim]DualInference Output (Model Space)[/dim]",
            border_style="blue",
            expand=False,
        )
