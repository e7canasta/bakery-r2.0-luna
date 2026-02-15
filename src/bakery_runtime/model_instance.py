"""
Bakery Runtime - Model Instance
================================

Opaque, ready-to-use inference wrapper. Satisfies ProcessingBackend protocol.

The "mecánico" (mechanic) — takes model artifacts from the catalog,
compiles them for the target device, and delivers ready-to-use instances.

ModelInstance combines:
- ModelInfo from the catalog (WHAT the model is)
- Runtime config (WHERE to run it — device, confidence)
- An InferenceBackend (HOW to run it — OpenVINO, future ONNX/TRT)
- A Postprocessor strategy (HOW to decode outputs — injected, not dispatched by enum)

Adding a new model architecture = new Postprocessor. ModelInstance never changes.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, Tuple

import numpy as np

from bakery_catalog import ModelRepository
from bakery_catalog.model_info import ModelInfo, ModelType
from bakery_catalog.constants import FormatType
from bakery_runtime.processing.image import preprocess_with_metadata, PreprocessMetadata
from bakery_runtime.processing.postprocessors import (
    Postprocessor,
    SegmentationPostprocessor,
    PosePostprocessor,
    SegmentationDecoded,
    PoseDecoded,
)
from bakery_runtime.core.manifest import ModelManifest


class Device(Enum):
    """Target inference device."""

    GPU = "GPU"
    CPU = "CPU"
    AUTO = "AUTO"


class ModelInstance:
    """
    Opaque model inference instance — the output of the "mecánico".

    Satisfies the ProcessingBackend protocol:
    - infer_tensor(tensor) → Dict
    - postprocess(raw_outputs, metadata) → typed decoded output
    - get_input_shape() → tuple

    Usage:
        # From a ModelInfo (primary factory — selects postprocessor automatically)
        instance = ModelInstance.from_info(info, device=Device.GPU)

        # Full cycle (simplest)
        detections = instance.infer_image(frame)

        # Granular cycle (for shared preprocessing in DualModelInference)
        tensor, metadata = instance.preprocess(frame)
        raw_outputs = instance.infer_tensor(tensor)
        detections = instance.postprocess(raw_outputs, metadata)

        # Custom architecture (inject postprocessor directly)
        instance = ModelInstance(info, engine, RTDETRPostprocessor())
    """

    def __init__(
        self,
        info: ModelInfo,
        engine,  # InferenceBackend — has infer_tensor + get_input_shape
        postprocessor: Postprocessor,
        device: Device = Device.GPU,
        confidence: float = 0.25,
    ):
        self._info = info
        self._engine = engine
        self._postprocessor = postprocessor
        self._device = device
        self._confidence = confidence

    @classmethod
    def from_info(
        cls,
        info: ModelInfo,
        device: Device = Device.GPU,
        confidence: float = 0.25,
    ) -> "ModelInstance":
        """
        Create a ModelInstance from a ModelInfo.

        Selects the engine and postprocessor automatically based on model format
        and type. This is the primary factory — use it unless you need a custom
        postprocessor.
        """
        engine = cls._create_engine(info, device)
        postprocessor = cls._create_postprocessor(info.model_type)
        return cls(
            info=info,
            engine=engine,
            postprocessor=postprocessor,
            device=device,
            confidence=confidence,
        )

    @classmethod
    def from_catalog(
        cls,
        repo: ModelRepository,
        model_name: str,
        resolution: int,
        format: FormatType = "fp16",
        device: Device = Device.GPU,
        confidence: float = 0.25,
    ) -> "ModelInstance":
        """
        One-step factory: fetch from catalog and compile.

        Raises:
            FileNotFoundError: If model not found in catalog.
        """
        info = repo.get(model_name, resolution, format)
        if info is None:
            raise FileNotFoundError(
                f"Model not found in catalog: {model_name} @ {resolution}px ({format})"
            )
        return cls.from_info(info, device=device, confidence=confidence)

    # ── ProcessingBackend protocol methods ────────────────────────────

    def infer_tensor(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Run inference on preprocessed tensor.

        Args:
            tensor: Preprocessed input tensor [1, 3, H, W].

        Returns:
            Dictionary mapping output_name → output_array.
        """
        return self._engine.infer_tensor(tensor)

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: PreprocessMetadata | dict,
    ) -> SegmentationDecoded | PoseDecoded:
        """
        Decode raw model outputs using the injected Postprocessor strategy.

        Delegates entirely to self._postprocessor — no enum dispatch here.
        """
        return self._postprocessor.postprocess(raw_outputs, metadata, self._confidence)

    def get_input_shape(self) -> Tuple[int, int]:
        """Get model input resolution (H, W)."""
        return self._engine.get_input_shape()

    # ── Full Cycle API ────────────────────────────────────────────────

    def infer_image(self, image: np.ndarray) -> SegmentationDecoded | PoseDecoded:
        """
        Full inference cycle: Preprocess → Infer → Postprocess.

        Args:
            image: Input image (BGR, OpenCV format).
        """
        tensor, metadata = self.preprocess(image)
        raw_outputs = self.infer_tensor(tensor)
        return self.postprocess(raw_outputs, metadata)

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, PreprocessMetadata]:
        """
        Preprocess image for inference.

        Returns:
            (tensor [1,3,H,W], PreprocessMetadata with ratio/pad_w/pad_h/orig_w/orig_h/input_shape)
        """
        input_shape = self.get_input_shape()
        tensor, ratio, (pad_w, pad_h) = preprocess_with_metadata(image, input_shape)
        metadata = PreprocessMetadata(
            ratio=ratio,
            pad_w=pad_w,
            pad_h=pad_h,
            orig_h=image.shape[0],
            orig_w=image.shape[1],
            input_shape=input_shape,
        )
        return tensor, metadata

    # ── Deprecated alias ─────────────────────────────────────────────

    def infer(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """Deprecated: use infer_tensor() directly. Will be removed in a future release."""
        import warnings
        warnings.warn(
            "ModelInstance.infer() is deprecated and will be removed. "
            "Use infer_tensor() directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.infer_tensor(tensor)

    # ── Properties ───────────────────────────────────────────────────

    def get_output_shapes(self) -> Dict[str, Tuple]:
        """Get all output shapes."""
        return self._engine.get_output_shapes()

    def get_num_outputs(self) -> int:
        """Get number of model outputs."""
        return self._engine.get_num_outputs()

    @property
    def info(self) -> ModelInfo:
        return self._info

    @property
    def device(self) -> Device:
        return self._device

    @property
    def active_device(self) -> str:
        return self._engine.device

    @property
    def confidence(self) -> float:
        return self._confidence

    @confidence.setter
    def confidence(self, value: float) -> None:
        if not 0 <= value <= 1:
            raise ValueError(f"Confidence must be in [0, 1], got {value}")
        self._confidence = value

    @property
    def resolution(self) -> int:
        return self._info.resolution

    @property
    def model_type(self):
        return self._info.model_type

    def get_summary(self) -> Dict:
        return {
            "model_name": self._info.model_name,
            "model_path": str(self._info.model_path),
            "model_type": self._info.model_type.value,
            "resolution": self._info.resolution,
            "precision": self._info.precision.value,
            "requested_device": self._device.value,
            "active_device": self.active_device,
            "confidence": self._confidence,
            "input_shape": self.get_input_shape(),
            "num_outputs": self.get_num_outputs(),
            "postprocessor": type(self._postprocessor).__name__,
        }

    @property
    def manifest(self) -> ModelManifest:
        """
        Serializable descriptor of this model instance.

        Returns a ModelManifest value object that describes the model's
        configuration and state. Renders nicely in console/notebooks.
        """
        return ModelManifest.from_model_instance(self)

    # ── Private factories ─────────────────────────────────────────────

    @staticmethod
    def _create_engine(info: ModelInfo, device: Device):
        """Select and instantiate the appropriate engine for the model format."""
        if info.is_openvino:
            from bakery_runtime.engines.openvino_engine import OpenVINOEngine
            return OpenVINOEngine(info, device=device.value)
        raise ValueError(
            f"No engine available for model format: {info.model_path.suffix}"
        )

    @staticmethod
    def _create_postprocessor(model_type: ModelType) -> Postprocessor:
        """
        Select postprocessor from ModelType enum.

        This is the only place where model_type drives a branching decision.
        ModelInstance.postprocess() itself never branches.
        """
        if model_type == ModelType.SEGMENTATION:
            return SegmentationPostprocessor()
        elif model_type == ModelType.POSE:
            return PosePostprocessor()
        raise ValueError(
            f"No postprocessor registered for ModelType.{model_type.name}. "
            f"Pass a custom Postprocessor to ModelInstance() directly."
        )
