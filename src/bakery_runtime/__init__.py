"""
Bakery Runtime - Model Inference Abstraction Layer.
====================================================

The "mecánico" (mechanic) — takes model artifacts from the catalog,
compiles them for the target device, and delivers ready-to-use instances.

Usage:
    from bakery_runtime import ModelInstance, Device
    from bakery_runtime import DualModelInference
    from bakery_runtime.filtering import FilterPolicy

    # Single model
    instance = ModelInstance.from_info(model_info, device=Device.GPU)
    outputs = instance.infer(tensor)

    # Dual-model orchestration
    inference = DualModelInference.from_instances(seg_instance, pose_instance)
    output = inference.process(image, frame_id=0)
"""

from bakery_runtime.model_instance import ModelInstance, Device
from bakery_runtime.benchmark import BenchmarkRunner, BenchmarkResult, CPUMonitor
from bakery_runtime.filtering import FilterPolicy
from bakery_runtime.core import (
    DualModelInference,
    ScheduledModel,
    ScheduledInferResult,
    SegmentationOutput,
    PoseOutput,
    DualInferenceOutput,
    InferenceMetadata,
    FixedInterval,
    AlwaysRun,
    InferenceBackend,
    ProcessingBackend,
    PipelineManifest,
    ModelManifest,
    # ScheduledStage and StageDecoded are intentionally NOT exported here.
    # They are internal foundations for NModelInference (see NMODEL-DESIGN.md).
    # Import directly from bakery_runtime.core.stages when needed.
)
from bakery_runtime.processing.image import PreprocessResult, PreprocessMetadata
from bakery_runtime.processing.postprocessors import (
    Postprocessor,
    SegmentationPostprocessor,
    PosePostprocessor,
    SegmentationDecoded,
    PoseDecoded,
)

__all__ = [
    "ModelInstance",
    "Device",
    "FilterPolicy",
    "BenchmarkRunner",
    "BenchmarkResult",
    "CPUMonitor",
    # Core orchestration
    "DualModelInference",
    "ScheduledModel",
    "ScheduledInferResult",
    "SegmentationOutput",
    "PoseOutput",
    "DualInferenceOutput",
    "InferenceMetadata",
    "FixedInterval",
    "AlwaysRun",
    # Protocols
    "InferenceBackend",
    "ProcessingBackend",
    # Manifest (pipeline introspection)
    "PipelineManifest",
    # Preprocessing
    "PreprocessResult",
    "PreprocessMetadata",
    # Postprocessors
    "Postprocessor",
    "SegmentationPostprocessor",
    "PosePostprocessor",
    "SegmentationDecoded",
    "PoseDecoded",
    # NOTE: ScheduledStage and StageDecoded are NOT in __all__.
    # They live in bakery_runtime.core.stages and are internal until
    # NModelInference is ready. See ADR-006.
]
