# bakery-runtime.core Specification

**Scope**: Orquestación de inferencia multi-etapa (actualmente dual) y DTOs de salida.
**Owning Package**: bakery-runtime

## 1. Core Abstractions

### Protocol contracts

```python
@runtime_checkable
class InferenceBackend(Protocol):
    def infer_tensor(self, tensor: np.ndarray) -> dict[str, np.ndarray]: ...
    def get_input_shape(self) -> tuple[int, int]: ...

@runtime_checkable
class ProcessingBackend(Protocol):
    def infer_tensor(self, tensor: np.ndarray) -> dict[str, np.ndarray]: ...
    def postprocess(
        self,
        raw_outputs: dict[str, np.ndarray],
        metadata: PreprocessMetadata | dict,
    ) -> SegmentationDecoded | PoseDecoded: ...
    def get_input_shape(self) -> tuple[int, int]: ...

@runtime_checkable
class SchedulePolicy(Protocol):
    def should_run(self, frame_id: int) -> bool: ...
```

### Scheduling and orchestration

```python
@dataclass(frozen=True)
class FixedInterval:
    interval: int = 5
    def should_run(self, frame_id: int) -> bool: ...

@dataclass(frozen=True)
class AlwaysRun:
    def should_run(self, frame_id: int) -> bool: ...

class ScheduledModel:
    def __init__(self, instance: ProcessingBackend, schedule: SchedulePolicy) -> None: ...
    def infer(self, tensor, metadata, frame_id: int) -> ScheduledInferResult: ...
    def reset(self) -> None: ...

class DualModelInference:
    @classmethod
    def from_instances(... ) -> DualModelInference: ...
    def process(self, image: np.ndarray, frame_id: int) -> DualInferenceOutput: ...
    def reset(self) -> None: ...
    def reset_metrics(self) -> None: ...

    @property
    def seg_runs(self) -> int: ...
    @property
    def pose_runs(self) -> int: ...
    @property
    def total_frames(self) -> int: ...
```

### Stage foundation (N-model migration)

```python
@runtime_checkable
class StageDecoded(Protocol): ...

@dataclass(frozen=True)
class ScheduledStage:
    name: str
    role: Literal["segmentation", "pose", "generic"]
    model: ScheduledModel
    def infer(self, tensor: Any, metadata: Any, frame_id: int) -> ScheduledInferResult: ...
```

### Internal N-stage orchestrator (experimental, non-exported)

```python
@dataclass(frozen=True)
class StageExecutionResult:
    stage_name: str
    output: object
    source_frame_id: int
    did_run: bool
    metadata: InferenceMetadata

@dataclass(frozen=True)
class NInferenceOutput:
    frame_id: int
    by_stage: dict[str, StageExecutionResult]

class NModelInference:
    def __init__(
        self,
        stages: Sequence[ScheduledStage],
        filter_policy: FilterPolicy | None = None,
    ) -> None: ...
    def process(self, image: np.ndarray, frame_id: int) -> NInferenceOutput: ...
    def reset(self) -> None: ...
    def reset_metrics(self) -> None: ...

    @property
    def stage_runs(self) -> dict[str, int]: ...
    @property
    def total_frames(self) -> int: ...
```

## 2. API / Usage Contract

```python
from bakery_runtime.core import DualModelInference

runtime = DualModelInference.from_instances(seg_instance, pose_instance, seg_interval=5, pose_interval=1)
out = runtime.process(frame, frame_id=10)

assert out.frame_id == 10
assert out.segmentation.frame_id <= 10  # puede ser cacheado
assert out.pose.frame_id <= 10
```

## 3. Coordinate Space Contract

- `DualModelInference.process(...)`
  - Input space: full-frame image
  - Output space: model-input space arrays in DTOs
- `InferenceMetadata.unscale_*`
  - Input space: model-input
  - Output space: original/full-frame

`core` no hace mapeo crop/full-frame de dominio (`bakery-luna` lo hace en su anti-corruption layer).

## 4. Variants / Strategies

- Scheduling policies are pluggable via `SchedulePolicy` protocol.
- Decoded outputs are typed (`SegmentationDecoded` / `PoseDecoded`) in orchestrator paths.
- Stage role is constrained today (`segmentation`, `pose`, `generic`) and can expand in N-model evolution.
- `NModelInference` is internal; `DualModelInference` remains the stable public orchestrator.
- `DualModelInference` delegates internally to `NModelInference`; this is transparent to callers.

## 5. Test Scenarios

Scenario: FixedInterval validates input
Given `FixedInterval(interval=0)`
When constructed
Then it raises `ValueError`

Scenario: ScheduledModel returns cached output
Given a model with `FixedInterval(5)`
When infer is called for frame 0 and frame 1
Then frame 1 returns cached decoded output with source frame 0

Scenario: DualModelInference accepts typed decoded objects
Given backends returning `SegmentationDecoded` and `PoseDecoded`
When `process()` runs
Then DTOs are built without tuple-index unpacking

Scenario: NModelInference tracks per-stage runs
Given stages with different `FixedInterval` schedules
When `process()` runs across multiple frames
Then `stage_runs` increments only when each stage reports `did_run=True`
