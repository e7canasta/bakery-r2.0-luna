# bakery-runtime.processing Specification

**Scope**: Preprocessing, metadata tipada, cache por stream/frame y decode post-inference.
**Owning Package**: bakery-runtime

## 1. Core Abstractions

### Preprocessing

```python
def letterbox(
    img: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]: ...

def preprocess_with_metadata(
    img: np.ndarray,
    input_shape: tuple[int, int],
) -> tuple[np.ndarray, float, tuple[float, float]]: ...

@dataclass(frozen=True)
class PreprocessMetadata:
    ratio: float
    pad_w: float
    pad_h: float
    orig_h: int
    orig_w: int
    input_shape: tuple[int, int]

@dataclass(frozen=True)
class PreprocessResult:
    tensor: np.ndarray
    metadata: PreprocessMetadata
    shape: tuple[int, int]
```

### Cache

```python
class PreprocessCache:
    def get_or_compute(
        self,
        frame: np.ndarray,
        frame_id: int,
        seg_shape: tuple[int, int],
        pose_shape: tuple[int, int],
        stream_id: Hashable = 0,
    ) -> tuple[PreprocessResult, PreprocessResult]: ...

    def get_or_compute_single(
        self,
        frame: np.ndarray,
        frame_id: int,
        shape: tuple[int, int],
        stream_id: Hashable = 0,
    ) -> PreprocessResult: ...

    def invalidate(self, stream_id: Hashable | None = None) -> None: ...
```

### Postprocessing strategy

```python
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

@runtime_checkable
class Postprocessor(Protocol):
    def postprocess(
        self,
        raw_outputs: dict[str, np.ndarray],
        metadata: PreprocessMetadata | dict,
        confidence: float,
    ) -> SegmentationDecoded | PoseDecoded: ...
```

## 2. API / Usage Contract

```python
from bakery_runtime.processing import PreprocessCache

cache = PreprocessCache()
seg_pp, pose_pp = cache.get_or_compute(
    frame=frame,
    frame_id=7,
    seg_shape=(640, 640),
    pose_shape=(640, 640),
    stream_id="cam-1",
)

# Shapes iguales: mismo objeto y mismo tensor
assert seg_pp is pose_pp

# Single-shape variant (e.g. NModelInference, stages grouped by shape)
pp = cache.get_or_compute_single(frame=frame, frame_id=7, shape=(640, 640))
```

```python
from bakery_runtime.processing.postprocessors import SegmentationPostprocessor

decoded = SegmentationPostprocessor().postprocess(raw_outputs, seg_pp.metadata, confidence=0.3)
```

## 3. Coordinate Space Contract

- `letterbox` / `preprocess_with_metadata`
  - Input space: full-frame
  - Output space: model-input image/tensor
- `PreprocessMetadata`
  - Captura transformación full-frame -> model-input (`ratio`, `pad_w`, `pad_h`)
- Postprocessors (`SegmentationPostprocessor`, `PosePostprocessor`)
  - Input space: raw model tensors
  - Output space: model-input coordinate arrays

`processing` no transforma directamente a crop/full-frame final; eso lo hace `InferenceMetadata` en `core.types`.

## 4. Variants / Strategies

- Postprocessor strategy per model family:
  - `SegmentationPostprocessor` (YOLO seg)
  - `PosePostprocessor` (YOLO pose)
- Output binding hardening:
  - Resolve by canonical names (`output0`, `output1`) + validated rank fallback.
- Cache strategy:
  - Single-stream by default (`stream_id=0`)
  - Multi-stream isolation with explicit `stream_id`.
  - `get_or_compute_single`: convenience for single-shape callers (e.g. stage-per-shape iteration in `NModelInference`).

## 5. Test Scenarios

Scenario: Shared preprocessing when shapes match
Given same `seg_shape` and `pose_shape`
When `PreprocessCache.get_or_compute()` runs
Then seg and pose receive the same `PreprocessResult` reference

Scenario: Stream isolation in preprocessing cache
Given same `frame_id` but different `stream_id`
When cache computes results
Then each stream keeps independent entries

Scenario: Segmentation output binding is robust to output order
Given `raw_outputs` with permuted key order
When `SegmentationPostprocessor.postprocess()` runs
Then it still resolves one rank-3 boxes tensor and one rank-4 masks tensor

Scenario: Pose output binding fails explicitly on ambiguity
Given multiple rank-3 pose candidates
When `PosePostprocessor.postprocess()` runs
Then it raises `ValueError` with contract details

Scenario: Single-shape preprocessing via get_or_compute_single
Given a single model input shape
When `PreprocessCache.get_or_compute_single()` is called
Then it returns one PreprocessResult with the same caching semantics as get_or_compute
