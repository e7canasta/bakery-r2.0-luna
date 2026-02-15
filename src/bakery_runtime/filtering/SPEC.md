# bakery-runtime.filtering Specification

**Scope**: Filtrado composable post-inference para detecciones y keypoints.
**Owning Package**: bakery-runtime

## 1. Core Abstractions

### `FilterPolicy` (value object)

```python
@dataclass(frozen=True)
class FilterPolicy:
    global_confidence: float = 0.25
    seg_confidence: float | None = None
    pose_confidence: float | None = None
    classes: tuple[int, ...] | None = None
    per_class_confidence: dict[int, float] | None = None

    keypoint_confidence: float | None = None
    per_keypoint_confidence: dict[int, float] | None = None
    keypoint_min_visible: int | None = None

    def resolve_seg_confidence(self) -> float: ...
    def resolve_pose_confidence(self) -> float: ...
    def resolve_class_confidence(self, class_id: int) -> float: ...
    def resolve_keypoint_confidence(self, kp_id: int) -> float: ...

    @classmethod
    def from_cli(...) -> FilterPolicy: ...
```

### Stateless filters

```python
def filter_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    masks: np.ndarray,
    policy: FilterPolicy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...

def filter_pose_detections(
    keypoints: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    policy: FilterPolicy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

def filter_keypoints(
    keypoints: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    policy: FilterPolicy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
```

### Keypoint constants

```python
COCO_KEYPOINTS: dict[str, int]
COCO_KEYPOINT_NAMES: dict[int, str]
NUM_COCO_KEYPOINTS = 17

def resolve_keypoint_id(name_or_id: str | int) -> int: ...
```

## 2. API / Usage Contract

```python
from bakery_runtime import FilterPolicy
from bakery_runtime.filtering import filter_detections, filter_pose_detections, filter_keypoints

policy = FilterPolicy(
    global_confidence=0.25,
    classes=(0, 2),
    per_class_confidence={0: 0.6, 2: 0.3},
    pose_confidence=0.2,
    keypoint_min_visible=5,
)

boxes, scores, class_ids, masks = filter_detections(boxes, scores, class_ids, masks, policy)
keypoints, boxes, scores = filter_pose_detections(keypoints, boxes, scores, policy)
keypoints, boxes, scores = filter_keypoints(keypoints, boxes, scores, policy)
```

Pipeline contract in runtime:
- `DualModelInference.process()` applies filtering post-NMS and pre-DTO/domain conversion.
- Pose branch order:
  1. `filter_pose_detections` (detection score threshold)
  2. `filter_keypoints` if keypoint rules are active.

## 3. Coordinate Space Contract

Filtering does not change coordinate space; it only removes/zeros elements.

- `filter_detections`: model-input -> model-input
- `filter_pose_detections`: model-input -> model-input
- `filter_keypoints`: model-input -> model-input

Coordinates remain in model-input space until caller unscales with `InferenceMetadata`.

## 4. Variants / Strategies

Confidence cascade rules (most specific wins):

- Detections:
  - `per_class_confidence[class_id]`
  - `seg_confidence` / `pose_confidence`
  - `global_confidence`
- Keypoints:
  - `per_keypoint_confidence[kp_id]`
  - `keypoint_confidence`
  - `global_confidence`

CLI strategy for per-item thresholds uses paired lists (`from_cli`) with strict length validation.

## 5. Test Scenarios

Scenario: Class whitelist removes non-allowed detections
Given policy `classes=(0,)`
When `filter_detections` is applied
Then only class 0 detections remain

Scenario: Per-class threshold overrides global threshold
Given global 0.25 and class 0 threshold 0.60
When `filter_detections` runs
Then class 0 detections below 0.60 are removed

Scenario: Pose confidence filter runs before keypoint filtering
Given `pose_confidence=0.2`
When `DualModelInference` processes pose output
Then detections below 0.2 are dropped before keypoint-level rules

Scenario: Keypoint visibility rule drops weak skeletons
Given `keypoint_min_visible=5`
When `filter_keypoints` runs
Then skeletons with < 5 visible keypoints are removed

Scenario: Keypoint names resolve for CLI ergonomics
Given `"left_wrist"`
When `resolve_keypoint_id` is called
Then it returns index 9
