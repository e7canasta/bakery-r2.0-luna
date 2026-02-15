# bakery-runtime.engines Specification

**Scope**: Adaptadores concretos de ejecución de inferencia para frameworks runtime.
**Owning Package**: bakery-runtime

## 1. Core Abstractions

### Engine contract target

```python
@runtime_checkable
class InferenceBackend(Protocol):
    def infer_tensor(self, tensor: np.ndarray) -> dict[str, np.ndarray]: ...
    def get_input_shape(self) -> tuple[int, int]: ...
```

### OpenVINO adapter

```python
class OpenVINOEngine:
    def __init__(self, model_info: ModelInfo, device: str = "GPU") -> None: ...
    def infer_tensor(self, tensor: np.ndarray) -> dict[str, np.ndarray]: ...
    def infer(self, tensor: np.ndarray) -> dict[str, np.ndarray]: ...  # deprecated alias
    def get_input_shape(self) -> tuple[int, int]: ...
    def get_output_shapes(self) -> dict[str, tuple]: ...
    def get_num_outputs(self) -> int: ...

    @property
    def device(self) -> str: ...
    @property
    def model_info(self) -> ModelInfo: ...
```

## 2. API / Usage Contract

`engines` es un subpaquete de infraestructura. El contrato externo recomendado es vía `ModelInstance.from_info(...)`.

Uso explícito (solo integración/depuración):

```python
engine = OpenVINOEngine(model_info, device="GPU")
raw_outputs = engine.infer_tensor(input_tensor)
h, w = engine.get_input_shape()
```

## 3. Variants / Strategies

- Current concrete implementation: `OpenVINOEngine`.
- Device fallback strategy:
  - Requested `GPU` and available -> try GPU compile
  - on failure or unavailable -> compile on `CPU`
- Output naming strategy:
  - prefer backend output name (`get_any_name()`)
  - fallback to deterministic `output{idx}`.

## 4. Failure Contract

- `FileNotFoundError`: model artifact path does not exist.
- `RuntimeError`: compilation cannot complete on available devices.

## 5. Test Scenarios

Scenario: Engine compiles with fallback
Given a valid OpenVINO model and `device="GPU"`
When GPU is unavailable or compilation fails
Then engine compiles on CPU and reports `device == "CPU"`

Scenario: Engine returns named outputs
Given compiled model outputs
When `infer_tensor()` is called
Then result is `dict[str, np.ndarray]` with stable fallback names when needed

Scenario: Engine exposes input shape
Given a compiled model
When `get_input_shape()` is called
Then `(H, W)` matches model input tensor metadata
