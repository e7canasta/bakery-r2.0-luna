"""
Pipeline Manifest — Serializable orchestration topology.

Follows the Manifest/Descriptor pattern used by workflow engines:
- Airflow: DAG serialization → dag.serialize()
- Temporal: WorkflowDefinition → JSON-serializable workflow spec
- Kubernetes: Resource Spec → YAML/JSON manifest
- Prefect: Flow serialization → flow.serialize()
- n8n: Workflow Definition → exportable JSON

The orchestrator describes *what it is*. Rendering (Rich, logging, YAML export)
is the consumer's responsibility — not the pipeline's.

A PipelineManifest is:
- Immutable (frozen dataclass)
- Serializable (to_dict → JSON/YAML-ready)
- Introspectable (typed fields with meaningful structure)
- The foundation for future declarative pipeline definitions

Usage:
    manifest = runtime.manifest
    print(manifest.to_dict())        # JSON/YAML export
    console.print(manifest)          # Rich rendering (via __rich__)
    save_yaml(manifest.to_dict())    # Persist pipeline definition
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class ScheduleDescriptor:
    """
    Describes a scheduling policy without binding to its implementation.

    This is the manifest representation of a SchedulePolicy.
    The live policy object stays in the orchestrator — the manifest carries
    only the declarative description.
    """

    policy_type: str          # e.g. "FixedInterval", "AlwaysRun"
    params: Dict[str, Any]    # e.g. {"interval": 5}

    @classmethod
    def from_policy(cls, policy: object) -> ScheduleDescriptor:
        """Extract descriptor from a live SchedulePolicy instance."""
        policy_type = type(policy).__name__

        # Extract known params by convention
        params: Dict[str, Any] = {}
        if hasattr(policy, "interval"):
            params["interval"] = policy.interval

        return cls(policy_type=policy_type, params=params)

    def to_dict(self) -> Dict[str, Any]:
        return {"policy_type": self.policy_type, **self.params}

    @property
    def human_label(self) -> str:
        """Human-readable schedule description."""
        if self.policy_type == "FixedInterval":
            interval = self.params.get("interval", "?")
            if interval == 1:
                return "Every frame"
            return f"Every {interval} frames"
        if self.policy_type == "AlwaysRun":
            return "Every frame"
        return self.policy_type


@dataclass(frozen=True)
class StageDescriptor:
    """
    Describes one inference stage in the pipeline topology.

    This is the manifest representation of a ScheduledStage + its underlying model.
    Contains everything needed to understand, serialize, or recreate the stage.
    """

    name: str                    # Stage identifier (e.g. "seg", "pose")
    role: str                    # Semantic role (e.g. "segmentation", "pose")
    schedule: ScheduleDescriptor # How often this stage runs
    model: ModelManifest         # What model backs this stage


@dataclass(frozen=True)
class ModelManifest:
    """
    Serializable descriptor of a model instance.

    Describes the model's static configuration and runtime state (device, precision).
    Can be rendered to console (Rich) or serialized to JSON/YAML.
    """

    model_name: str              # e.g. "yolo11n-seg"
    model_type: str              # e.g. "segmentation", "pose"
    resolution: int              # e.g. 320
    precision: str               # e.g. "fp16"
    device: str                  # e.g. "GPU", "CPU"
    confidence: float            # e.g. 0.25
    input_shape: tuple           # e.g. (320, 320)
    num_outputs: int             # e.g. 2
    postprocessor: str           # e.g. "SegmentationPostprocessor"
    model_path: str = ""         # Optional — full path to model artifact

    @classmethod
    def from_model_instance(cls, instance: object) -> ModelManifest:
        """
        Extract manifest from a live ModelInstance (or ProcessingBackend).

        Uses get_summary() if available (ModelInstance contract),
        falls back to individual attribute probing for custom backends.
        """
        if hasattr(instance, "get_summary"):
            s = instance.get_summary()
            return cls(
                model_name=s.get("model_name", "unknown"),
                model_type=s.get("model_type", "unknown"),
                resolution=s.get("resolution", 0),
                precision=s.get("precision", "unknown"),
                device=s.get("active_device", "unknown"),
                confidence=s.get("confidence", 0.0),
                input_shape=tuple(s.get("input_shape", ())),
                num_outputs=s.get("num_outputs", 0),
                postprocessor=s.get("postprocessor", "unknown"),
                model_path=s.get("model_path", ""),
            )

        # Fallback for custom ProcessingBackend implementations
        input_shape = ()
        if hasattr(instance, "get_input_shape"):
            input_shape = instance.get_input_shape()

        return cls(
            model_name=getattr(instance, "model_name", "unknown"),
            model_type=getattr(instance, "model_type", "unknown"),
            resolution=getattr(instance, "resolution", 0),
            precision=getattr(instance, "precision", "unknown"),
            device=getattr(instance, "active_device", "unknown"),
            confidence=getattr(instance, "confidence", 0.0),
            input_shape=tuple(input_shape),
            num_outputs=0,
            postprocessor=type(instance).__name__,
        )

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "resolution": self.resolution,
            "precision": self.precision,
            "device": self.device,
            "confidence": self.confidence,
            "input_shape": list(self.input_shape),
            "num_outputs": self.num_outputs,
            "postprocessor": self.postprocessor,
        }
        if self.model_path:
            d["model_path"] = self.model_path
        return d

    def __rich__(self):
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        from rich.console import Group

        # Detail table
        table = Table(box=None, padding=(0, 2), show_header=False)
        table.add_column("Key", style="cyan bold")
        table.add_column("Value", style="yellow")

        table.add_row("Type", self.model_type)
        table.add_row("Resolution", f"{self.resolution}px")
        table.add_row("Precision", self.precision)
        table.add_row("Device", self.device)
        table.add_row("Confidence", f"{self.confidence:.2f}")
        table.add_row("Input Shape", str(self.input_shape))
        
        if self.model_path:
            # Truncate path if too long
            path_str = self.model_path
            if len(path_str) > 60:
                path_str = "..." + path_str[-57:]
            table.add_row("Path", Text(path_str, style="dim"))

        return Panel(
            table,
            title=f"[bold green]{self.model_name}[/bold green]",
            subtitle=f"[dim]{self.postprocessor}[/dim]",
            border_style="green",
            expand=False,
        )


@dataclass(frozen=True)
class FilterPolicyDescriptor:
    """
    Describes a filter policy without binding to the live instance.
    """

    policy_type: str
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_policy(cls, policy: object) -> Optional[FilterPolicyDescriptor]:
        """Extract descriptor from a live FilterPolicy, or None if no policy."""
        if policy is None:
            return None

        params: Dict[str, Any] = {}
        # Convention: FilterPolicy exposes thresholds as attributes
        for attr in ("person_confidence", "keypoint_confidence",
                     "min_keypoints", "min_box_area"):
            if hasattr(policy, attr):
                params[attr] = getattr(policy, attr)

        return cls(
            policy_type=type(policy).__name__,
            params=params,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"policy_type": self.policy_type, **self.params}


@dataclass(frozen=True)
class PipelineManifest:
    """
    Complete serializable description of an inference pipeline topology.

    This is the "shadow DOM" of the orchestrator — a data-only mirror
    of the live pipeline structure. It captures:

    - What stages exist, in what order
    - What model backs each stage
    - How each stage is scheduled
    - What filtering policy is active

    The manifest is the single source of truth for pipeline introspection.
    It is the starting point for:
    - Rich console rendering
    - JSON/YAML pipeline definition export
    - Pipeline comparison and diffing
    - Declarative pipeline reconstruction (future)

    Analogies:
    - Kubernetes: `kubectl get pod -o yaml`
    - Airflow: `dag.serialize()`
    - Temporal: `WorkflowExecutionInfo`
    - React: Virtual DOM / component tree
    """

    pipeline_type: str                              # e.g. "DualModelInference"
    stages: List[StageDescriptor]                   # Ordered stage topology
    filter_policy: Optional[FilterPolicyDescriptor] # Post-NMS filter config

    @property
    def stage_names(self) -> List[str]:
        """Ordered list of stage identifiers."""
        return [s.name for s in self.stages]

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    def stage(self, name: str) -> Optional[StageDescriptor]:
        """Look up a stage by name. Returns None if not found."""
        for s in self.stages:
            if s.name == name:
                return s
        return None

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize the full manifest to a JSON/YAML-ready dictionary.

        This is the format you'd write to a pipeline definition file.
        """
        return {
            "pipeline_type": self.pipeline_type,
            "stages": [
                {
                    "name": s.name,
                    "role": s.role,
                    "schedule": s.schedule.to_dict(),
                    "model": s.model.to_dict(),
                }
                for s in self.stages
            ],
            "filter_policy": (
                self.filter_policy.to_dict() if self.filter_policy else None
            ),
        }

    def __rich__(self):
        """
        Rich console rendering — the manifest renders itself because
        it IS the data. This is presentation of a value object,
        not business logic leaking into rendering.
        """
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        from rich.console import Group

        # Stage topology table
        table = Table(
            box=None,
            padding=(0, 2),
            show_header=True,
            header_style="bold underline",
        )
        table.add_column("Stage", style="cyan bold")
        table.add_column("Role", style="magenta")
        table.add_column("Model", style="green")
        table.add_column("Schedule", style="blue")
        table.add_column("Device", style="yellow")

        for stage in self.stages:
            m = stage.model
            model_label = f"{m.model_name} @ {m.resolution}px ({m.precision})"
            table.add_row(
                stage.name,
                stage.role,
                model_label,
                stage.schedule.human_label,
                m.device,
            )

        # Filter policy line
        if self.filter_policy:
            fp = self.filter_policy
            params_str = ", ".join(f"{k}={v}" for k, v in fp.params.items())
            policy_line = Text.from_markup(
                f"Filter: [bold]{fp.policy_type}[/bold]({params_str})"
            )
        else:
            policy_line = Text.from_markup("Filter: [dim]None[/dim]")

        return Panel(
            Group(table, Text(""), policy_line),
            title=f"[bold magenta]{self.pipeline_type}[/bold magenta]",
            subtitle="[dim]Pipeline Manifest · Bakery Runtime[/dim]",
            border_style="magenta",
            expand=False,
        )
