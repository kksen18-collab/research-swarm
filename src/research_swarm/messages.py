from dataclasses import dataclass, field


@dataclass
class ResearchRequest:
    """Sent by the user / CLI to kick off the entire research pipeline."""

    topic: str
    depth: str = "medium"


@dataclass
class CreateSpecialistRequest:
    """Director → Creator: request to dynamically spawn a specialist researcher."""

    specialist_name: str
    specialty: str
    persona: str
    focus_area: str
    research_topic: str


@dataclass
class SpecialistCreatedNotification:
    """Creator → Director: confirmation that a specialist has been registered."""

    specialist_name: str
    agent_type: str   # gRPC type name; Director reconstructs AgentId(agent_type, "default")
    focus_area: str   # passed through so Director can use the original plan's focus_area


@dataclass
class ResearchTask:
    """Director → Researcher: instruction to research a specific focus area."""

    task_id: str
    research_topic: str
    focus_area: str
    depth: str


@dataclass
class ResearchFinding:
    """Researcher → Director: the findings from one specialist's research pass."""

    task_id: str
    specialist_name: str
    specialty: str
    focus_area: str
    content: str
    sources: list[dict] = field(default_factory=list)
    confidence: float = 0.7


@dataclass
class SynthesisRequest:
    """Director → Synthesizer: all raw findings to be combined into a final report.

    findings is list[dict] (not list[ResearchFinding]) because the gRPC runtime
    deserializes nested dataclasses as plain dicts on the receiving worker.
    """

    topic: str
    findings: list[dict]
    depth: str


@dataclass
class ResearchComplete:
    """Returned by Director to the CLI once the full pipeline finishes."""

    topic: str
    report_path: str
    num_specialists: int
