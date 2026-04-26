import asyncio
import dataclasses
import json
import logging
import uuid
from pathlib import Path

from autogen_core import AgentId, MessageContext, RoutedAgent, message_handler
from autogen_core.models import ChatCompletionClient, SystemMessage, UserMessage

from ..config import settings
from ..messages import (
    CreateSpecialistRequest,
    ResearchComplete,
    ResearchFinding,
    ResearchRequest,
    ResearchTask,
    SpecialistCreatedNotification,
    SynthesisRequest,
)
from ..schemas import ResearchReport, SpecialistPlan

logger = logging.getLogger(__name__)

_PLANNING_SYSTEM = """You are a Research Director. Given a research topic, design a team of complementary
specialist researchers. Each specialist should cover a distinct angle so the combined output is
comprehensive and non-redundant.

Respond with valid JSON matching this schema exactly:
{
  "topic": "string",
  "rationale": "string",
  "specialists": [
    {
      "name": "string (PascalCase, no spaces)",
      "specialty": "string",
      "persona": "string (system prompt for the specialist)",
      "focus_area": "string (specific sub-topic to investigate)"
    }
  ]
}"""


class DirectorAgent(RoutedAgent):
    """
    Orchestrates the entire research pipeline.

    Responsibilities:
    1. Plans a team of specialists via structured LLM output (SpecialistPlan).
    2. Sends CreateSpecialistRequest messages to CreatorAgent — in parallel —
       to dynamically spawn each specialist on the gRPC worker pool.
    3. Dispatches ResearchTask messages to the newly-created specialists — in
       parallel — using asyncio.gather for concurrent execution.
    4. Forwards all findings to SynthesizerAgent and receives a ResearchReport.
    5. Persists the report to disk and returns ResearchComplete to the caller.
    """

    def __init__(self, model_client: ChatCompletionClient) -> None:
        super().__init__("Research Director — orchestrates the specialist swarm")
        self._model_client = model_client

    @message_handler
    async def handle_research_request(
        self, message: ResearchRequest, ctx: MessageContext
    ) -> ResearchComplete:
        logger.info("[Director] Starting research on: '%s' (depth=%s)", message.topic, message.depth)

        # ── Step 1: Plan the specialist team ──────────────────────────────────
        plan = await self._plan_specialists(message.topic, message.depth)
        logger.info(
            "[Director] Plan: %d specialists → %s",
            len(plan.specialists),
            [s.name for s in plan.specialists],
        )

        # ── Step 2: Spawn all specialists in parallel ──────────────────────────
        creation_tasks = [
            self.send_message(
                CreateSpecialistRequest(
                    specialist_name=spec.name,
                    specialty=spec.specialty,
                    persona=spec.persona,
                    focus_area=spec.focus_area,
                    research_topic=message.topic,
                ),
                AgentId("creator", "default"),
            )
            for spec in plan.specialists
        ]
        notifications: list[SpecialistCreatedNotification] = list(
            await asyncio.gather(*creation_tasks)
        )
        logger.info("[Director] All %d specialists ready.", len(notifications))

        # ── Step 3: Dispatch research tasks in parallel ───────────────────────
        research_tasks = [
            self.send_message(
                ResearchTask(
                    task_id=str(uuid.uuid4())[:8],
                    research_topic=message.topic,
                    focus_area=notif.focus_area,
                    depth=message.depth,
                ),
                AgentId(notif.agent_type, "default"),
            )
            for notif in notifications
        ]
        findings: list[ResearchFinding] = list(await asyncio.gather(*research_tasks))
        logger.info("[Director] Collected %d findings.", len(findings))

        # ── Step 4: Synthesise ────────────────────────────────────────────────
        report: ResearchReport = await self.send_message(
            SynthesisRequest(
                topic=message.topic,
                findings=[dataclasses.asdict(f) for f in findings],
                depth=message.depth,
            ),
            AgentId("synthesizer", "default"),
        )

        # ── Step 5: Persist ───────────────────────────────────────────────────
        report_path = self._save_report(report)
        logger.info("[Director] Report saved → %s", report_path)

        return ResearchComplete(
            topic=message.topic,
            report_path=str(report_path),
            num_specialists=len(notifications),
        )

    async def _plan_specialists(self, topic: str, depth: str) -> SpecialistPlan:
        depth_guidance = {
            "shallow": "2-3 specialists covering broad angles",
            "medium": f"3-{settings.max_specialists} specialists with moderate specialisation",
            "deep": f"{settings.max_specialists} highly-specialised researchers",
        }.get(depth, f"up to {settings.max_specialists} specialists")

        prompt = (
            f"Design a research team for this topic: '{topic}'\n"
            f"Use {depth_guidance}. Ensure specialists are complementary, not overlapping.\n"
            "Respond with the JSON schema from your system prompt."
        )

        result = await self._model_client.create(
            messages=[
                SystemMessage(content=_PLANNING_SYSTEM),
                UserMessage(content=prompt, source="user"),
            ],
            json_output=True,
        )

        data = json.loads(result.content)
        plan = SpecialistPlan.model_validate(data)

        # Respect max_specialists cap
        plan.specialists = plan.specialists[: settings.max_specialists]
        return plan

    @staticmethod
    def _save_report(report: ResearchReport) -> Path:
        output_dir = Path(settings.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        slug = report.topic.lower().replace(" ", "_")[:40]
        filename = f"report_{slug}_{report.generated_at.strftime('%Y%m%d_%H%M%S')}.md"
        path = output_dir / filename

        path.write_text(report.to_markdown(), encoding="utf-8")
        return path
