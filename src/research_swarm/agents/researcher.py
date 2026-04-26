import json
import logging
import re

from autogen_agentchat.agents import AssistantAgent
from autogen_core import MessageContext, RoutedAgent, message_handler
from autogen_core.models import ChatCompletionClient
from autogen_core.tools import FunctionTool

from ..messages import ResearchFinding, ResearchTask

logger = logging.getLogger(__name__)

_RESEARCH_SUFFIX = (
    "\n\nAfter your research, end your response with a JSON metadata block like:\n"
    '```json\n{"confidence": 0.85, "sources": ['
    '{"title": "...", "url": "...", "snippet": "..."}'
    "]}\n```"
)


class ResearcherAgent(RoutedAgent):
    """
    A specialist researcher that wraps an AutoGen AgentChat AssistantAgent.

    Each instance has a unique persona and focus area, generated dynamically
    by the CreatorAgent at runtime. The inner AssistantAgent handles all
    multi-turn tool-use (web search) transparently.
    """

    def __init__(
        self,
        specialist_name: str,
        specialty: str,
        persona: str,
        focus_area: str,
        model_client: ChatCompletionClient,
        tools: list[FunctionTool],
    ) -> None:
        super().__init__(f"Specialist researcher: {specialty}")
        self._specialist_name = specialist_name
        self._specialty = specialty
        self._persona = persona
        self._focus_area = focus_area
        self._model_client = model_client
        self._tools = tools

    @message_handler
    async def handle_research_task(
        self, message: ResearchTask, ctx: MessageContext
    ) -> ResearchFinding:
        logger.info("[%s] Researching: %s", self._specialist_name, message.focus_area)

        system_message = (
            f"{self._persona}\n\n"
            f"Overall research topic: {message.research_topic}\n"
            f"Your specific focus: {message.focus_area}\n"
            f"Depth level: {message.depth} (shallow=overview, medium=detailed, deep=exhaustive)\n\n"
            "Use available search tools to gather current, factual information. "
            "Be precise and cite your sources."
        )

        assistant = AssistantAgent(
            name=self._specialist_name,
            model_client=self._model_client,
            tools=self._tools,
            system_message=system_message,
            reflect_on_tool_use=True,
        )

        task = (
            f"Research '{message.focus_area}' in the context of '{message.research_topic}'. "
            "Identify key facts, trends, challenges, and opportunities. "
            f"Aim for a {message.depth} level of analysis."
            f"{_RESEARCH_SUFFIX}"
        )

        response = await assistant.run(task=task)
        content = response.messages[-1].content if response.messages else "No findings produced."

        sources, confidence = self._extract_metadata(content)

        return ResearchFinding(
            task_id=message.task_id,
            specialist_name=self._specialist_name,
            specialty=self._specialty,
            focus_area=message.focus_area,
            content=content,
            sources=sources,
            confidence=confidence,
        )

    @staticmethod
    def _extract_metadata(content: str) -> tuple[list[dict], float]:
        """Parse the trailing JSON metadata block appended by the agent."""
        sources: list[dict] = []
        confidence = 0.7

        match = re.search(r"```json\s*(\{.*?\})\s*```", content, re.DOTALL)
        if match:
            try:
                meta = json.loads(match.group(1))
                confidence = float(meta.get("confidence", 0.7))
                sources = meta.get("sources", [])
            except (json.JSONDecodeError, ValueError):
                pass

        return sources, max(0.0, min(1.0, confidence))
