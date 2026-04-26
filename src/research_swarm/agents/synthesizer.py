import json
import logging

from autogen_core import MessageContext, RoutedAgent, message_handler
from autogen_core.models import ChatCompletionClient, SystemMessage, UserMessage

from ..messages import SynthesisRequest
from ..schemas import Finding, ResearchReport, Source

logger = logging.getLogger(__name__)

_SYNTHESIS_SYSTEM = """You are a senior research analyst. You receive findings from multiple specialist
researchers and synthesize them into a coherent, structured research report.

Your response must be valid JSON matching this exact schema:
{
  "executive_summary": "string",
  "synthesis": "string",
  "key_insights": ["string", ...],
  "recommendations": ["string", ...],
  "limitations": "string"
}

Be analytical, balanced, and cite specialist names when attributing specific findings."""


class SynthesizerAgent(RoutedAgent):
    """
    Aggregates all specialist findings into a single structured ResearchReport.

    Uses the model's structured JSON output capability to enforce a consistent
    report schema (Pydantic ResearchReport).
    """

    def __init__(self, model_client: ChatCompletionClient) -> None:
        super().__init__("Research Synthesizer — produces the final structured report")
        self._model_client = model_client

    @message_handler
    async def handle_synthesis_request(
        self, message: SynthesisRequest, ctx: MessageContext
    ) -> ResearchReport:
        logger.info(
            "[Synthesizer] Synthesising %d findings on '%s'",
            len(message.findings),
            message.topic,
        )

        findings_text = self._format_findings(message.findings)
        prompt = (
            f"Research topic: {message.topic}\n"
            f"Depth: {message.depth}\n\n"
            f"Specialist findings:\n\n{findings_text}\n\n"
            "Synthesise these into a comprehensive report. "
            "Respond with the JSON schema described in your system prompt."
        )

        result = await self._model_client.create(
            messages=[
                SystemMessage(content=_SYNTHESIS_SYSTEM),
                UserMessage(content=prompt, source="user"),
            ],
            json_output=True,
        )

        synthesis_data = json.loads(result.content)

        findings = [self._to_finding(f) for f in message.findings]

        return ResearchReport(
            topic=message.topic,
            executive_summary=synthesis_data.get("executive_summary", ""),
            findings=findings,
            synthesis=synthesis_data.get("synthesis", ""),
            key_insights=synthesis_data.get("key_insights", []),
            recommendations=synthesis_data.get("recommendations", []),
            limitations=synthesis_data.get("limitations", ""),
        )

    @staticmethod
    def _format_findings(findings: list[dict]) -> str:
        parts: list[str] = []
        for f in findings:
            confidence = f.get("confidence", 0.7)
            parts.append(
                f"## {f.get('specialist_name', '')} ({f.get('specialty', '')})\n"
                f"Focus: {f.get('focus_area', '')}\n"
                f"Confidence: {confidence:.0%}\n\n"
                f"{f.get('content', '')}"
            )
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _to_finding(f: dict) -> Finding:
        sources = [
            Source(
                title=s.get("title", ""),
                url=s.get("url", ""),
                snippet=s.get("snippet", ""),
            )
            for s in f.get("sources", [])
        ]
        return Finding(
            specialist=f.get("specialist_name", ""),
            specialty=f.get("specialty", ""),
            focus_area=f.get("focus_area", ""),
            content=f.get("content", ""),
            sources=sources,
            confidence=f.get("confidence", 0.7),
        )
