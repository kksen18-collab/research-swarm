from datetime import datetime, timezone

from pydantic import BaseModel, Field


class SpecialistSpec(BaseModel):
    name: str = Field(description="Short identifier for the specialist, e.g. 'MarketAnalyst'")
    specialty: str = Field(description="Domain of expertise, e.g. 'Market Research & Competitive Intelligence'")
    persona: str = Field(description="Character, tone and approach, e.g. 'You are a rigorous market analyst...'")
    focus_area: str = Field(description="Specific sub-topic to research, e.g. 'Market size and growth trends'")


class SpecialistPlan(BaseModel):
    topic: str
    rationale: str = Field(description="Why these specialists were chosen and how they complement each other")
    specialists: list[SpecialistSpec]


class Source(BaseModel):
    title: str
    url: str = Field(default="")
    snippet: str = Field(default="")


class Finding(BaseModel):
    specialist: str
    specialty: str
    focus_area: str
    content: str
    sources: list[Source] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.7)


class ResearchReport(BaseModel):
    topic: str
    executive_summary: str
    findings: list[Finding]
    synthesis: str
    key_insights: list[str]
    recommendations: list[str]
    limitations: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_markdown(self) -> str:
        lines: list[str] = [
            f"# Research Report: {self.topic}",
            f"*Generated: {self.generated_at.strftime('%Y-%m-%d %H:%M UTC')}*",
            "",
            "## Executive Summary",
            self.executive_summary,
            "",
            "---",
            "",
            "## Findings by Specialist",
        ]

        for finding in self.findings:
            lines += [
                "",
                f"### {finding.specialist} — {finding.focus_area}",
                f"*Specialty: {finding.specialty} &nbsp;|&nbsp; Confidence: {finding.confidence:.0%}*",
                "",
                finding.content,
                "",
            ]
            if finding.sources:
                lines.append("**Sources:**")
                for src in finding.sources:
                    if src.url:
                        lines.append(f"- [{src.title}]({src.url})")
                    else:
                        lines.append(f"- {src.title}")
                lines.append("")

        lines += [
            "---",
            "",
            "## Synthesis",
            self.synthesis,
            "",
            "## Key Insights",
        ]
        for insight in self.key_insights:
            lines.append(f"- {insight}")

        lines += [
            "",
            "## Recommendations",
        ]
        for rec in self.recommendations:
            lines.append(f"- {rec}")

        lines += [
            "",
            "## Limitations",
            self.limitations,
        ]

        return "\n".join(lines)
