"""
research-swarm CLI entry point.

Usage:
    uv run research-swarm "AI in healthcare" --depth medium
    uv run python -m research_swarm.main "Quantum computing trends" --depth deep
"""

import argparse
import asyncio
import logging
import socket
import sys
from pathlib import Path

from autogen_core import AgentId
from autogen_ext.models.openai import OpenAIChatCompletionClient
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.text import Text

from .agents import CreatorAgent, DirectorAgent, SynthesizerAgent
from .config import settings
from .messages import ResearchComplete, ResearchRequest
from .runtime import create_worker, start_host
from .tools import get_mcp_tools, get_search_tools

console = Console()


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        for noisy in ("httpx", "httpcore", "openai", "grpc", "autogen_core"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def _find_free_port() -> int:
    """Return an available localhost port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def _make_model_client(model: str) -> OpenAIChatCompletionClient:
    return OpenAIChatCompletionClient(model=model, api_key=settings.openai_api_key)


async def _build_tool_factory():
    mcp_tools = await get_mcp_tools() if settings.use_mcp else []
    all_tools = mcp_tools + get_search_tools()

    def factory():
        return all_tools

    return factory


async def run_research(topic: str, depth: str) -> ResearchComplete:
    """
    Bootstraps the distributed gRPC runtime and runs the research pipeline.

    A free port is chosen dynamically so multiple runs (e.g. from the Gradio UI)
    never conflict with each other.

    Architecture:
      host               — gRPC message broker (GrpcWorkerAgentRuntimeHost)
      director_worker    — hosts DirectorAgent
      creator_worker     — hosts CreatorAgent + dynamically-spawned ResearcherAgents
      synthesizer_worker — hosts SynthesizerAgent
    """
    address = f"localhost:{_find_free_port()}"

    host = await start_host(address)
    director_worker, creator_worker, synthesizer_worker = await asyncio.gather(
        create_worker(address),
        create_worker(address),
        create_worker(address),
    )

    try:
        director_client = _make_model_client(settings.director_model)
        researcher_client = _make_model_client(settings.researcher_model)
        synthesizer_client = _make_model_client(settings.synthesizer_model)
        tool_factory = await _build_tool_factory()

        await DirectorAgent.register(
            director_worker,
            "director",
            lambda: DirectorAgent(model_client=director_client),
        )
        await CreatorAgent.register(
            creator_worker,
            "creator",
            lambda: CreatorAgent(
                worker=creator_worker,
                model_client=researcher_client,
                tool_factory=tool_factory,
            ),
        )
        await SynthesizerAgent.register(
            synthesizer_worker,
            "synthesizer",
            lambda: SynthesizerAgent(model_client=synthesizer_client),
        )

        result: ResearchComplete = await director_worker.send_message(
            ResearchRequest(topic=topic, depth=depth),
            AgentId("director", "default"),
        )
    finally:
        await asyncio.gather(
            director_worker.stop(),
            creator_worker.stop(),
            synthesizer_worker.stop(),
        )
        await host.stop()

    return result


def cli() -> None:
    parser = argparse.ArgumentParser(
        prog="research-swarm",
        description="Run a distributed multi-agent research swarm on any topic.",
    )
    parser.add_argument("topic", help="The research topic or question.")
    parser.add_argument(
        "--depth",
        choices=["shallow", "medium", "deep"],
        default=settings.research_depth,
        help="Research depth (default: %(default)s).",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging.")
    args = parser.parse_args()

    _configure_logging(args.verbose)

    console.print(
        Panel(
            Text(f"Topic: {args.topic}\nDepth:  {args.depth}", justify="center"),
            title="[bold cyan]AutoGen Research Swarm[/bold cyan]",
            border_style="cyan",
        )
    )

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console, transient=True) as progress:
        progress.add_task("Running research pipeline...", total=None)
        try:
            result = asyncio.run(run_research(args.topic, args.depth))
        except KeyboardInterrupt:
            console.print("[yellow]Interrupted.[/yellow]")
            sys.exit(1)
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")
            logging.getLogger(__name__).exception("Pipeline failed")
            sys.exit(1)

    console.print(
        Panel(
            f"[green]Research complete![/green]\n\n"
            f"[bold]Specialists used:[/bold] {result.num_specialists}\n"
            f"[bold]Report saved to:[/bold]  {result.report_path}",
            title="[bold green]Done[/bold green]",
            border_style="green",
        )
    )

    report_text = Path(result.report_path).read_text(encoding="utf-8")
    console.rule("[cyan]Report Preview[/cyan]")
    console.print(report_text[:3000] + ("\n...[truncated]" if len(report_text) > 3000 else ""))


if __name__ == "__main__":
    cli()
