"""
Gradio UI for AutoGen Research Swarm.

Usage:
    uv run research-swarm-ui
    uv run python -m research_swarm.app
"""

import asyncio
import logging
import queue
import threading
from pathlib import Path
from typing import Generator

import gradio as gr

from .main import _configure_logging, run_research

_configure_logging(verbose=False)

# ── Live log handler ──────────────────────────────────────────────────────────

_SWARM_LOGGER = "research_swarm"

_AGENT_ICONS = {
    "Director": "🎯",
    "Creator": "⚙️",
    "Synthesizer": "📝",
}

_STEP_KEYWORDS = {
    "Starting research": "🔍",
    "Plan:": "📋",
    "Building specialist": "🔨",
    "Sandbox script": "💾",
    "Registered": "✅",
    "specialists ready": "🚀",
    "Researching:": "🔎",
    "Collected": "📦",
    "Synthesising": "🧬",
    "Report saved": "📄",
}


class _QueueHandler(logging.Handler):
    def __init__(self, log_queue: queue.Queue) -> None:
        super().__init__()
        self._queue = log_queue

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            # Only surface research_swarm log lines
            if record.name.startswith(_SWARM_LOGGER):
                icon = next((v for k, v in _STEP_KEYWORDS.items() if k in msg), "•")
                self._queue.put_nowait(f"{icon} {msg}")
        except Exception:
            pass


# ── Research runner ───────────────────────────────────────────────────────────

def _run_pipeline(
    topic: str,
    depth: str,
) -> Generator[tuple[str, str, str], None, None]:
    """
    Generator that streams agent activity lines to the UI while the pipeline runs,
    then yields the final report once complete.
    """
    if not topic.strip():
        yield "Please enter a research topic.", "", ""
        return

    log_queue: queue.Queue = queue.Queue()
    handler = _QueueHandler(log_queue)
    swarm_logger = logging.getLogger(_SWARM_LOGGER)
    swarm_logger.addHandler(handler)

    result_holder: list = []
    error_holder: list = []

    def _thread_target() -> None:
        try:
            result_holder.append(asyncio.run(run_research(topic.strip(), depth)))
        except Exception as exc:  # noqa: BLE001
            error_holder.append(exc)

    thread = threading.Thread(target=_thread_target, daemon=True)
    thread.start()

    log_lines: list[str] = []

    try:
        while thread.is_alive() or not log_queue.empty():
            try:
                line = log_queue.get(timeout=0.2)
                log_lines.append(line)
                yield "\n".join(log_lines), "*Researching — please wait...*", ""
            except queue.Empty:
                continue
    finally:
        swarm_logger.removeHandler(handler)

    thread.join()

    if error_holder:
        err = str(error_holder[0])
        yield "\n".join(log_lines), f"**Pipeline error:**\n\n```\n{err}\n```", ""
        return

    result = result_holder[0]
    log_lines.append(f"📄 Report saved → {result.report_path}")
    report_md = Path(result.report_path).read_text(encoding="utf-8")

    yield "\n".join(log_lines), report_md, result.report_path


# ── Gradio UI ─────────────────────────────────────────────────────────────────

_CSS = """
#log-box textarea {
    font-family: monospace;
    font-size: 0.82rem;
    background: #0f1117;
    color: #c9d1d9;
}
#report-box {
    min-height: 500px;
}
"""

with gr.Blocks(title="AutoGen Research Swarm") as demo:

    gr.Markdown(
        """
        # AutoGen Research Swarm
        *Distributed multi-agent research powered by [Microsoft AutoGen](https://microsoft.github.io/autogen/)*

        Enter a topic — the swarm dynamically assembles a specialist team, researches in parallel,
        and synthesises a structured Markdown report.
        """
    )

    with gr.Row():
        topic_input = gr.Textbox(
            label="Research Topic",
            placeholder="e.g. AI in healthcare, Future of remote work, Quantum computing...",
            scale=4,
        )
        depth_input = gr.Dropdown(
            choices=["shallow", "medium", "deep"],
            value="medium",
            label="Depth",
            scale=1,
        )
        run_btn = gr.Button("Run Research", variant="primary", scale=1)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Agent Activity")
            log_output = gr.Textbox(
                label="",
                placeholder="Agent log will stream here...",
                lines=20,
                max_lines=40,
                interactive=False,
                elem_id="log-box",
            )

        with gr.Column(scale=2):
            gr.Markdown("### Report")
            report_output = gr.Markdown(
                value="*Results will appear here once the pipeline completes...*",
                elem_id="report-box",
            )

    with gr.Row():
        path_output = gr.Textbox(
            label="Report saved to",
            interactive=False,
            placeholder="output/report_....md",
        )

    run_btn.click(
        fn=_run_pipeline,
        inputs=[topic_input, depth_input],
        outputs=[log_output, report_output, path_output],
    )


def main() -> None:
    demo.launch(share=False, inbrowser=True, theme=gr.themes.Soft(), css=_CSS)


if __name__ == "__main__":
    main()
