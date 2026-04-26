# AutoGen Research Swarm

A distributed, multi-agent AI research system that dynamically assembles a team of specialist researchers for any topic — powered by [Microsoft AutoGen](https://microsoft.github.io/autogen/).

## What It Does

Given a research topic (e.g. *"AI in healthcare"*), the system:

1. **Plans** a bespoke team of specialist agents using structured LLM output
2. **Spawns** those agents dynamically at runtime — no hardcoded agent definitions
3. **Researches** in parallel across all specialists using web search tools
4. **Synthesises** all findings into a single, structured Markdown report

---

## Gradio UI

```bash
uv run research-swarm-ui
```

The UI opens in your browser with a live agent activity log on the left and the rendered report on the right.

![UI layout: topic input + depth selector → Run button → live agent log | rendered Markdown report]

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         gRPC Host (dynamic port)                    │
│                    Message broker — routes all traffic              │
└───────────────┬──────────────────┬──────────────────────────────────┘
                │                  │                   │
     ┌──────────▼───────┐ ┌────────▼────────┐ ┌───────▼──────────────┐
     │  director_worker  │ │  creator_worker  │ │  synthesizer_worker  │
     │                   │ │                  │ │                      │
     │  DirectorAgent    │ │  CreatorAgent    │ │  SynthesizerAgent    │
     │                   │ │  + [dynamic]     │ │                      │
     │  Orchestrates the │ │  ResearcherAgent │ │  Aggregates findings │
     │  entire pipeline  │ │  ResearcherAgent │ │  → ResearchReport    │
     │                   │ │  ResearcherAgent │ │                      │
     └───────────────────┘ └──────────────────┘ └──────────────────────┘
```

### Message Flow

```
CLI / Gradio UI
 └─► ResearchRequest ──────────────────────────────► DirectorAgent
                                                           │
                              ┌────────────────────────────┤ 1. Plan specialists
                              │  CreateSpecialistRequest   │    (structured LLM output → SpecialistPlan)
                              ▼                            │
                        CreatorAgent  ◄───────────────────-┤ 2. Spawn in parallel
                              │ SpecialistCreatedNotification   │    (dynamic type() class + gRPC register)
                              └────────────────────────────┤
                                                           │ 3. Dispatch ResearchTasks in parallel
                  ┌────────────────────────────────────────┤
                  ▼           ▼                        ▼   │
           ResearcherA  ResearcherB  ...  ResearcherN       │
           (AssistantAgent + Serper tools)                  │
                  │           │                        │   │
                  └──────── ResearchFinding (×N) ──────────┘
                                                           │ 4. Synthesise
                              SynthesisRequest ────────────┼──► SynthesizerAgent
                              ResearchReport  ◄────────────┘
                                                           │ 5. Save Markdown
                              ResearchComplete ◄───────────┘
CLI / Gradio UI ◄──────────────────────────────────────────┘
```

---

## Key Concepts Demonstrated in This Project

| Concept | Where |
|---|---|
| **AutoGen Core `RoutedAgent`** | All four agents |
| **`@message_handler` typed routing** | Every agent — one handler per message dataclass |
| **Dynamic agent generation** | `CreatorAgent._build_specialist_class()` — `type()` at runtime |
| **gRPC distributed runtime** | `runtime/setup.py` — host + three workers |
| **AgentChat `AssistantAgent`** | `ResearcherAgent` — inner agent handles multi-turn tool use |
| **Structured Pydantic outputs** | `SpecialistPlan`, `ResearchReport` — `json_output=True` |
| **Web search tools** | `tools/search.py` — LangChain `GoogleSerperAPIWrapper` |
| **MCP tools (optional)** | `tools/search.py` — `StdioMcpToolAdapter` |
| **`asyncio.gather` parallelism** | `director.py` — parallel spawn + parallel research |
| **Gradio streaming UI** | `app.py` — generator function with live log + report |

---

## AutoGen Concepts Reference

This project grew out of a series of AutoGen labs. The sections below document the key AutoGen concepts encountered along the way.

---

### 1. AgentChat vs AutoGen Core

AutoGen has two distinct layers. Understanding which to use is the most important conceptual decision.

| | **AgentChat** | **AutoGen Core** |
|---|---|---|
| Level | High-level | Low-level |
| Communication | Conversational chat messages | Typed Python dataclasses |
| Agents | `AssistantAgent`, `UserProxyAgent` | `RoutedAgent` subclasses |
| Teams | `RoundRobinGroupChat`, `SelectorGroupChat` | Manual orchestration |
| Best for | Chatbot-style pipelines, quick prototyping | Custom routing, distributed systems |
| Runtime | Embedded in the agent | Injected — swap local ↔ gRPC |

Think of **AgentChat** as the Django of multi-agent systems (batteries included), and **AutoGen Core** as the WSGI layer (full control, more code).

---

### 2. Agent Communication in Chat Mode (AgentChat)

In AgentChat, agents pass `BaseChatMessage` objects (most commonly `TextMessage`) in a shared conversation thread. A *team* controls turn order.

```python
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat, SelectorGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient

client = OpenAIChatCompletionClient(model="gpt-4o-mini")

writer = AssistantAgent(
    name="Writer",
    model_client=client,
    system_message="You write concise blog posts.",
)
critic = AssistantAgent(
    name="Critic",
    model_client=client,
    system_message="You critique writing and suggest improvements.",
)

# Agents take turns in a fixed round-robin order
team = RoundRobinGroupChat(
    [writer, critic],
    termination_condition=TextMentionTermination("APPROVED"),
    max_turns=6,
)
result = await team.run(task="Write a blog post about AI ethics.")

# Or let a selector model decide who speaks next
team = SelectorGroupChat([writer, critic], model_client=client)
```

**Key point:** In chat mode, agents don't address each other directly — the *team* orchestrates whose turn it is. Each agent sees the full conversation history.

---

### 3. Agent Communication in Core Mode (AutoGen Core)

In Core mode, agents communicate by sending typed **dataclass messages** directly to each other by `AgentId`. The runtime routes the message to the handler that matches the message type.

```python
from dataclasses import dataclass
from autogen_core import RoutedAgent, message_handler, AgentId, MessageContext
from autogen_core import SingleThreadedAgentRuntime

@dataclass
class Question:
    text: str

@dataclass
class Answer:
    text: str

class ExpertAgent(RoutedAgent):
    def __init__(self) -> None:
        super().__init__("Domain expert")

    @message_handler
    async def handle_question(self, message: Question, ctx: MessageContext) -> Answer:
        # The return value is automatically sent back to the caller
        return Answer(text=f"Expert answer to: {message.text}")

class OrchestratorAgent(RoutedAgent):
    def __init__(self) -> None:
        super().__init__("Orchestrator")

    @message_handler
    async def handle_task(self, message: Question, ctx: MessageContext) -> Answer:
        # Send to expert and await response — request/reply pattern
        answer = await self.send_message(
            Question(text=message.text),
            AgentId("expert", "default"),
        )
        return answer

# Wire it up
runtime = SingleThreadedAgentRuntime()
await ExpertAgent.register(runtime, "expert", lambda: ExpertAgent())
await OrchestratorAgent.register(runtime, "orchestrator", lambda: OrchestratorAgent())
runtime.start()

result = await runtime.send_message(
    Question(text="What is quantum entanglement?"),
    AgentId("orchestrator", "default"),
)
await runtime.stop_when_idle()
```

**Key differences from chat mode:**
- Messages are **typed** — each dataclass gets its own `@message_handler`
- Agents address each other **directly** by `AgentId(type, key)`
- The return value of a handler is sent back to the **caller** (request/reply)
- The runtime is **swappable** — the same agent code runs locally or over gRPC

---

### 4. Tool Use

Both AgentChat and Core support tools. A `FunctionTool` wraps any async Python function.

```python
from autogen_core.tools import FunctionTool
from autogen_agentchat.agents import AssistantAgent

async def web_search(query: str, num_results: int = 5) -> str:
    """Search the web for up-to-date information."""
    # ... call Serper/Bing/etc.
    return results_text

search_tool = FunctionTool(
    web_search,
    description="Search the web for current information on any topic.",
)

agent = AssistantAgent(
    name="researcher",
    model_client=client,
    tools=[search_tool],
    reflect_on_tool_use=True,  # agent reflects on tool output before final answer
)
```

`reflect_on_tool_use=True` adds an extra LLM pass after tool calls, letting the agent reason about the results before responding — important for research-style tasks.

---

### 5. LangChain Tools as AutoGen Tools

LangChain has a rich ecosystem of pre-built tools. `LangChainToolAdapter` wraps any LangChain tool so it can be used in an AutoGen agent unchanged.

```python
from autogen_ext.tools.langchain import LangChainToolAdapter
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import Tool

# LangChain tool
serper = GoogleSerperAPIWrapper(serper_api_key="...")
lc_tool = Tool(
    name="web_search",
    func=serper.run,
    description="Search the web using the Serper API.",
)

# Wrap for AutoGen
autogen_tool = LangChainToolAdapter(lc_tool)

agent = AssistantAgent(
    name="researcher",
    model_client=client,
    tools=[autogen_tool],
)
```

Other useful LangChain tools that work this way:
- `FileManagementToolkit` — read/write/list files
- `WikipediaQueryRun` — query Wikipedia
- `PythonREPLTool` — execute Python code
- Any custom LangChain `BaseTool` subclass

---

### 6. Multimodal Inputs

AutoGen AgentChat supports images alongside text via `MultiModalMessage`. The underlying model must support vision (e.g. `gpt-4o`).

```python
from autogen_agentchat.messages import MultiModalMessage
from autogen_core import Image as AutoGenImage
from autogen_core._cancellation_token import CancellationToken
import PIL.Image

# Load an image
pil_image = PIL.Image.open("chart.png")

# Build a multimodal message
message = MultiModalMessage(
    content=["Analyse the trends shown in this chart:", AutoGenImage(pil_image)],
    source="user",
)

# Run it through a vision-capable agent
response = await agent.on_messages([message], CancellationToken())
print(response.chat_message.content)
```

You can also pass images from URLs directly:

```python
from autogen_core import Image as AutoGenImage
import PIL.Image
import requests
from io import BytesIO

url = "https://example.com/chart.png"
img = PIL.Image.open(BytesIO(requests.get(url).content))
autogen_img = AutoGenImage(img)
```

---

### 7. Model Context Protocol (MCP) Tools

[MCP](https://modelcontextprotocol.io) is Anthropic's open standard for connecting AI models to external tools and data sources. AutoGen supports MCP servers via `StdioMcpToolAdapter`.

```python
from autogen_ext.tools.mcp import StdioMcpToolAdapter, StdioServerParams

# mcp-server-fetch: lets the agent fetch any URL
params = StdioServerParams(
    command="npx",
    args=["-y", "@modelcontextprotocol/server-fetch"],
)
adapter = StdioMcpToolAdapter(server_params=params)
await adapter.start()

# adapter.tools is a standard list of AutoGen FunctionTools
agent = AssistantAgent(
    name="web_reader",
    model_client=client,
    tools=adapter.tools,
)
```

Other MCP servers: `mcp-server-filesystem`, `mcp-server-github`, `mcp-server-postgres`, and many community-built servers.

> **Windows note:** MCP servers launch via `npx` which requires Node.js. On Windows, running inside WSL is recommended for full compatibility.

---

### 8. Structured Outputs

Both the model client and AgentChat support returning structured Pydantic models instead of raw text.

**Via the model client (lower level):**

```python
from pydantic import BaseModel
from autogen_core.models import UserMessage

class ResearchPlan(BaseModel):
    specialists: list[str]
    rationale: str

result = await client.create(
    messages=[UserMessage(content="Plan a 3-person research team for AI ethics.", source="user")],
    json_output=True,          # returns a JSON string in result.content
)
plan = ResearchPlan.model_validate_json(result.content)
```

Passing a Pydantic model type directly (uses OpenAI structured outputs / JSON schema enforcement):

```python
result = await client.create(
    messages=[...],
    json_output=ResearchPlan,  # enforces the schema at the API level
)
```

**Via AssistantAgent:**

```python
from pydantic import BaseModel

class ImageDescription(BaseModel):
    objects: list[str]
    mood: str
    summary: str

# The agent's final response will be a structured object
response = await agent.run(
    task="Describe this image.",
    # output_type=ImageDescription  # coming in newer versions
)
```

---

### 9. Teams (AgentChat)

Teams manage multi-agent conversations with configurable turn order and termination.

```python
from autogen_agentchat.teams import RoundRobinGroupChat, SelectorGroupChat
from autogen_agentchat.conditions import (
    TextMentionTermination,
    MaxMessageTermination,
    StopMessageTermination,
)

# Fixed turn order
team = RoundRobinGroupChat(
    participants=[agent1, agent2, agent3],
    termination_condition=TextMentionTermination("DONE") | MaxMessageTermination(10),
)

# Model selects who speaks next based on context
team = SelectorGroupChat(
    participants=[agent1, agent2, agent3],
    model_client=client,
    selector_prompt="Select the best agent to respond next given the conversation so far.",
)

result = await team.run(task="Build a marketing strategy for a SaaS product.")
for msg in result.messages:
    print(f"{msg.source}: {msg.content}")
```

Termination conditions can be composed with `|` (OR) and `&` (AND).

---

### 10. Distributed Runtime (gRPC)

The gRPC runtime runs agents in separate processes or machines. The agent code is identical to the local `SingleThreadedAgentRuntime` — only the bootstrap code changes.

```python
from autogen_ext.runtimes.grpc import GrpcWorkerAgentRuntime, GrpcWorkerAgentRuntimeHost

# ── Process 1: the host (message broker) ─────────────────────────────────────
host = GrpcWorkerAgentRuntimeHost(address="localhost:50051")
host.start()  # sync

# ── Process 2: worker A ───────────────────────────────────────────────────────
worker_a = GrpcWorkerAgentRuntime(host_address="localhost:50051")
await worker_a.start()  # async
await AgentTypeA.register(worker_a, "agent_a", lambda: AgentTypeA())

# ── Process 3: worker B ───────────────────────────────────────────────────────
worker_b = GrpcWorkerAgentRuntime(host_address="localhost:50051")
await worker_b.start()
await AgentTypeB.register(worker_b, "agent_b", lambda: AgentTypeB())

# Cross-worker messaging is transparent — agent_a can message agent_b by AgentId
await worker_a.send_message(MyMessage("hello"), AgentId("agent_b", "default"))
```

**Important:** All message types that cross worker boundaries must be registered on every worker using their serializers:

```python
from autogen_core import try_get_known_serializers_for_type

for msg_type in [MyMessageA, MyMessageB, MyResponse]:
    for serializer in try_get_known_serializers_for_type(msg_type):
        worker.add_message_serializer(serializer)
```

**Note on nested dataclasses:** When a dataclass field contains another dataclass (e.g. `list[MyOtherDataclass]`), the inner type deserializes as a plain `dict` on the receiving worker. Either flatten your messages or access them as dicts on the receiving end.

---

### 11. Dynamic Agent Generation (this project)

This project extends the standard patterns with a meta-agent that manufactures new agent classes at runtime. The `CreatorAgent` receives a `SpecialistSpec` from the Director and uses Python's `type()` to build a new `ResearcherAgent` subclass — no hardcoded class definitions, no `exec()`.

```python
def _build_specialist_class(self, name, specialty, persona, focus_area):
    model_client = self._model_client
    tools = self._tool_factory()

    class DynamicResearcher(ResearcherAgent):
        def __init__(self) -> None:
            super().__init__(
                specialist_name=name,
                specialty=specialty,
                persona=persona,
                focus_area=focus_area,
                model_client=model_client,
                tools=tools,
            )

    DynamicResearcher.__name__ = name
    DynamicResearcher.__qualname__ = name
    return DynamicResearcher

# Register the new class on the live gRPC worker
await DynamicResearcher.register(
    self._worker,
    type_name,
    lambda cls=DynamicResearcher: cls(),
)
```

A Python script for each specialist is also written to `sandbox/` for inspection.

---

## Project Structure

```
autogen-research-swarm/
├── src/
│   └── research_swarm/
│       ├── config.py           # Pydantic-settings configuration
│       ├── messages.py         # @dataclass inter-agent message protocol
│       ├── schemas.py          # Pydantic schemas (SpecialistPlan, ResearchReport)
│       ├── agents/
│       │   ├── director.py     # Orchestrator — plans, coordinates, persists
│       │   ├── creator.py      # Agent factory — dynamically spawns researchers
│       │   ├── researcher.py   # Specialist template — wraps AssistantAgent
│       │   └── synthesizer.py  # Report synthesiser — structured LLM output
│       ├── tools/
│       │   └── search.py       # Web search (Serper + optional MCP)
│       ├── runtime/
│       │   └── setup.py        # gRPC host and worker bootstrap
│       ├── main.py             # CLI entry point
│       └── app.py              # Gradio UI
├── sandbox/                    # Auto-generated specialist scripts (git-ignored)
├── output/                     # Generated research reports (git-ignored)
├── pyproject.toml
├── .env.example
└── .gitignore
```

---

## Prerequisites

- Python 3.13+
- [UV](https://docs.astral.sh/uv/) package manager
- OpenAI API key
- *(Optional)* [Serper API key](https://serper.dev) for web search
- *(Optional)* Node.js for MCP tools (Linux / WSL recommended on Windows)

---

## Setup

```bash
# 1. Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone and install
git clone https://github.com/<your-username>/autogen-research-swarm.git
cd autogen-research-swarm
uv sync

# 3. Configure
cp .env.example .env
# Edit .env — add OPENAI_API_KEY and optionally SERPER_API_KEY
```

---

## Usage

### Gradio UI (recommended)

```bash
uv run research-swarm-ui
```

### CLI

```bash
# Medium depth (default)
uv run research-swarm "AI in healthcare"

# Deep research
uv run research-swarm "Quantum computing trends" --depth deep

# Shallow overview with verbose logging
uv run research-swarm "Electric vehicles 2025" --depth shallow --verbose
```

### Python API

```python
import asyncio
from research_swarm.main import run_research

result = asyncio.run(run_research("Future of remote work", depth="medium"))
print(f"Report: {result.report_path}")
```

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | OpenAI API key |
| `SERPER_API_KEY` | `""` | Serper web search key ([serper.dev](https://serper.dev)) |
| `DIRECTOR_MODEL` | `gpt-4o` | Model for Director (planning) |
| `RESEARCHER_MODEL` | `gpt-4o` | Model for individual researchers |
| `SYNTHESIZER_MODEL` | `gpt-4o` | Model for final synthesis |
| `MAX_SPECIALISTS` | `4` | Maximum specialist agents per run |
| `RESEARCH_DEPTH` | `medium` | Default: `shallow` / `medium` / `deep` |
| `USE_MCP` | `false` | Enable MCP fetch tools (Linux/WSL only) |
| `OUTPUT_DIR` | `output` | Directory for generated reports |

---

## License

MIT
