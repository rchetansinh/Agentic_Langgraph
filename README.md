# Agentic_Langgraph

A hands-on learning repository for building LLM agents with **LangGraph** and **LangChain**. It walks through a progression of topics, each in its own folder: a basic chatbot, tool use, ReAct agents, memory, streaming, human-in-the-loop, multi-agent systems, debugging with LangGraph Studio / LangSmith, and MCP (Model Context Protocol) servers and clients.

LLM calls go through [Groq](https://groq.com/) (via `init_chat_model`), web search uses [Tavily](https://tavily.com/), and tracing uses [LangSmith](https://smith.langchain.com/).

---

## Table of contents

1. [Project structure](#project-structure)
2. [Tech stack](#tech-stack)
3. [Prerequisites](#prerequisites)
4. [Setup](#setup)
5. [Environment variables](#environment-variables)
6. [Module walkthrough](#module-walkthrough)
   - [BasicChatbot](#1-basicchatbot)
   - [humaninloop](#2-humaninloop)
   - [Agents](#3-agents)
   - [Debuging](#4-debuging)
   - [MCP: mathserver, weather, client](#5-mcp-mathserverpy-weatherpy-clientpy)
7. [Running things](#running-things)
8. [Known issues / gotchas](#known-issues--gotchas)
9. [Troubleshooting](#troubleshooting)
10. [Git history](#git-history)

---

## Project structure

```
Agentic_Langgraph/
├── pyproject.toml            # Project metadata + dependencies (uv)
├── requirements.txt          # Minimal pip-style dependency list
├── uv.lock                   # Locked dependency versions
├── .python-version           # Python version pin (3.13)
├── .env                      # Local secrets (git-ignored, you create it)
├── .gitignore
└── src/agentic_langgraph/
    ├── __init__.py           # Package stub with a placeholder main()
    ├── BasicChatbot/
    │   └── BasicChatboat.ipynb   # Chatbot, tools, ReAct, memory, streaming
    ├── humaninloop/
    │   └── humanintheloop.ipynb  # interrupt() / Command(resume=...)
    ├── Agents/
    │   └── multiagent.ipynb      # Simple, supervisor, hierarchical multi-agent
    ├── Debuging/
    │   ├── agent.py              # Graph exposed to LangGraph Studio
    │   ├── langgraph.json        # LangGraph server config
    │   └── debuging.ipynb        # Tracing / debugging notebook
    ├── mathserver.py         # MCP server (stdio): add, multiple
    ├── weather.py            # MCP server (streamable-http): get_weather
    └── client.py             # MCP client + agent using both servers
```

> Folder names (`Debuging`, `humaninloop`, `BasicChatboat.ipynb`) are spelled as they exist on disk.

## Tech stack

| Area | Library |
|---|---|
| Orchestration | `langgraph`, `langgraph-cli[inmem]` |
| LLM framework | `langchain`, `langchain-community` |
| LLM provider | `langchain-groq` (Groq-hosted models) |
| Web search tool | `langchain-tavily` |
| MCP | `mcp`, `fastmcp`, `langchain-mcp-adapters` |
| Observability | `langsmith` |
| Config | `python-dotenv` |
| Notebooks | `ipykernel` |
| Tooling | `uv` (build backend `uv_build`) |

## Prerequisites

- **Python 3.13+** (`requires-python = ">=3.13"`)
- [**uv**](https://docs.astral.sh/uv/) (recommended) or `pip`
- API keys:
  - **Groq** – LLM inference (required for every example)
  - **Tavily** – web search (BasicChatbot, humaninloop, Agents)
  - **LangSmith** – tracing (optional, used in Debuging)

## Setup

### With uv (recommended)

```bash
git clone <repo-url>
cd Agentic_Langgraph
uv sync            # creates .venv and installs from uv.lock (including the dev group)
source .venv/bin/activate
```

> All runtime libraries live in the `dev` dependency group in `pyproject.toml`, not in `[project].dependencies`. `uv sync` includes dev groups by default.

### With pip

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install ipykernel python-dotenv langchain-mcp-adapters mcp fastmcp "langgraph-cli[inmem]"
```

`requirements.txt` only lists the core packages (`langgraph`, `langchain`, `langsmith`, `python-dotenv`, `langchain-groq`, `langchain_tavily`), so the extras above are needed for notebooks, MCP and LangGraph Studio.

### Notebook kernel

Select the `.venv` interpreter as the Jupyter/VS Code kernel so `ipykernel` and the dependencies resolve.

## Environment variables

Create a `.env` file in the **project root** (it is git-ignored — never commit it):

```env
# LLM (Groq)
GROQ_API_KEY=your_groq_key
MODEL_NAME=groq:llama-3.3-70b-versatile   # any model string accepted by init_chat_model
TEMPERATURE=0.7                           # optional, default 0.7
MAX_TOKENS=1000                           # optional, default 1000

# Web search (Tavily)
TAVILY_API_KEY=your_tavily_key

# Tracing (LangSmith) - used by Debuging
LANGCHAIN_API_KEY=your_langsmith_key
```

| Variable | Used by | Purpose |
|---|---|---|
| `GROQ_API_KEY` | all notebooks, `agent.py` | Authenticates to Groq |
| `MODEL_NAME` | all notebooks, `agent.py`, `client.py` | Model passed to `init_chat_model` (format `provider:model`, e.g. `groq:...`) |
| `TEMPERATURE` | notebooks, `agent.py` | Sampling temperature (default `0.7`) |
| `MAX_TOKENS` | notebooks, `agent.py` | Max output tokens (default `1000`) |
| `TAVILY_API_KEY` | BasicChatbot, humaninloop, Agents | Tavily search |
| `LANGCHAIN_API_KEY` | Debuging | Copied into `LANGSMITH_API_KEY` for tracing |

The code also sets these at runtime in the Debuging examples: `LANGSMITH_TRACING=true`, and `LANGSMITH_PROJECT` (`TestProject` in `agent.py`, `GraphTestProject` in the notebook).

An existing `.env` may also contain `GOOGLE_API_KEY`; it is not used by the current code.

---

## Module walkthrough

### 1. BasicChatbot
`src/agentic_langgraph/BasicChatbot/BasicChatboat.ipynb`

Builds up from the simplest graph to a full agent:

1. **Basic chatbot** – `State` is a `TypedDict` with `messages: Annotated[list, add_messages]`. The `add_messages` reducer *appends* rather than overwrites. One node (`llmchatbot`) calls the LLM: `START → llmchatbot → END`. Shows `invoke` and `stream`. Also lists available Groq models via the `groq` client.
2. **Chatbot with tools** – `TavilySearch` plus a custom `multipy(a, b)` function are bound with `llm.bind_tools(...)`. A `ToolNode` runs them and `tools_condition` routes to `tools` or `END`. In this version `tools → END`, so the tool result is not fed back to the LLM.
3. **ReAct architecture** – changes the edge to `tools → tool_calling_llm`, creating the reason/act loop so the model can use tool results and chain several tool calls (e.g. "latest AI news, then multiply 5 by 10").
4. **Memory** – compiles with `MemorySaver` as a checkpointer. Conversations are keyed by `config = {"configurable": {"thread_id": ...}}`, so the agent remembers earlier turns within a thread.
5. **Streaming** – `stream_mode="values"` (full state after each node), `stream_mode="updates"` (per-node deltas), and `astream_events(..., version="v2")` for token/event-level streaming.

### 2. humaninloop
`src/agentic_langgraph/humaninloop/humanintheloop.ipynb`

Demonstrates pausing a graph for human input:

- A `human_assistance` tool calls `interrupt({"query": query})`, which suspends the graph.
- The graph is compiled with `MemorySaver` (required so state persists across the pause).
- The first `graph.stream(...)` runs until the interrupt; resume with `graph.stream(Command(resume={"data": "..."}), config)` using the **same `thread_id`**. The resume payload becomes the tool's return value.
- Tools available to the model: `TavilySearch` and `human_assistance`.

### 3. Agents
`src/agentic_langgraph/Agents/multiagent.ipynb`

Three multi-agent patterns:

1. **Simple sequential** – `researcher` (LLM bound to a `search_web` Tavily tool) → `writer` (summarizer) → `END`. State extends `MessagesState` with `next_agent`. Also defines `write_summary` and an `execute_tools` helper.
2. **Supervisor architecture** – a `supervisor` node uses an LLM prompt (`ChatPromptTemplate`) to choose the next worker (`researcher`, `analyst`, `writer`, or `DONE`) based on whether `research_data`, `analysis`, and `final_report` already exist. Workers write into shared state (`research_data`, `analysis`, `final_report`) and hand control back to the supervisor. A `router` function maps `next_agent` to graph edges via `add_conditional_edges`. Example query: *"What are the benefits and risks of AI in healthcare?"*
3. **Hierarchical teams** – a CEO over a Research team (data + market researchers) and a Writing team (technical + summary writers); the last section of the notebook describes this structure.

### 4. Debuging
`src/agentic_langgraph/Debuging/`

- `agent.py` builds a tool-calling ReAct graph (`add` tool, `ToolNode`, `tools_condition`, loop back to the LLM) and exposes it as `tool_agent`. It enables LangSmith tracing (`LANGSMITH_TRACING=true`, project `TestProject`).
- `langgraph.json` registers the graph for the LangGraph server / Studio:
  ```json
  {
    "dependencies": ["."],
    "graphs": { "tool_agent": "./agent.py:tool_agent" },
    "env": "../.env"
  }
  ```
  Note `env` is relative to this folder (`../.env` → `src/agentic_langgraph/.env`). Either place a `.env` there or change the path to `../../../.env` to use the root one.
- `debuging.ipynb` is the same idea in notebook form, using a Pydantic `BaseModel` state and LangSmith project `GraphTestProject`.

Run the dev server (in-memory) from the `Debuging` folder:

```bash
cd src/agentic_langgraph/Debuging
langgraph dev
```

This opens LangGraph Studio where you can inspect runs, step through nodes and view traces. Local run state is stored in `.langgraph_api/`.

### 5. MCP: `mathserver.py`, `weather.py`, `client.py`
`src/agentic_langgraph/`

Shows the Model Context Protocol: tools served by separate processes and consumed by an agent.

- **`mathserver.py`** – `MCPServer("Math")` exposing `add(a, b)` and `multiple(a, b)`. Intended transport: **stdio** (spawned by the client as a subprocess).
- **`weather.py`** – `MCPServer("Weather")` exposing async `get_weather(location)`. Transport: **streamable-http**, served at `http://localhost:8000/mcp`. Start it separately.
- **`client.py`** – loads env, defines a config with both servers (`math` via `python mathserver.py`, `weather` via URL), lists their tools, creates an agent with `create_agent(model, tools)`, and asks:
  - "what is 3 plus 5 * 12 ?"
  - "what is weather in india ?"

Intended run order:

```bash
cd src/agentic_langgraph
python weather.py      # terminal 1: HTTP server on :8000
python client.py       # terminal 2: spawns mathserver.py over stdio and runs the agent
```

See [Known issues](#known-issues--gotchas) before running — the MCP files have a few bugs.

---

## Running things

| What | How |
|---|---|
| Any notebook | Open in VS Code / Jupyter with the `.venv` kernel and run cells top to bottom (needs `.env` populated) |
| LangGraph Studio | `cd src/agentic_langgraph/Debuging && langgraph dev` |
| Weather MCP server | `python src/agentic_langgraph/weather.py` |
| MCP client | `python src/agentic_langgraph/client.py` (after the fixes below) |
| Package stub | `uv run agentic-langgraph` prints a placeholder greeting |

## Known issues / gotchas

These are observations from reading the current code, not behaviour I have run:

1. **`client.py` imports `from langchain.mcp import MCPAdapter`**, which is not part of `langchain`. The installed package `langchain-mcp-adapters` provides `MultiServerMCPClient` (`from langchain_mcp_adapters.client import MultiServerMCPClient`), whose config also needs a `"transport"` key per server (`"stdio"` / `"streamable_http"`). The client will likely need rewriting to that API.
2. **`mathserver.py`**: `mcp.run(trasnport="stdio")` has a typo (`trasnport`) — should be `transport`. Also the tool is named `multiple` (probably meant `multiply`) and the docstring has typos.
3. **`weather.py`**: the return string is missing the `f` prefix, so it literally returns `It's always raining in {location}` instead of interpolating the location. It is also a hard-coded stub.
4. **Relative script path in `client.py`**: `"args": ["mathserver.py"]` only works if you run from `src/agentic_langgraph/`; use an absolute path otherwise.
5. **`langgraph.json` `env` path** (`../.env`) doesn't point at the root `.env`; see [Debuging](#4-debuging).
6. **Imports not in `pyproject.toml`**: the BasicChatbot notebook imports `groq` directly (installed transitively via `langchain-groq`). `multiagent.ipynb` imports `langgraph.prebuilt.create_react_agent`, which may be deprecated in recent LangGraph versions in favour of `langchain.agents.create_agent`.
7. **Committed artifacts**: `__pycache__/` and `Debuging/.langgraph_api/core.sqlite` are tracked in git; consider adding them to `.gitignore` and untracking them.
8. **Dependencies are in the `dev` group** rather than `[project].dependencies`, so `pip install .` will not install them.
9. **Tavily argument**: the BasicChatbot notebook calls `TavilySearch(max_result=2)`; the supported parameter is `max_results`.
10. **Minor notebook typos**: variable `momory` in the streaming section, and the `multiagent.ipynb` supervisor routing treats `not has_research` as a fallback that can override the LLM's decision.

## Troubleshooting

- **`ValueError`/`None` model name** – `MODEL_NAME` is unset; `init_chat_model(model=None)` fails. Set it in `.env`.
- **`TypeError: str expected, not NoneType` when setting `os.environ[...]`** – the key (`GROQ_API_KEY`, `LANGCHAIN_API_KEY`) is missing from `.env`.
- **Tavily errors** – ensure `TAVILY_API_KEY` is set and `langchain-tavily` is installed.
- **Graph doesn't remember earlier turns** – you need a checkpointer *and* the same `thread_id` in `config`.
- **Resume after `interrupt` does nothing** – use the same `thread_id` and pass `Command(resume=...)`.
- **`langgraph dev` can't find env vars** – fix the `env` path in `langgraph.json`.
- **Port 8000 busy** – change the port for the weather server or stop the process using it, and update the URL in `client.py`.

## Git history

```
a93315d mcp
7c682c7 streaming
5c0fdca first commit
```
