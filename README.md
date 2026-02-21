# 🇧🇩 Multi-Tool AI Agent for Bangladesh

An intelligent AI Agent built with **LangChain** that answers data-specific queries from three Bangladesh datasets and performs web searches for general knowledge. Supports two interchangeable LLM backends — **Google Gemini** (cloud) and **Ollama** (fully local, no API key required).

## Architecture

```
User Query
    │
    ▼
┌──────────────────────────────────────┐
│           Main AI Agent              │
│  LLM: Google Gemini  OR  Ollama      │
│       (switchable at runtime)        │
│                                      │
│  Mandatory tool-use routing:         │
│  · DB query    → DB tool             │
│  · General Q   → Web Search          │
└──────┬──────┬──────┬──────┬──────────┘
       │      │      │      │
       ▼      ▼      ▼      ▼
  📚 Insti  🏥 Hosp  🍽️ Rest  🌐 Web
  tutions  ital    aurant   Search
   DB Tool  DB Tool DB Tool  (DDG)
       │      │      │      │
       ▼      ▼      ▼      ▼
  SQLite  SQLite  SQLite  DuckDuckGo
  34,901  38,886  12,703   (free)
   rows    rows    rows
```

## Features

- 📚 **Institutions DB Tool** — Query 34,901 educational & government institutions
- 🏥 **Hospitals DB Tool** — Query 38,886 hospitals & health facilities
- 🍽️ **Restaurants DB Tool** — Query 12,703 restaurants with ratings & locations
- 🌐 **Web Search Tool** — Free DuckDuckGo search, no API key needed
- 🔀 **Smart Routing** — Mandatory system-prompt rules force the agent to always call a tool (never answers from memory)
- 👁️ **Live Tool Visibility** — Both CLI and Streamlit show which tool is being called and what query was sent, in real time
- ☁️🦙 **Dual LLM Provider** — Switch between Google Gemini and local Ollama models from the Streamlit sidebar or via `.env`
- 🖥️ **Dual Interface** — Interactive CLI with ANSI colors + Streamlit web app

## Datasets

| Dataset | Source | Rows | Description |
|---------|--------|------|-------------|
| Institutions | [HuggingFace](https://huggingface.co/datasets/Mahadih534/Institutional-Information-of-Bangladesh) | 34,901 | Universities, colleges, schools, madrasas |
| Hospitals | [HuggingFace](https://huggingface.co/datasets/Mahadih534/all-bangladeshi-hospitals) | 38,886 | All hospitals & health facilities |
| Restaurants | [HuggingFace](https://huggingface.co/datasets/Mahadih534/Bangladeshi-Restaurant-Data) | 12,703 | Restaurant ratings, locations, reviews |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM (cloud) | Google Gemini `gemini-2.5-flash-lite` via `langchain-google-genai` |
| LLM (local) | Ollama `gemma3:4b` (default) via `langchain-ollama` |
| Agent framework | LangChain `create_agent` + LangGraph |
| Streaming | `agent.stream(stream_mode="updates")` for step-by-step tool tracking |
| Databases | SQLite — 3 separate `.db` files |
| SQL tooling | `SQLDatabase` + `SQLDatabaseToolkit` (LangChain Community) |
| Web search | DuckDuckGo (`ddgs` package) — free, no key |
| Web UI | Streamlit with `st.status()` live tool tracking |
| Data source | HuggingFace `datasets` library |

## Setup

### 1. Navigate to Project

```bash
cd Multi-tool_AI_Agent_QueryBD
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` based on which LLM provider you want to use:

#### Option A — Google Gemini (cloud)

```dotenv
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_actual_api_key_here
```

Get a free key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

#### Option B — Ollama (local, no API key)

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=gemma3:4b
OLLAMA_BASE_URL=http://localhost:11434
```

Then pull the model and start the server:

```bash
ollama pull gemma3:4b
ollama serve          # usually auto-starts; skip if already running
```

Any model that supports tool calling works (e.g. `llama3.2:3b`, `qwen2.5:7b`).

### 5. Setup Databases

```bash
python -m src.db_setup
```

Downloads all 3 HuggingFace datasets → cleans column names → creates SQLite files in `data/`.

## Usage

### Streamlit Web App

```bash
streamlit run app_streamlit.py
```

- **Provider switcher** in the sidebar — toggle between ☁️ Gemini and 🦙 Ollama at any time; the agent reinitializes automatically
- **Live tool tracking** — a collapsible `st.status` block shows which tool was called and the query sent to it, then collapses to `✅ Done — used: <tool name>` when complete
- **Example query buttons** in sidebar for quick testing
- **Chat history** with tool call badges on past messages

### CLI Interface

```bash
python app_cli.py
```

- Fully colored ANSI terminal output
- Shows live tool routing: `→ Tool: 🏥 Hospitals DB  query: "top 10 hospitals in Dhaka"`
- Type `quit` or `exit` to stop

## Example Queries

| Query | Tool Called | What You Get |
|-------|-------------|-------------|
| `List top 10 hospitals in Dhaka.` | 🏥 Hospitals DB | Hospital names, types, locations |
| `Which universities offer medical degrees?` | 📚 Institutions DB | Filtered list from 34,901 institutions |
| `Find restaurants in Chattogram serving biryani.` | 🍽️ Restaurants DB | Names, ratings, addresses |
| `What is the healthcare policy of Bangladesh?` | 🌐 Web Search | Live DuckDuckGo results |
| `How many government institutions are in Rajshahi?` | 📚 Institutions DB | Aggregated count |

## Project Structure

```
Multi-tool_AI_Agent_QueryBD/
├── data/                          # SQLite databases (auto-generated)
│   ├── institutions.db            # 34,901 rows, 23 columns
│   ├── hospitals.db               # 38,886 rows, 13 columns
│   └── restaurants.db             # 12,703 rows, 8 columns
├── src/
│   ├── __init__.py
│   ├── config.py                  # All settings — paths, model names, env vars
│   ├── db_setup.py                # HuggingFace download → SQLite creation
│   ├── agent.py                   # Agent builder (_build_llm + get_agent)
│   └── tools/
│       ├── __init__.py
│       ├── institutions_tool.py   # @tool query_institutions
│       ├── hospitals_tool.py      # @tool query_hospitals
│       ├── restaurants_tool.py    # @tool query_restaurants
│       └── web_search_tool.py     # @tool web_search (DuckDuckGo)
├── app_cli.py                     # CLI chat with ANSI tool tracking
├── app_streamlit.py               # Streamlit chat with live tool status
├── requirements.txt               # Python dependencies (no version pins)
├── .env.example                   # All env var templates
├── .gitignore
└── README.md
```

## Configuration Reference

All settings live in `src/config.py` and can be overridden via `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `gemini` | Active provider: `"gemini"` or `"ollama"` |
| `GOOGLE_API_KEY` | _(none)_ | Required only when `LLM_PROVIDER=gemini` |
| `OLLAMA_MODEL` | `gemma3:4b` | Ollama model tag to use |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |

The Streamlit sidebar can override `LLM_PROVIDER` and `OLLAMA_MODEL` at runtime without editing `.env`.

## How It Works

1. **User asks a question** via CLI or Streamlit
2. **Main Agent** receives the query and the system prompt, which contains mandatory routing rules — the LLM *must* call a tool for every message and cannot answer from its own training data
3. **Routes to the correct tool** based on content:
   - Count / list / filter from a dataset → corresponding DB tool
   - Policy, explanation, general knowledge → DuckDuckGo web search
4. **DB Tools** each run an internal SQL sub-agent that inspects the schema, writes a SQL query, executes it, and returns formatted results
5. **Streaming** via `stream_mode="updates"` exposes every intermediate step so both interfaces can display tool calls live as they happen
6. **Agent returns** a natural language response synthesized from the tool output
