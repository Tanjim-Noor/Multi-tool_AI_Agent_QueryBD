# 🇧🇩 Multi-Tool AI Agent for Bangladesh

An intelligent AI Agent built with **LangChain** and **Google Gemini** that can answer data-specific queries from three Bangladesh datasets and perform web searches for general knowledge.

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────┐
│     Main AI Agent           │
│  (Google Gemini + LangChain)│
│                             │
│  Routes queries to the      │
│  appropriate tool based     │
│  on content analysis        │
└──────┬──────┬──────┬──────┬─┘
       │      │      │      │
       ▼      ▼      ▼      ▼
┌──────┐ ┌────┐ ┌────┐ ┌──────┐
│Insti-│ │Hos-│ │Rest│ │ Web  │
│tution│ │pita│ │aura│ │Search│
│  DB  │ │l DB│ │nt  │ │(DDG) │
│ Tool │ │Tool│ │DB  │ │ Tool │
│      │ │    │ │Tool│ │      │
└──┬───┘ └─┬──┘ └─┬──┘ └──┬───┘
   │       │      │       │
   ▼       ▼      ▼       ▼
┌──────┐ ┌────┐ ┌────┐  DuckDuckGo
│.db   │ │.db │ │.db │   API
│SQLite│ │SQL │ │SQL │
│      │ │ite │ │ite │
└──────┘ └────┘ └────┘
```

## Features

- **Institutions DB Tool** — Query 34,901 educational & government institutions
- **Hospitals DB Tool** — Query 38,886 hospitals & health facilities
- **Restaurants DB Tool** — Query 12,703 restaurants with ratings & locations
- **Web Search Tool** — Free DuckDuckGo search for general knowledge
- **Smart Routing** — Agent automatically routes queries to the right tool
- **Dual Interface** — CLI terminal chat + Streamlit web app

## Datasets

| Dataset | Source | Rows | Description |
|---------|--------|------|-------------|
| Institutions | [HuggingFace](https://huggingface.co/datasets/Mahadih534/Institutional-Information-of-Bangladesh) | 34,901 | Universities, colleges, schools, madrasas |
| Hospitals | [HuggingFace](https://huggingface.co/datasets/Mahadih534/all-bangladeshi-hospitals) | 38,886 | All hospitals & health facilities |
| Restaurants | [HuggingFace](https://huggingface.co/datasets/Mahadih534/Bangladeshi-Restaurant-Data) | 12,703 | Restaurant ratings, locations, reviews |

## Tech Stack

- **LLM**: Google Gemini (gemini-2.5-flash-lite)
- **Framework**: LangChain (latest)
- **Database**: SQLite (3 separate databases)
- **Web Search**: DuckDuckGo (free, no API key)
- **UI**: Streamlit + CLI
- **Data Source**: HuggingFace Datasets

## Setup

### 1. Clone & Navigate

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

### 4. Configure API Key

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your Google API key
# Get one free at: https://aistudio.google.com/apikey
```

Your `.env` file should look like:
```
GOOGLE_API_KEY=your_actual_api_key_here
```

### 5. Setup Databases

Download the HuggingFace datasets and create SQLite databases:

```bash
python -m src.db_setup
```

This will:
- Download all 3 datasets from HuggingFace
- Clean column names (snake_case)
- Create `data/institutions.db`, `data/hospitals.db`, `data/restaurants.db`

## Usage

### CLI Interface

```bash
python app_cli.py
```

Interactive terminal chat with colored output. Type your questions and get answers.

### Streamlit Web App

```bash
streamlit run app_streamlit.py
```

Opens a web-based chat interface with:
- Chat history
- Example query buttons in sidebar
- Clean, modern UI

## Example Queries

| Query | Tool Used | Expected Result |
|-------|-----------|----------------|
| "List top 10 hospitals in Dhaka with bed capacity." | Hospitals DB | Hospital names + details |
| "Which universities in Bangladesh offer medical degrees?" | Institutions DB | List of medical institutions |
| "Find restaurants in Chattogram serving biryani." | Restaurants DB | Restaurant names + addresses |
| "What is the healthcare policy of Bangladesh?" | Web Search | Web-sourced information |
| "How many government institutions are in Rajshahi?" | Institutions DB | Count of institutions |

## Project Structure

```
Multi-tool_AI_Agent_QueryBD/
├── data/                          # SQLite databases (generated)
│   ├── institutions.db
│   ├── hospitals.db
│   └── restaurants.db
├── src/
│   ├── __init__.py
│   ├── config.py                  # Configuration & environment
│   ├── db_setup.py                # Dataset download & DB creation
│   ├── agent.py                   # Main agent builder
│   └── tools/
│       ├── __init__.py
│       ├── institutions_tool.py   # Institutions DB query tool
│       ├── hospitals_tool.py      # Hospitals DB query tool
│       ├── restaurants_tool.py    # Restaurants DB query tool
│       └── web_search_tool.py     # DuckDuckGo web search tool
├── app_cli.py                     # CLI interactive chat
├── app_streamlit.py               # Streamlit web chat
├── requirements.txt               # Python dependencies (latest)
├── .env.example                   # API key template
├── .gitignore
└── README.md
```

## How It Works

1. **User asks a question** via CLI or Streamlit interface
2. **Main Agent** (powered by Gemini) analyzes the query
3. **Routes to the appropriate tool**:
   - Data/statistics queries → Relevant DB tool (Institutions/Hospitals/Restaurants)
   - General knowledge → DuckDuckGo Web Search
4. **DB Tools** use a SQL sub-agent to:
   - Inspect the database schema
   - Generate SQL queries
   - Execute and format results
5. **Agent returns** a natural language response to the user
