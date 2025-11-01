# Personal AI Agent

Local, evaluation-driven multi-agent “second brain” using Pydantic AI + RAG + basic Memory + OTEL.


Aim:

A multi-agent system that ingests data from various sources, stores information (notes, meeting transcriptions, your own cooking recipes or anything you want!) for semantic retrieval, and maintains persistent memory of conversations and user preferences. 
The system should demonstrate measurable improvement over basic chatbots through rigorous evaluation. Include at least three specialized agents that work together to research, synthesize information, and learn from interactions. Provide a simple interface for you to interact with your second brain and show clear evidence through your evaluation metrics if multi-agent architecture, RAG implementation, or memory systems provide concrete benefits over simpler approaches.

In Scope:
Use Pydantic AI 
Use Pydantic Evals & Eval Driven Development
Implement OTEL observability using OTEL Desktop/TUI
Implement RAG for Content (notes, meeting transcriptions etc.)
Implement basic Memory
Add Guardrail to remove PII in memory/message history.
Store data locally
Optional: Use MCP servers for some of the functionality.
Out of Scope
Large scale web scraping or document ingestion
Cloud hosting
Exposing anything to the internet
Really nice looking GUI
Complicated observability setup


## Features
- **Agents:** Researcher, Librarian (RAG), Synthesizer
- **RAG:** Chroma + SentenceTransformers (`all-MiniLM-L6-v2`)
- **Memory:** Local JSONL with PII scrubbing
- **Evaluations:** Pydantic Evals (baseline vs RAG vs multi-agent)
- **Observability:** OpenTelemetry (local OTLP)

## Quickstart

```bash
# 1) Create project env & install
uv python pin 3.13
uv sync

# 2) Put your content under:
#    data/raw/*.md|txt (notes, transcripts, recipes, etc.)


# 3) Build the vector index
uv run python app.py ingest 

# 4) evaluate the agents with :
#    evaluations/run_evals.py(cases)

GOOGLE_API_KEY="your-google-api-key" uv run python -m evaluations.run_evals2


# 5) Ask a question
uv run python app.py ask vijay "What is the annual equipment reimbursement limit?"

# 6) Check memory
uv run python app.py mem vijay
```

### Tracing 
colima start

docker compose up


-And http://localhost:16686/search