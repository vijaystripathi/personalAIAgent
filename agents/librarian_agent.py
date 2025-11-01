from pydantic_ai import Agent
from pathlib import Path
from .librarian import search

MODEL = "google-gla:gemini-2.5-flash"

def _load_instr() -> str:
    return Path("instructions/librarian.md").read_text(encoding="utf-8").strip()

def run(query: str, k: int = 4):

    try:
        hits = search(query, k=k) or []
        ctx = [h.get("document", "") for h in hits if h.get("document")]
        agent = Agent(model=MODEL)

        context_block = "\n---\n".join(ctx) if ctx else "(no relevant context found)"
        prompt = (
            f"{_load_instr()}\n\n"
            f"TOP CONTEXT:\n{context_block}\n\n"
            f"QUESTION:\n{query}\n"
            "Plain text only."
        )

        result = agent.run_sync(prompt)
        out = (result.output or "").strip()
        if not out:
            out = "I couldn't find enough grounded information in the indexed content."
        return out, ctx

    except Exception as e:
        # Ensure we never return None
        return f"RAG error while answering: {e}", []

# example inside agents/librarian_agent.py
# from opentelemetry import trace
# tracer = trace.get_tracer("second-brain")
#
# def run(query: str, k: int = 4) -> tuple[str, list[str]]:
#     with tracer.start_as_current_span("librarian.rag"):
#         hits = search(query, k=k)
#         # ... build context, call agent, etc.
