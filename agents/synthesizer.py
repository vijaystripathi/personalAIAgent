from pydantic_ai import Agent
from pathlib import Path

MODEL = "google-gla:gemini-2.5-flash"

def _load_instr() -> str:
    return Path("instructions/synthesizer.md").read_text(encoding="utf-8").strip()

def run(query: str, context_blocks: list[str]) -> str:
    ctx = "\n\n".join([f"- {c}" for c in context_blocks])
    agent = Agent(model=MODEL)
    prompt = f"{_load_instr()}\n\nCONTEXT:\n{ctx}\n\nQUESTION:\n{query}\nPlain text only."
    return agent.run_sync(prompt).output.strip()
