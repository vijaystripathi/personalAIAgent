from pydantic_ai import Agent
from pathlib import Path

MODEL = "google-gla:gemini-2.5-flash"

def _load_instr() -> str:
    return Path("instructions/researcher.md").read_text(encoding="utf-8").strip()

def run(query: str) -> str:
    agent = Agent(model=MODEL)
    user_prompt = f"{_load_instr()}\n\nTASK:\n{query}\nReturn plain text."
    return agent.run_sync(user_prompt).output.strip()
