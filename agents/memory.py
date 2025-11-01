from __future__ import annotations
from pathlib import Path
import json
from typing import Dict, Any
from .safety import scrub_pii

MEM_DIR = Path("data/memory")
MEM_DIR.mkdir(parents=True, exist_ok=True)

def remember(user_id: str, item: Dict[str, Any]) -> None:
    """Append JSONL memory after PII scrub."""
    item = {**item, "text": scrub_pii(item.get("text",""))}
    f = MEM_DIR / f"{user_id}.jsonl"
    with f.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(item, ensure_ascii=False) + "\n")

def recall(user_id: str, limit: int = 20) -> list[Dict[str,Any]]:
    f = MEM_DIR / f"{user_id}.jsonl"
    if not f.exists():
        return []

    results = []
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"⚠️ Skipping malformed line: {e}")
            continue

    return results[-limit:]
