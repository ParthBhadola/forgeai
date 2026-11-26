"""Small shared helpers: prompt loading, run folders, JSON writing."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from string import Template

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts"
RUNS_DIR = ROOT / "runs"


def load_prompt(name: str, **fields) -> str:
    """Fill a prompt template from prompts/. Missing fields raise KeyError (on purpose)."""
    text = (PROMPTS_DIR / name).read_text(encoding="utf-8")
    return Template(text).substitute(**fields)


def make_run_dir(label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RUNS_DIR / f"{label}-{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _default(obj):
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    return str(obj)


def write_json(path: Path, data) -> None:
    if isinstance(data, BaseModel):
        text = data.model_dump_json(indent=2)
    else:
        text = json.dumps(data, indent=2, ensure_ascii=False, default=_default)
    path.write_text(text, encoding="utf-8")