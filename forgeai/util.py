"""Small shared helpers: prompt loading, run folders, JSON/YAML writing."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from string import Template

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts"
RUNS_DIR = ROOT / "runs"


def load_prompt(name: str, **fields) -> str:
    """Fill a prompt template from prompts/. Missing fields raise KeyError (on purpose).

    utf-8-sig strips the byte-order mark Windows PowerShell adds to UTF-8 files.
    """
    text = (PROMPTS_DIR / name).read_text(encoding="utf-8-sig")
    return Template(text).substitute(**fields)


def make_run_dir(label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", label).strip("-") or "run"
    path = RUNS_DIR / f"{safe}-{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _default(obj):
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    return str(obj)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, BaseModel):
        text = data.model_dump_json(indent=2)
    else:
        text = json.dumps(data, indent=2, ensure_ascii=False, default=_default)
    path.write_text(text, encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


class _LiteralDumper(yaml.SafeDumper):
    """Write multi-line strings (system prompts) as readable YAML blocks."""


def _str_presenter(dumper, data):
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


_LiteralDumper.add_representer(str, _str_presenter)


def write_yaml(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, BaseModel):
        data = data.model_dump(mode="json")
    path.write_text(yaml.dump(data, Dumper=_LiteralDumper, sort_keys=False,
                              allow_unicode=True, width=100), encoding="utf-8")


def read_yaml(path: Path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
