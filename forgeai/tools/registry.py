"""Tool registry: the four tools the factory can attach to an agent.

Each tool declares the capability it serves and a precondition on the
document folder. The generator may only attach a tool when a supported topic
needs it AND its precondition holds (e.g. no CSV in the folder = no csv_lookup).
Tools never raise: bad arguments come back as an "error: ..." string so the
agent can correct itself on the next step.
"""
from __future__ import annotations

import ast
import json
import operator
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable

import pandas as pd

MAX_ROWS = 10


@dataclass
class Tool:
    name: str
    capability: str           # key in schemas.Capabilities
    description: str
    parameters: dict[str, str]
    run: Callable[[dict[str, Any], dict[str, Any]], str]   # (args, runtime config) -> text

    def describe(self, config: dict[str, Any] | None = None) -> str:
        text = f"- {self.name}: {self.description}\n  args: {json.dumps(self.parameters)}"
        if self.name == "csv_lookup" and config:
            cols = "; ".join(f"{f}: {', '.join(c)}" for f, c in config.get("columns", {}).items())
            text += f"\n  files and columns: {cols}"
        return text


# ---------------- csv_lookup ----------------

def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding_errors="ignore")


def csv_lookup(args: dict[str, Any], config: dict[str, Any]) -> str:
    docs_dir = Path(config.get("docs_dir", "."))
    files = list(config.get("columns", {}).keys())
    if not files:
        return "error: no CSV files available"
    file = args.get("file") or files[0]
    if file not in files:
        return f"error: unknown file '{file}'. Available: {files}"
    df = _load_csv(docs_dir / file)
    filters = args.get("filters") or {}
    query = str(args.get("query") or "").strip()
    if not isinstance(filters, dict):
        return "error: 'filters' must be an object like {\"column\": \"value\"}"
    if not filters and not query:
        return "error: give 'filters' (column -> value) or a 'query' text"

    lower_cols = {c.lower(): c for c in df.columns}
    mask = pd.Series(True, index=df.index)
    for col, val in filters.items():
        real = lower_cols.get(str(col).lower())
        if real is None:
            return f"error: unknown column '{col}'. Columns: {list(df.columns)}"
        cell = df[real].str.strip().str.lower()
        target = str(val).strip().lower()
        exact = cell == target
        mask &= exact if exact.any() else cell.str.contains(re.escape(target), na=False)
    if query:
        row_text = df.apply(lambda r: " ".join(r.values).lower(), axis=1)
        for token in re.findall(r"[a-z0-9-]+", query.lower()):
            mask &= row_text.str.contains(re.escape(token), na=False)

    hits = df[mask]
    if hits.empty:
        return "no matching rows"
    lines = []
    for idx, row in hits.head(MAX_ROWS).iterrows():
        fields = " | ".join(f"{c}: {v}" for c, v in row.items() if str(v).strip())
        lines.append(f"[{file}#r{int(idx) + 1}] {fields}")
    more = f"\n({len(hits) - MAX_ROWS} more rows not shown)" if len(hits) > MAX_ROWS else ""
    return "\n".join(lines) + more


# ---------------- calculator ----------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and not node.keywords):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(args: dict[str, Any], config: dict[str, Any]) -> str:
    expr = str(args.get("expression", "")).replace(",", "").replace("%", "/100")
    if not expr.strip():
        return "error: give an 'expression', e.g. \"12 * 615.09 * 0.95\""
    if len(expr) > 300:
        return "error: expression too long"
    try:
        value = _eval(ast.parse(expr, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError) as exc:
        return f"error: {exc}"
    value = round(value, 4)
    return f"{expr} = {int(value) if float(value).is_integer() else value}"


# ---------------- current_date ----------------

def current_date(args: dict[str, Any], config: dict[str, Any]) -> str:
    today = config.get("today") or date.today().isoformat()
    d = date.fromisoformat(today)
    return f"Today is {d.strftime('%A')}, {d.isoformat()}"


# ---------------- weather (keyless open-meteo) ----------------

def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=8) as resp:  # noqa: S310 (fixed https hosts)
        return json.loads(resp.read().decode("utf-8"))


def weather(args: dict[str, Any], config: dict[str, Any]) -> str:
    city = str(args.get("city", "")).strip()
    if not city:
        return "error: give a 'city'"
    try:
        geo = _get_json("https://geocoding-api.open-meteo.com/v1/search?count=1&name="
                        + urllib.parse.quote(city))
        if not geo.get("results"):
            return f"no location found for '{city}'"
        place = geo["results"][0]
        data = _get_json("https://api.open-meteo.com/v1/forecast?current_weather=true"
                         f"&latitude={place['latitude']}&longitude={place['longitude']}")
        cw = data["current_weather"]
        return (f"{place['name']}, {place.get('country', '')}: {cw['temperature']} C, "
                f"wind {cw['windspeed']} km/h (open-meteo, {cw['time']})")
    except Exception as exc:  # network down, API change: report, never crash
        return f"error: weather service unavailable ({type(exc).__name__})"


REGISTRY: dict[str, Tool] = {
    "csv_lookup": Tool(
        "csv_lookup", "structured_lookup",
        "Find exact rows in a CSV table. Use 'filters' for exact column matches "
        "(e.g. part number) or 'query' for words that must all appear in the row.",
        {"file": "CSV file name (optional if only one)",
         "filters": "object: column -> value", "query": "text (optional)"},
        csv_lookup),
    "calculator": Tool(
        "calculator", "arithmetic",
        "Evaluate an arithmetic expression exactly (+ - * / ** parentheses, round, min, max). "
        "Use it for totals, discounts and surcharges instead of mental arithmetic.",
        {"expression": "e.g. \"10 * 615.09 * (1 - 0.05)\""},
        calculator),
    "current_date": Tool(
        "current_date", "current_date",
        "Return today's date and weekday.", {}, current_date),
    "weather": Tool(
        "weather", "live_external_data",
        "Current weather for a city from the open-meteo public API.",
        {"city": "city name"}, weather),
}


def precondition(name: str, inventory: list[dict]) -> tuple[bool, str]:
    """Hard evidence a tool needs before it may be attached."""
    if name == "csv_lookup":
        csvs = [d["source"] for d in inventory if d.get("kind") == "csv" and d.get("status") == "ok"]
        return (bool(csvs), "CSV files present: " + ", ".join(csvs) if csvs
                else "no readable CSV file in the document folder")
    return True, "no document precondition"


def run_tool(name: str, args: dict[str, Any], config: dict[str, Any]) -> tuple[str, bool]:
    tool = REGISTRY.get(name)
    if tool is None:
        return f"error: unknown tool '{name}'", False
    try:
        result = tool.run(args or {}, config or {})
    except Exception as exc:  # a tool bug must not kill the agent
        result = f"error: {type(exc).__name__}: {exc}"
    return result, not result.startswith("error")
