# ForgeAI: the agent that builds agents

ForgeAI takes a one-paragraph brief and a folder of documents. It produces a working, tested agent and an honest quality report. It interviews the requester, checks that the documents can support what was asked, writes the agent definition, generates its own test set, judges the agent, fixes the failures it can diagnose and reports what still fails.

```
brief + docs
   │
   ▼
[1] intake ──► requirements.json  (≤5 clarifying questions, defaults recorded as assumptions)
   │
   ▼
[2] groundability guard ──► unsupported topics flagged and moved to "must refuse"
   │
   ▼
[3] generator ──► agent_v0.yaml   (prompt, retrieval config, tools, output contract)
   │
   ▼
[4] eval generator ──► eval_set.json  (≥20 cases from the documents, dev / held-out split)
   │
   ▼
[5] judge self-test ──► is the judge trustworthy on known answers?
   │
   ▼
[6] evaluate → classify failures → targeted fix → re-run  (max 3 iterations)
   │
   ▼
[7] report.md  +  agent_final.yaml  →  python -m forgeai chat <run>
```

## Results of the two demo runs

Both runs are committed in full under `runs/`. Open `report.md` in each folder for the complete, honest report.

| | Spares procurement (`runs/spares-20261126-205824`) | HR policy (`runs/hr-20261126-201052`) |
|---|---|---|
| Documents | catalogue CSV (33 parts) + 2 supplier terms PDFs | 3 policy PDFs |
| Tools attached | `csv_lookup`, `calculator` | none (no weather, no calculator) |
| Gaps flagged by the guard | none | salary slip breakdown, tax deductions (refused by the agent) |
| Eval cases (dev / held-out) | 22 (16 / 6) | 24 (17 / 7) |
| Held-out pass rate, baseline → final | 67% → **83%** (5/6) | 71% → **86%** (6/7) |
| Dev pass rate, final | 100% | 82% |
| Judge self-test on canaries | 92% | 100% |

**How to read these numbers.** The held-out cases were never shown to the optimizer, so they are the numbers to trust. They are also small (6 and 7 cases), and each report prints a 95% interval of roughly 45-97%. Dev at 100% on spares partly reflects the optimizer fitting the cases it was allowed to see.

**What still fails, and why:**
- **Spares, R03.** A generated "must refuse" question asks for a list of auxiliary-engine parts, and the catalogue can partly answer it. This is a flaw in the eval generator, not the agent.
- **HR, G01 and G04.** Two informal questions ("that annual COI form") were refused although the policy covered them.
- **HR, M01 and M03.** Two multi-document answers missed a detail. One of those required facts was not needed by the question.

**What went wrong during the runs, and how it was handled:**
- **The first judge failed correct answers.** It demanded facts the question already stated, treated pasted table rows as facts and did not match `500.00` with `500`. It was fixed, and both runs were re-judged from their saved answers (`python -m forgeai rescore <run>`). The originals are kept as `*.original` files.
- **The free-tier daily token quota ran out mid-run.** Two HR iterations were affected, and those versions are marked discarded instead of being scored as failures. New runs now stop cleanly on quota errors and resume from cache. Details are in `KNOWN_ISSUES.md`.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
copy .env.example .env            # then add your Groq key, or set FORGE_BACKEND=ollama
pytest -q                         # 50 tests, no model calls needed
```

Run the factory on a demo, unattended:

```bash
python -m forgeai run demos/hr --auto
python -m forgeai run demos/spares --auto
```

Run it on any brief and folder (this is what the review does):

```bash
python -m forgeai run --brief "I need an assistant that..." --docs path/to/folder --auto
```

Useful flags: `--approve` pauses after the guard so the requester can edit `requirements.json` (human checkpoint). `--budget-tokens 300000` stops optimizing once that many tokens are spent. `-v` prints every eval case.

Re-judge a finished run's saved answers with the current judge (no agent calls):

```bash
python -m forgeai rescore runs/spares-20261126-205824
```

Chat with the agent a run produced:

```bash
python -m forgeai chat runs/hr-20261126-201500 --trace
```

## What a run folder contains

| File | What it is |
|---|---|
| `requirements.intake.json` | Requirements exactly as the intake wrote them |
| `requirements.json` | After the guard: groundability verdicts, unsupported topics moved to must-refuse |
| `tool_decisions.json` | Every tool: proposed or not, attached or not, and why |
| `agent_v0.yaml` ... `agent_final.yaml` | Declarative agent definitions, one per iteration |
| `eval_set.json`, `eval_stats.json` | Generated test cases and how many candidates the checks rejected |
| `judge_selftest.json` | Judge accuracy on canary answers with known verdicts |
| `results_vN.json` | Per-case verdicts with traces (retrieved chunks, tool calls, citations) |
| `iterations.json`, `scorecard.json` | Change log and per-iteration scores |
| `report.md` | The honest report |

## Design decisions

**One gateway for every model call** (`forgeai/llm.py`). Calls are schema-constrained and validated with Pydantic. Invalid output is retried with the validation error fed back. A failure degrades one item, never the whole run. Responses are cached on disk, so re-runs are reproducible and stay inside free-tier rate limits.

**Models.** All are open-weight, and there are three roles:
- **Agent:** the produced agent runs on `gpt-oss-20b`, the small model under test.
- **Factory:** intake, the generator, eval generation and the critic run on `gpt-oss-120b`.
- **Judge:** the guard and the judge run on `qwen3.8-27b`.

On Groq's free tier, each model has its own daily token quota, so splitting the roles triples what one day can do. Agent and judge are always from different families, which controls self-preference bias. Setting `FORGE_BACKEND=ollama` runs everything locally instead.

**Retrieval** (`forgeai/retrieval.py`). The default is hybrid search: BM25 plus `bge-small` embeddings, merged with reciprocal rank fusion. These choices came from measurements:
- Dense retrieval did not place an exact part number like `ME-2679` in its top 3, so identifiers found in the query are pinned to the top.
- BM25Okapi returned nothing on small folders because its IDF goes negative, so ForgeAI uses BM25Plus.
- Bad files (scanned or corrupt PDFs, unsupported types) are listed in an inventory instead of crashing the run.

**Groundability guard** (`forgeai/guard.py`). For every requested topic, the judge model must quote one sentence from the retrieved text as evidence. Code then checks that the quote really exists. A verdict without a verifiable quote becomes "unsupported". Unsupported topics are refused by the generated agent. If nothing is supported, the factory stops instead of building an agent that would have to invent answers.

**Generator** (`forgeai/generator.py`). The LLM writes the role, the domain guidelines and the refusal message. Code owns the grounding rules, the topic lists and the final tool set. A tool is attached only if it cites a topic the guard confirmed and its hard precondition holds (no CSV means no `csv_lookup`). This is how the HR demo ends up with no tools even though the payroll request tempted the model toward a calculator.

**Tools** (`forgeai/tools/registry.py`): `csv_lookup`, `calculator` (a safe AST evaluator, no `eval`), `current_date` and `weather` (keyless open-meteo). Tools never raise: errors go back to the agent as text so it can retry.

**Eval generator** (`forgeai/evalgen.py`). Cases are generated from the documents and the generation prompts are in `prompts/evalgen_*.md`. Every case passes code checks before it is kept:
- Each key fact must appear in its source chunk.
- Questions must not copy the chunk.
- Near-duplicate questions are dropped.
- Rephrased questions must actually differ from the original.

There are five kinds of case: answerable, multi-document, ambiguous rephrasing, out-of-scope and questions on the guard's unsupported topics. A third of each kind is held out. The optimizer never sees the held-out cases, so they show whether a fix generalised.

**Judge** (`forgeai/judge.py`). Deterministic checks run first, the LLM second:
- **Numbers:** facts containing numbers are checked by code. Every number in an answer must exist in the excerpts, the tool results or the question.
- **Facts without numbers:** the LLM judges these, one binary verdict per fact. Fact order is shuffled.
- **Grounding:** the LLM lists unsupported claims, and only when the number check passed.
- **Bias defences:** answers are truncated before LLM judging, and there are no 1-10 scores and no pairwise comparisons. This covers verbosity and position bias.
- **Self-test:** the judge is tested on canaries before it is trusted (correct answer, wrong number, answer padded with filler, invented claim).

**Optimizer** (`forgeai/optimizer.py`). Every failure gets a category: retrieval miss, hallucination, wrong refusal (split into over- and under-refusal) or prompt defect. Each iteration fixes the two most frequent groups with one small change each, taken from an escalating ladder:
- **Retrieval miss:** raise `top_k`, then turn on query rewriting, then use smaller chunks.
- **Hallucination:** a strict-numbers rule plus temperature 0, then a rule written by the critic.
- **Refusal and prompt problems:** a critic-written rule. Rules containing numbers are rejected, so the critic cannot memorise test answers.

A change that does not raise the dev score is reverted. Every change is logged with its targets and before/after scores.

## Demo data

`scripts/synth_demos.py` generates both demo sets from prompts in `prompts/synthesis/`. Each document is checked for the numbers of the facts it must contain and regenerated if any are missing. The CSV uses a fixed seed.
- **HR (shore staff):** three policy PDFs. The brief also asks for payroll help, which no document covers. That gap is deliberate, and the guard flags it.
- **Spares (procurement):** a 33-part catalogue CSV plus two supplier terms PDFs. Questions that combine a part's supplier with that supplier's terms test multi-document answers and the calculator.

## Known issues

See `KNOWN_ISSUES.md`. Every run's `report.md` also ends with the limits of that evaluation.
