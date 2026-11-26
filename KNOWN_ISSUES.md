# Known issues

Found during development. Each one lists the impact and what was done about it.

## Intake
- **Capability flags are unstable between runs.** The HR brief gave `arithmetic=False` on one run and `True` on the next, because the unsupported payroll topic leaked in. Tool selection therefore ignores these flags and uses guard-confirmed topics plus hard evidence (see `generator.py`).
- **Topic merging can drop document topics.** In one HR run, the conduct topics (gifts, conflict of interest, harassment, compliance training) were merged away. Impact is limited, because eval cases are generated from document chunks, not from the topic list. `--approve` lets the requester add them back.
- **Defaults can be dangerous in `--auto` mode.** A clarifying question's default answer can invite ungrounded answers (e.g. "general tax guidelines"). The guard checks coverage regardless of the clarifications, so the payroll gap is still flagged. Defaults also leak into the free-text `scope`, so the generator does not use `scope`.

## Evaluation
- **Judge defects found on the first real runs, now fixed.** In the spares run, most "failures" were correct answers failed by the judge, not by the agent:
  - Key facts that only repeated the question ("compatible_with: Main engine 6S60") were required in the answer.
  - Whole CSV rows were pasted in as a single "fact".
  - A sentence wrapping a shorter fact counted as a second fact.
  - `500.00` did not match `500`.
  - 2 of 3 facts fell below a 0.67 threshold (2/3 = 0.667).

  Fixes: facts are filtered by `judge.effective_facts`, numbers are normalised, emails and part codes are matched exactly, and the threshold is 0.66. `python -m forgeai rescore <run>` re-judged both demo runs from their saved answers without new agent calls; the originals are kept as `*.original` files. The optimizer's keep/revert decisions in those runs were made with the old judge.
- **The quota corrupted an evaluation.** In the HR run, v2 (9 of 24 cases) and v3 (all cases) failed on the provider's daily quota and were scored as agent failures. The rescore marks both versions as discarded; new runs stop cleanly instead.
- **A generated refusal case can be answerable.** In the spares run, R03 ("list auxiliary engine parts that are not main engine parts") was generated as out-of-scope, but the catalogue can partly answer it.
- **Small eval set.** About 25 cases, a third held out. The report prints a 95% interval for the held-out rate, which is wide.
- **Wording-only facts depend on the LLM judge.** Facts with numbers are checked by code; the rest rely on the judge, whose canary accuracy is in the report.
- **Out-of-scope questions come from the refuse list.** They test the refusals the factory knew about, not every way a user could go off-topic.
- **Retrieval-miss detection is strict.** A fact counts as reached only if its numbers, or text closely matching it, appear in the excerpts or tool results. A correct answer built from a differently worded passage may be classified as a retrieval miss.

## Cost
- **Free-tier daily quota.** Groq's free tier allows 200k tokens per day per model. The first full HR run used almost all of it for `gpt-oss-20b`, and the last iteration was scored 0% because every call failed. Fixed:
  - Quota errors now stop the run cleanly (`ProviderLimitError`) and are never scored as agent failures.
  - A candidate is evaluated on dev first and stopped as soon as it cannot beat the current best.
  - Held-out cases run only for kept versions.
  - Tool-step prompts carry shortened excerpts.
- **Re-runs resume.** Every response is cached, so re-running the same command after the quota resets replays the finished calls instantly and continues. `--budget-tokens` caps optimization spend.

## Demo data
- **The synthesis check is partial.** It verifies that each fact's numbers appear in the document, not that they appear in the right sentence or that no extra numbers were invented.
