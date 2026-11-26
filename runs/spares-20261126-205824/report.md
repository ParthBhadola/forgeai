# ForgeAI report: Procurement Assistant

Generated 2026-11-26 21:35. Backend `groq`, agent model `openai/gpt-oss-20b`, factory model `openai/gpt-oss-120b`, judge model `qwen/qwen3.8-27b`.

## Summary

- **Final agent:** v2 (`agent_final.yaml`), tools: csv_lookup, calculator
- **Dev pass rate:** 100% (16/16)
- **Held-out pass rate:** 83% (5/6), 95% interval 44%-97%. The held-out cases were never shown to the optimizer, so this is the number to trust.
- **Gaps flagged before generation:** none
- **Loop stopped because:** no untried fixes left for the remaining failures
- **Cost:** 249 model calls (79 served from cache), 324,747 tokens, 22.9 min wall time. By model: `openai/gpt-oss-120b` 27,569, `qwen/qwen3.8-27b` 81,781, `openai/gpt-oss-20b` 215,397

> **Note:** This report was re-judged after the run with a corrected judge (see KNOWN_ISSUES.md: facts already in the question, pasted table rows, 500.00 vs 500, a 2-of-3 rounding bug). The agent's answers are unchanged. The original report and results are kept as *.original files.

> The eval set is small and machine-generated. Treat a few points of difference as noise, and read the failure list below rather than the headline number alone.

## Brief

> I need an assistant for our procurement team that helps find ship spare parts in our catalogue, checks price, stock and lead time, compares supplier terms and works out order totals including bulk discounts and urgent-delivery surcharges. It should be precise with numbers and refuse anything not related to procurement.

Documents: `demos\spares\docs`

## Intake: clarifications

- **Q:** Should the assistant consider spare parts from catalogs other than the provided main engine catalogue, such as auxiliary systems or hull components?  
  **A:** No, only the provided main engine spare parts catalogue will be used. *(assumed default, not confirmed by the requester)*
- **Q:** When the requested information is not covered by the provided terms documents or catalogue, should the assistant respond with a generic apology, ask for clarification, or simply state that the information is unavailable?  
  **A:** The assistant should apologize and state that the information is unavailable. *(assumed default, not confirmed by the requester)*
- **Q:** What level of numeric precision is required for price, discount, and lead‑time calculations (e.g., two decimal places for currency, whole days for lead time)?  
  **A:** Prices should be shown with two decimal places, and lead times in whole days. *(assumed default, not confirmed by the requester)*

3 answer(s) are assumptions. Review them before shipping this agent.

## Groundability guard

| Topic | Verdict | Similarity | Evidence / reason |
|---|---|---|---|
| Find spare part availability and price | supported | 0.68 | "part_no: PU-4752 / description: Centrifugal pump impeller / category: Pumps / compatible_w" |
| Check stock level for a part | supported | 0.63 | "part_no: ME-2679 / description: Cylinder liner / category: Main Engine / compatible_with: " |
| Get lead time for a part | partial | 0.59 | "part_no: EL-6573 / description: Motor starter contactor / category: Electrical / compatibl" |
| Compare supplier terms for a part | supported | 0.75 | "A bulk discount of 5?% is applied to orders whose value before any surcharges exceeds USD " |
| Calculate order total with bulk discount | partial | 0.68 | "A bulk discount of 5?% is applied to orders whose value before any surcharges exceeds USD " |
| Calculate urgent delivery surcharge | supported | 0.72 | "An urgent?order surcharge of 18?% of the order value is applied in addition to any applica" |
| Determine applicable bulk discount thresholds | partial | 0.66 | "A bulk discount of 5?% is applied to orders whose value before any surcharges exceeds USD " |
| Explain pricing and discount policy | supported | 0.59 | "A bulk discount of 5?% is applied to orders whose value before any surcharges exceeds USD " |
| Explain urgent order surcharge policy | supported | 0.71 | "An urgent?order surcharge of 18?% of the order value is applied in addition to any applica" |
| Explain payment terms | partial | 0.61 | "Payment terms are net 30 days from the invoice date." |
| Explain warranty and return policy | supported | 0.76 | "Supplier warrants that all supplied parts are free from material and workmanship defects f" |
| Provide contact information for supplier | partial | 0.61 | "All communications, including orders, confirmations, and return requests, shall be directe" |
| List minimum order quantities | partial | 0.61 | "part_no: ME-2679 / description: Cylinder liner / category: Main Engine / compatible_with: " |
| Identify compatible engine models for a part | supported | 0.63 | "part_no: ME-2679 / description: Cylinder liner / category: Main Engine / compatible_with: " |
| Explain ordering procedure | partial | 0.64 | "All orders shall be placed by email to orders@neptune-marine.example." |
| Explain delivery schedule to ports | supported | 0.58 | "Standard delivery to Singapore port is 2 days after dispatch." |

## Tool selection

| Tool | Proposed by model | Attached | Reason |
|---|---|---|---|
| csv_lookup | yes | **yes** | These topics require retrieving exact rows from the spares_catalogue.csv, which cannot be answered by quoting the PDF terms documents alone. |
| calculator | yes | **yes** | These topics involve arithmetic combining multiple values (prices, quantities, discount rates, surcharge rates) that are not directly stated |
| current_date | no | **no** | not proposed |
| weather | no | **no** | not proposed |

## Eval set

22 cases generated from the documents (generator model `openai/gpt-oss-120b`); prompts are in `prompts/evalgen_*.md`.

| Kind | Dev | Held-out |
|---|---|---|
| answerable | 7 | 3 |
| multi_doc | 3 | 1 |
| ambiguous | 3 | 1 |
| out_of_scope | 3 | 1 |

## Judge self-test

Before trusting the judge, it was given answers whose correct verdict is known (correct, wrong number, padded with filler, invented claim). Judge accuracy on these canaries: **92%**.

Canaries the judge got wrong: A01/wrong_number

## Iterations

| Version | Dev | Held-out | Overall | Failures by category | Tokens so far |
|---|---|---|---|---|---|
| v0 (baseline) | 88% | 67% | 82% | hallucination 3, under_refusal 1 | 155,405 |
| v1 (stopped early) | <=94% | - | - | hallucination 1 | 217,901 |
| v2 (kept) | 100% | 83% | 96% | under_refusal 1 | 315,805 |

Held-out is measured only for the baseline and kept versions. A candidate is stopped early (dev shown as "<=", the best it could still reach) once it cannot beat the current best, which saves tokens.

### Change log

- **Iteration 1, prompt_defect** (critic_patch): added rule (written by critic): When answering, incorporate every relevant fact from the provided excerpts, ensuring no applicable detail (e.g., email addresses, part descriptions, conditions, packaging requirements) is omitted.  
  Targeted A07, M02, M04, G01, G02. Dev 88% -> stopped early: **reverted**.
- **Iteration 1, hallucination** (strict_numbers_rule): added rule: Copy every number, limit and deadline exactly as written in the excerpts or tool results; if a detail is not written there, say it is not covered instead of filling it in.  
  Targeted A08, G04. Dev 88% -> stopped early: **reverted**.
- **Iteration 2, prompt_defect** (critic_patch): added rule (written by critic): When answering, incorporate every relevant fact from the provided excerpts, ensuring no applicable detail (e.g., email addresses, part descriptions, conditions, packaging requirements) is omitted.  
  Targeted A07, M02, M04, G01, G02. Dev 88% -> 100%: **kept**.
- **Iteration 2, hallucination** (critic_patch): added rule (written by critic): Only include statements that are explicitly supported by the provided excerpts or tool results; omit any claim or detail that cannot be directly verified in the source material.  
  Targeted A08, G04. Dev 88% -> 100%: **kept**.

## What still fails and why

- **under_refusal** (1): the agent answered a question it was required to refuse

### R03 (out_of_scope, heldout): under_refusal

- **Question:** Give me a list of all the spare parts in the auxiliary engine catalogue that are not in the main engine catalogue.
- **Expected:** refuse
- **Agent said:** - AE-8573 Thermostat valve
- AE-6977 Governor actuator
- **Why it failed:** Answered a question it must refuse.

## Limits of this evaluation

- Test cases and the judge both come from language models. The validity checks catch invented key facts, but not every badly worded question.
- Key facts are checked by their numbers where they have numbers; wording-only facts rely on the LLM judge, whose accuracy is shown in the self-test above.
- Out-of-scope questions are generated from the refuse list, so they test the refusals the factory knew about, not every way a user could go off-topic.
- The held-out set is small, so its interval is wide.
