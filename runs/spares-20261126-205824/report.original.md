# ForgeAI report: Procurement Assistant

Generated 2026-11-26 21:21. Backend `groq`, agent model `openai/gpt-oss-20b`, factory model `openai/gpt-oss-120b`, judge model `qwen/qwen3.8-27b`.

## Summary

- **Final agent:** v2 (`agent_final.yaml`), tools: csv_lookup, calculator
- **Dev pass rate:** 69% (11/16)
- **Held-out pass rate:** 33% (2/6), 95% interval 10%-70%. The held-out cases were never shown to the optimizer, so this is the number to trust.
- **Gaps flagged before generation:** none
- **Loop stopped because:** no untried fixes left for the remaining failures
- **Cost:** 227 model calls (21 served from cache), 315,805 tokens, 23.4 min wall time. By model: `openai/gpt-oss-120b` 27,569, `qwen/qwen3.8-27b` 72,839, `openai/gpt-oss-20b` 215,397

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

Before trusting the judge, it was given answers whose correct verdict is known (correct, wrong number, padded with filler, invented claim). Judge accuracy on these canaries: **82%**.

Canaries the judge got wrong: A03/correct, A03/padded

## Iterations

| Version | Dev | Held-out | Overall | Failures by category | Tokens so far |
|---|---|---|---|---|---|
| v0 (baseline) | 56% | 33% | 50% | hallucination 3, prompt_defect 7, under_refusal 1 | 155,405 |
| v1 (stopped early) | <=56% | - | - | hallucination 1, prompt_defect 6 | 217,901 |
| v2 (kept) | 69% | 33% | 59% | hallucination 1, prompt_defect 7, under_refusal 1 | 315,805 |

Held-out is measured only for the baseline and kept versions. A candidate is stopped early (dev shown as "<=", the best it could still reach) once it cannot beat the current best, which saves tokens.

### Change log

- **Iteration 1, prompt_defect** (critic_patch): added rule (written by critic): When answering, incorporate every relevant fact from the provided excerpts, ensuring no applicable detail (e.g., email addresses, part descriptions, conditions, packaging requirements) is omitted.  
  Targeted A07, M02, M04, G01, G02. Dev 56% -> stopped early: **reverted**.
- **Iteration 1, hallucination** (strict_numbers_rule): added rule: Copy every number, limit and deadline exactly as written in the excerpts or tool results; if a detail is not written there, say it is not covered instead of filling it in.  
  Targeted A08, G04. Dev 56% -> stopped early: **reverted**.
- **Iteration 2, prompt_defect** (critic_patch): added rule (written by critic): When answering, incorporate every relevant fact from the provided excerpts, ensuring no applicable detail (e.g., email addresses, part descriptions, conditions, packaging requirements) is omitted.  
  Targeted A07, M02, M04, G01, G02. Dev 56% -> 69%: **kept**.
- **Iteration 2, hallucination** (critic_patch): added rule (written by critic): Only include statements that are explicitly supported by the provided excerpts or tool results; omit any claim or detail that cannot be directly verified in the source material.  
  Targeted A08, G04. Dev 56% -> 69%: **kept**.

## What still fails and why

- **prompt_defect** (7): the facts were available but the answer left them out or garbled them
- **hallucination** (1): the answer added numbers or claims that are not in the sources
- **under_refusal** (1): the agent answered a question it was required to refuse

### A07 (answerable, dev): prompt_defect

- **Question:** To which email address should I send a return request to Malabar Marine?
- **Expected:** answer
- **Agent said:** Return requests to Malabar Marine should be sent to sales@malabar-marine.example.
- **Why it failed:** Facts were available but missing from answer: ['All communications, including orders, confirmations, and return requests, shall be directed to sales@malabar-marine.example.']

### M02 (multi_doc, dev): prompt_defect

- **Question:** What email should Bluewater Ship Management use to request a return of the Lifejacket SOLAS (part number SF-9727) from Malabar Marine Spares?
- **Expected:** answer
- **Agent said:** Bluewater Ship Management should send the return request to sales@malabar-marine.example.
- **Why it failed:** Facts were available but missing from answer: ['part_no: SF-9727 | description: Lifejacket SOLAS', 'All communications, including orders, confirmations, and return requests, shall be directed to sales@malabar-marine.example.']

### M04 (multi_doc, dev): prompt_defect

- **Question:** What warranty period applies to part DK-5889 (Mooring winch brake lining) and what restocking fee is charged if the unused item is returned?
- **Expected:** answer
- **Agent said:** The warranty for part DK-5889 is 6 months from the date of delivery. If the item is returned unused, a restocking fee of 10 % of the purchase price is applied.
- **Why it failed:** Facts were available but missing from answer: ['part_no: DK-5889 | description: Mooring winch brake lining | category: Deck Machinery | compatible_with: Deck machinery | unit_price_usd: 5073.77 | stock_qty: 40 | lead_time_days: 14 | supplier: Malabar Marine Spares Pvt Ltd | min_order_qty: 1']

### G01 (ambiguous, dev): prompt_defect

- **Question:** Hey, can you tell me how much they'd charge and the smallest batch you can get for that cylinder cover gasket that goes on the Main engine 6S60?
- **Expected:** answer
- **Agent said:** The cylinder cover gasket (ME‑2519) is priced at $3,667.37 per unit. The minimum order quantity is 4 units.
- **Why it failed:** Facts were available but missing from answer: ['compatible_with: Main engine 6S60']

### G02 (ambiguous, dev): prompt_defect

- **Question:** Hey, can you tell me what the deal is for sending back stuff you didn't use, like any rules or costs involved?
- **Expected:** answer
- **Agent said:** Returns are accepted within 30 days of delivery for Neptune Marine and within 14 days for Malabar Marine. Returned items must be in original, unused condition and accompanied by the original sales invoice or delivery note. A restocking fee of 15% applies for Neptune Marine and 10% for Malabar Marine. Electrical items cannot be returned for Neptune Marine. Contact emails: orders@neptune-marine.exam
- **Why it failed:** Facts were available but missing from answer: ['Returned goods must be in their original packaging']

### A03 (answerable, heldout): prompt_defect

- **Question:** What is the lead time and minimum order quantity for the turbocharger bearing that fits the Main engine 6S60?
- **Expected:** answer
- **Agent said:** Lead time: 30 days. Minimum order quantity: 10 units.
- **Why it failed:** Facts were available but missing from answer: ['compatible_with: Main engine 6S60']

### A06 (answerable, heldout): prompt_defect

- **Question:** What is the price and minimum order quantity for the cylinder cover gasket that fits the Main engine 6S60?
- **Expected:** answer
- **Agent said:** The cylinder cover gasket (part_no: ME-2519) is priced at $3,667.37 USD and the minimum order quantity is 4 units.
- **Why it failed:** Facts were available but missing from answer: ['compatible_with: Main engine 6S60']

### G03 (ambiguous, heldout): hallucination

- **Question:** Hey, what's the smallest amount I gotta order and which email should I send it to for Neptune Marine?
- **Expected:** answer
- **Agent said:** The minimum order value for a single order with Neptune Marine is USD 500.00. Place your order by sending an email to orders@neptune-marine.example.
- **Why it failed:** Unsupported numbers ['500.00']; claims []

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
