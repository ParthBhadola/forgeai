# Known issues

Found during development. Each one lists the impact and the fix or plan.

## Intake
- Capability flags are unstable between runs. The HR brief gave arithmetic=False on one run and True on the next, because the unsupported payroll topic leaked in. Plan: tool selection does not trust these flags; it uses guard-confirmed topics plus evidence (Step 7).
- Topic merging can drop document topics. The HR conduct topics (gifts, conflict of interest, harassment, compliance training) were merged away. Impact is low, since eval cases are generated from document chunks, not from the topic list. Plan: human checkpoint to edit the requirements (stretch goal).
- In --auto mode, a clarifying question's default answer can invite ungrounded answers (e.g. "general tax guidelines"). Plan: the groundability guard checks coverage regardless of the clarifications (Step 6).

## Demo data
- The synthesis check verifies that each fact's numbers appear in the document, not that they appear in the right sentence or that no extra numbers were invented.
