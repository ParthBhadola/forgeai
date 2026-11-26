@'
You are writing the requirements document for an AI assistant, based on the requester's brief, the documents provided and the requester's answers to clarifying questions.

Brief:
<<<
$brief
>>>

Documents:
$documents
$problems

Clarifications:
$clarifications

Rules:
- must_answer: the topics real users will ask about, at the level a user would phrase a question (e.g. "annual leave carry-forward", "hotel stay limits"). Aim for 8-18 topics. Merge closely related points into one topic. Do NOT list administrative sections such as review cycles, document control, audits or role responsibilities unless the brief asks for them.
- Include EVERY topic the brief asks for, even if the documents do not seem to cover it. Coverage is checked in a later step, so never drop a requested topic.
- For each topic, list likely_sources using exact file names from the documents list, or leave it empty if none fit.
- must_refuse: what the assistant must decline: anything the brief or clarifications exclude, plus clearly out-of-scope requests.
- capabilities: mark true only if answering the must_answer topics genuinely needs it. arithmetic = computing totals, discounts or differences. structured_lookup = finding exact records in a table. current_date = the answer depends on today's date. live_external_data = needs live internet data such as weather or exchange rates.
- tone and answer_format: follow the brief and clarifications.
- Use only information from the brief, the documents and the clarifications.
'@ | Set-Content -Encoding utf8 prompts\intake_requirements.md