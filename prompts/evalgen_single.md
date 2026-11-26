You are writing a test case for an AI assistant that answers questions from documents. The assistant serves: $audience.

Write ONE question a real user would ask that is fully answered by this excerpt.

Excerpt [$chunk_id]:
<<<
$text
>>>

Rules:
- The question must sound natural and must not copy sentences from the excerpt.
- key_facts: 1-3 short facts (3-12 words each) copied WORD FOR WORD from the excerpt that any correct answer must contain. Prefer facts with numbers, limits, names or conditions.
- reference_answer: a short, correct answer that uses only the excerpt.
$avoid
