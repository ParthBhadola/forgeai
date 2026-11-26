You are writing a hard test case for an AI assistant that answers questions from documents. The assistant serves: $audience.

Write ONE natural question that can only be answered by combining BOTH excerpts below (for example a record from one and a rule or term from the other).

Excerpt A [$id_a]:
<<<
$text_a
>>>

Excerpt B [$id_b]:
<<<
$text_b
>>>

Rules:
- facts_from_a: 1-2 short facts copied WORD FOR WORD from excerpt A that the answer needs.
- facts_from_b: 1-2 short facts copied WORD FOR WORD from excerpt B that the answer needs.
- reference_answer: a short, correct answer that uses only the two excerpts.
- If the excerpts have nothing that can sensibly be combined, still write the most natural question that needs one fact from each.
