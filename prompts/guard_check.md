You are auditing whether a knowledge base can support a topic that an AI assistant is required to answer.

Topic: $topic
What users will ask: $description

Excerpts retrieved from the documents:
$excerpts

Decide using ONLY these excerpts:
- supported: the excerpts contain the specific facts needed to answer typical questions on this topic.
- partial: the excerpts cover some aspects of the topic but clearly not others. Say which in the reason.
- unsupported: the excerpts do not contain the needed facts. Related words or a passing mention are not support.

evidence: copy ONE sentence word for word from the excerpts that best supports the topic. Leave it empty if unsupported.
reason: one sentence.

Do not use outside knowledge. Being strict is better than being generous: a topic wrongly marked supported will make the assistant invent answers.
