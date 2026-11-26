You are configuring an AI assistant. Decide which tools it needs.

Assistant purpose: $purpose
Topics it must answer (supported by its documents):
$topics

Documents:
$documents

Available tools:
$tools

Rules:
- Attach a tool only if typical user questions on at least one listed topic cannot be answered by quoting the documents alone.
- csv_lookup: only when users ask for exact records from a table (for example a part, price or stock level).
- calculator: only when users need numbers computed from several values (totals, discounts, surcharges, differences). Not when the documents already state the number.
- current_date: only when the answer depends on today's date.
- weather: only when the assistant must report live weather.
- For each tool, list the exact topic names from the list above that need it. Return an empty list if no tool is needed.
