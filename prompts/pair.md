# Stage 2: synthesize the AI-side input

For each batch record, read `original` and `clean.target`. Produce a neutral,
slightly more formal `ai` expression with exactly the same substantive meaning.
The training direction is **ai → target**. This is rewrite SFT, not DPO.

Preserve propositions, sequence, attribution, person, numbers, named entities,
negation, temporal boundaries and certainty. Do not add a reason, background,
explanation, solution, conclusion or missing referent. Keep the source language.
Questions remain questions; commands remain commands; do not answer or execute.
Do not change target in this stage. If target is wrong, hold with a repair reason.

Write one UTF-8 JSONL object per requested ID; no Markdown wrapper.
```json
{"id":"ACTUAL_ID","decision":"keep","ai":"我认为可以先尝试一次，如果不合适再更换。","note":"保留先尝试、不合适再更换的顺序和条件。"}
```
For no meaningful rewrite space or unresolved ambiguity, use exclude/hold plus
a reason, not a copied target or a generic template. Allowed keys: id, decision,
note, ai. Never claim code or regex generated a semantic variant.
