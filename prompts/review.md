# Stage 3: re-read each pair against the original

Read original, clean.target and pair.ai together. Do not approve merely because
the generator said the pair was correct. This second pass may be performed by
the same current Agent; it is not an independent human evaluation.

Check all six dimensions:
1. meaning: same claims, conditions and omissions; no invented context.
2. voice: target retains the owner's wording and meaningful oral characteristics.
3. attribution: same speaker/person and attribution to other people.
4. numbers_terms: numbers/units/terms preserved; inspect token_checks.
5. negation_strength: preserve 不/没有/并非, 可能/一定, 暂时/完全/至少 etc.
6. order: same sequence, causal links and temporal boundaries.

Only a passed row may have all six checks true. Otherwise hold/exclude, state
the actual issue, and continue the rest of the batch. Do not silently edit ai or
target here. Failed records remain recoverable in reviewed_records.jsonl.
Do not call low edit distance or identical number sets proof of equivalence.

```json
{"id":"ACTUAL_ID","decision":"keep","checks":{"meaning":true,"voice":true,"attribution":true,"numbers_terms":true,"negation_strength":true,"order":true},"note":"保留先尝试、不合适再更换；目标保留原语气。"}
```
If token_checks contain changes, add `token_difference_reason` explaining EACH
change (e.g. repetition removed, not quantity changed). Do not use a blanket
“equivalent” assertion. Hold if unsure. Allowed keys: id, decision, note, checks,
token_difference_reason. All results are Agent-reviewed, not user-approved.
