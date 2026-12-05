# Contributing

Please preserve raw data and provenance. Do not add cleaning rules that globally
remove fillers or polish training targets. Put new importers behind explicit field
mapping and test attribution, missing fields and original-text preservation.

Use isolated temporary workspaces for tests. GPU changes need a pinned environment,
a longest-sample smoke test, actual adapter reload and comparison outputs. Mark
hardware support as unverified until tested; never reuse a historical result as
evidence for a changed implementation.

Before contributing:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
node --check src/personal_voice/web/app.js
python scripts/release_check.py
```

`release_check.py` only scans for generic secrets. To also block your own user
names, host names, IPs or emails, list them as regexes (one per line) in the
git-ignored `.release-private-patterns`. Never write them into the script itself.

Do not attach personal corpora, feedback databases, API keys or model weights to
issues or PRs. Prefer a minimal synthetic reproduction. Report software versions,
the failing stage and sanitized error text; GPU configuration is useful, private
hostnames/usernames are not.
