# Personal Voice — English quickstart

An Agent-guided workflow: your words → minimal cleaning → neutral AI input paired
with your original expression → semantic review → LoRA fine-tuning → comparisons
→ local rewriting UI → your corrections saved as feedback.

## Start with an Agent

Put UTF-8 text/Markdown/JSON/JSONL in `workspaces/my-voice/input/`. Open the repo in
Codex or another file-and-terminal-capable Agent and ask it to read `AGENTS.md` and
`docs/RUN_WITH_AGENT.md`. Identify your own speaker labels and authorized GPU.
Ask it to execute every stage, monitor jobs, and deliver the comparison and UI.
No extra LLM API is required; the current Agent performs the semantic work using
its own usage allowance. **Your raw material is sent to that Agent's provider**;
remove names, contacts or anything else you do not want processed there first.

What to include: text you wrote or said yourself (posts, notes, your own chat or
meeting lines, transcripts of your speech). Exclude other people's text, quotes,
and anything AI-written or AI-polished. There is no verified minimum; the author's
case used 1,666 and 3,238 kept pairs. Aim for at least several hundred passages.
Claude Code users: `CLAUDE.md` imports `AGENTS.md` automatically.

## CLI

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
personal-voice init --workspace workspaces/my-voice
# Edit voice.toml and sources.json: ownership and local/SSH GPU configuration.
personal-voice doctor --workspace workspaces/my-voice --gpu
personal-voice run --workspace workspaces/my-voice
# Agent: read each batch, write real per-record answers and accept them.
personal-voice accept --workspace workspaces/my-voice --batch BATCH.json --response RESPONSE.jsonl
personal-voice next --workspace workspaces/my-voice
# Once all Agent stages are complete:
personal-voice run --workspace workspaces/my-voice --train
personal-voice serve --workspace workspaces/my-voice
```

`awaiting_agent` is an intermediate state, not completion. Existing decisions are
immutable; changing materials/config creates a new run. Increase curation_revision
to redo decisions while preserving original material. Resume interrupted training
with `train --resume`; fetch remote artifacts with `collect`.

The GPU environment targets Python 3.11, Linux/WSL2 and BF16-capable NVIDIA GPUs.
The controller can run on macOS. See SETUP.md for the dependency pins and SSH paths.
Default: Qwen3.5-9B-Base NF4 QLoRA. Alternative: 4B BF16 LoRA. No Apple Silicon
training, paid model API, audio transcription, automatic cloud provisioning or publishing.

## CPU-only synthetic demo

```bash
python scripts/demo.py --workspace workspaces/demo
```

Replays 32 authored synthetic examples with `fixture_replay` attribution. It does
not generate personal training data or train a model. Training and GPU inference
remain separate explicit steps.

The UI binds only to 127.0.0.1. Original input, model output and your edited final
version are stored separately in local SQLite. Feedback remains pending review;
it never silently becomes training data. Chinese style is the historical case;
personal-style quality in English/other languages has not been evaluated.

MIT for original code; dependencies/models retain their own licenses. No private
corpus or personal adapter is included.
