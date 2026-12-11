# Write Like Me | Make AI Write Like You

Turn your writing and speech transcripts into a personal rewriting tool. Let Codex
or another coding agent prepare your data and fine-tune a model that preserves your voice.

![Rewriting UI with synthetic demonstration content, not model inference](../assets/rewrite-demo.png)

The screenshot uses synthetic text only. See [the historical example and its limitations](METHOD.md)
for actual output from the author's earlier personal experiment.

**Prepare your material → let an Agent curate and train → rewrite, edit and save feedback.**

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


## Adding material or repairing one record

In 0.2.0, repeat `write-like-me ingest --workspace WORKSPACE` after adding material.
Unchanged records can reuse earlier decisions when text, source, ownership and policy match exactly.
Inspect `status.lineage`; reused decisions retain their original actor and provenance.
Old workspaces without policy metadata remain usable but cannot automatically reuse decisions.

```bash
write-like-me reopen --workspace WORKSPACE --record-id RECORD_ID --from-stage pair --reason "The AI input added a reason absent from the original"
write-like-me next --workspace WORKSPACE
```

`clean` reopens all three stages, `pair` reopens pairing and review, and `review` only review.
Each repair creates a child run, preserves historical decisions and models, and never starts training.
Increment `curation_revision` when you want to redo all curation.


## CLI

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
write-like-me init --workspace workspaces/my-voice
# Edit voice.toml and sources.json: ownership and local/SSH GPU configuration.
write-like-me doctor --workspace workspaces/my-voice --gpu
write-like-me run --workspace workspaces/my-voice
# Agent: read each batch, write real per-record answers and accept them.
write-like-me accept --workspace workspaces/my-voice --batch BATCH.json --response RESPONSE.jsonl
write-like-me next --workspace workspaces/my-voice
# Once all Agent stages are complete:
write-like-me run --workspace workspaces/my-voice --train
write-like-me serve --workspace workspaces/my-voice
```

`awaiting_agent` is an intermediate state, not completion. Existing decisions are
immutable; changing materials creates a new run with eligible decisions reused.
GPU/training settings do not discard curation. Increase curation_revision for a full redo. Resume interrupted training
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
