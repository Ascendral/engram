# engram (working name — name TBD)

A memory engine for LLMs that decides — autonomously — what to remember, what to
update, and what to forget across sessions, and proves on a locked benchmark that
it does this better than the trivial alternative (stuffing the full history into
context).

## What this is

The real version of what memory-portability products *claim*. The claim, decomposed:

| Claim | Status | This repo |
|---|---|---|
| "Remembers you across sessions" | Solved engineering (extract → store → retrieve → inject) | Builds it, measured |
| "Portable across models" | Solved engineering (model-agnostic store, per-model injection) | Builds it |
| "Knows what matters — writes, updates, forgets on its own" | **Unsolved** | The research target |

The third row is the whole game. A notes file that a human curates is not memory.
A system that watches conversation flow and maintains its own state — with
measured precision against ground truth — is.

## What this is NOT

- Not AGI. External memory is not learning in weights. (Weight-level continual
  learning lives in KlomboOne problem 01.)
- Not a "consciousness layer." No claims that exceed the measurements.
- Not a paste-block generator. The engine is the execution path, not a document.

## Relationship to other projects

- **the Client** (`../the-client/`) consumes this as its memory layer. This repo
  is the engine; the Client is the UI.
- **KlomboOne** protocol applies here: PREREG before code, locked evals,
  a measurement per commit, negative results are required commits. Hooks enforce it.

## Measurement (see PREREG.md)

Four anchors on a locked multi-session benchmark (LongMemEval), in this order:

1. **Floor** — no memory: current session only in context.
2. **Ceiling** — full-history stuffing: everything in context, token cost recorded.
3. **Shelf** — off-the-shelf memory engines (Mem0 OSS, Zep/Graphiti) through the
   same locked harness, same model, same scoring.
4. **System** — the engine, scored on the same locked probes at a fraction of
   the ceiling's tokens. Not started until 1–3 are measured.

No anchor measured = no claim. The floor, ceiling and shelf get measured **before**
any engine code is written.

## Status (updated 2026-12-21)

Three of the four anchors are measured on the 20-question cost-gate sample
(`dev20`). **No engine code exists**, and by PREREG's build/no-build gate it may
never be written: on this sample the off-the-shelf engine is ahead of the
success threshold. Nothing here is a claim about the full benchmark; the full
runs have not been done.

### Pinned configuration (`claude-sonnet-4-6` answers and judges)

| Anchor | Accuracy | Prompt tokens / question | Cost | Log |
|---|---|---|---|---|
| Floor (no memory) | 0.15 (3/20) | 2,530 | $0.19 | `runs/cost_gate_floor_dev20_20260610_214127.json` |
| Ceiling (full history) | 0.50 (10/20) | 116,907 | $7.12 | `runs/cost_gate_ceiling_dev20_20260610_214236.json` |
| Shelf: Mem0 OSS 2.0.13 | 0.70 (14/20) | 734 | $38.89 | `runs/cost_gate_shelf_mem0_dev20_20260724_204620.json` |

- On this sample Mem0 answered more questions correctly than full-history
  stuffing, at 0.6% of its prompt tokens.
- $38.79 of the Mem0 cost is one-time ingestion (932 API calls, 11.37M input and
  311k output tokens, 4,909 memories stored); answering and judging cost $0.10.
- Mem0's weak question types: single-session-assistant 0.0, temporal-reasoning 0.33.
- No question was truncated in any run.

### Local open model (not the pinned configuration)

`qwen3.8:27b` (Q4_K_M, served by Ollama) answering and judging, same 20
questions, one run each. The runner (`src/engram/local_eval.py`) and logs
(`runs/local_*`) are on the
[`local-qwen-anchors`](https://github.com/Ascendral/engram/tree/local-qwen-anchors) branch.

| Anchor | Accuracy | Prompt tokens / question |
|---|---|---|
| Floor (no memory) | 0.15 (3/20) | 2,388 |
| Shelf: Mem0, memories built by Claude (the July store) | 0.70 (14/20) | 754 |
| Shelf: Mem0, memories built by Qwen | 0.60 (12/20) | 705 |
| Ceiling (131,072-token context, no sessions dropped) | 0.80 (16/20) | 109,367 |

- Here the full history won.
- Judge check: Qwen re-judged the 60 recorded pinned answers and matched the
  recorded verdict on 59.
- These runs cannot satisfy the PREREG cost gate and do not count toward the
  build/no-build decision.

### What these numbers are not

- **n = 20, one run per anchor.** A two-question difference is within noise.
  PREREG requires three runs on the 450-question test split before any claim.
- **The judge is not the official one.** LongMemEval's scorer uses GPT-4o; here
  the judge is Claude (pinned) or Qwen (local), with the official prompts.
  Comparisons to published numbers are approximate.
- **Each model judges its own answers**, a known self-preference risk.
- **Zep/Graphiti**, the other shelf engine named in PREREG, has not been run.

### Where the build/no-build gate stands

On the pinned sample Mem0 clears two of the three parts of the success
threshold: accuracy at least 0.90 × ceiling (0.70 against a bar of 0.45) and
prompt tokens at most 0.20 × ceiling (734 against a bar of 23,381). The third
part, a margin over the floor across three runs, has not been measured. If the
full runs hold, PREREG says a from-scratch engine is **not** built, and the
scope contracts to what no benchmark covers: local-first user-owned storage,
cross-model persistence, forgetting policy over long horizons, and persona
fidelity, built on the measured shelf winner.

### Reproduce

From the repo root:

```bash
pip install anthropic mem0ai sentence-transformers qdrant-client
export ANTHROPIC_API_KEY=...
PYTHONPATH=src python -m engram.eval --anchor floor --slice dev20
```

`--anchor` is `floor`, `ceiling` or `shelf_mem0`. The Mem0 anchor costs about
$39, the ceiling about $7. The July run used `mem0ai` 2.0.13. The two LongMemEval
files go in `evals/` (not in the repo; source and SHA-256 hashes are in
[PREREG.md](PREREG.md)). Every run writes
a per-question log with the judge's output to `runs/`. The `dev` and `test`
slices refuse to run until a `dev20` cost-gate log exists for that anchor.
