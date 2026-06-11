# PREREG: An autonomous memory engine recovers ≥90% of full-history-stuffing accuracy at ≤20% of its prompt tokens on a locked multi-session benchmark

**Date:** 2026-06-10
**Status:** locked — locked 2026-06-10 on Alex's explicit go-ahead ("fuck it lets build it"). Changes after this line require a goalpost-move commit.

## Hypothesis

An external memory engine (autonomous write/update/forget + retrieval + injection,
no human curation, no per-question-type handlers) achieves ≥ 90% of the
full-history-stuffing ceiling's QA accuracy on LongMemEval while consuming
≤ 20% of the ceiling's prompt tokens per question.

Secondary (falsifiable) hypothesis: on the **knowledge-update** question subset,
the engine *beats* the stuffing ceiling, because consolidation resolves
contradictions that raw history leaves in context.

## Eval

- **Benchmark (PINNED 2026-06-10):** LongMemEval, arXiv 2410.10813, MIT license.
  Source: `https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned`
  - `longmemeval_s_cleaned.json` — 500 instances, ~115k history tokens each.
    SHA256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
  - `longmemeval_oracle.json` — same 500 instances, evidence sessions only.
    SHA256 `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`
  - Verified question types: multi-session 133, temporal-reasoning 133,
    knowledge-update 78, single-session-user 70, single-session-assistant 56,
    single-session-preference 30. Abstention (`_abs` ids): 30.
  - LoCoMo: excluded from this prereg. Adding it later = separate PREREG.
- **Split:** SHA-locked under `evals/` (aggregate hash in `evals/.locked_hash`,
  enforced by pre-commit hook). Dev/test carve: shuffle question_ids with seed
  42, first 50 = dev (tuning allowed), remaining 450 = test (BASELINE/EXPERIMENT
  commits only).
- **Metric:** QA accuracy via LLM judge using the official evaluate_qa.py
  prompts (fetched from the LongMemEval repo 2026-06-10, embedded verbatim in
  `src/engram/judge.py`), plus prompt tokens per question.
  **DEVIATION from official protocol:** official judge is GPT-4o; this repo
  has no OpenAI key, so the judge is `claude-sonnet-4-6` at temperature 0 with
  the official prompts. All four anchors are scored by the same pinned judge,
  so anchor-vs-anchor comparisons are internally consistent; comparisons to
  PUBLISHED numbers are approximate and must carry this caveat every time.
  Judge self-preference bias (Claude judging Claude) is a known risk — flagged
  in every report. All judge calls logged to `runs/` for audit.
- **Model under test (PINNED):** `claude-sonnet-4-6`, temperature 0,
  max_tokens 1024, same for all anchors. Pricing pinned for cost accounting:
  $3/M input, $15/M output.
- **Ceiling truncation rule (PINNED):** if full history exceeds the context
  budget (180k tokens, leaving headroom under the 200k window), drop oldest
  whole sessions until it fits; the number of dropped sessions is recorded
  per question in the run log.
- **Hardware/runtime:** Mac Studio M1 Max, cloud Claude API (BYOK). Cost
  control: Phase 0 measures $ per anchor on a fixed 20-question subsample
  before any full run is authorized.
- **Reproduction command:** `python -m engram.eval --anchor {floor|ceiling|system}`
  (to exist before any accuracy number is reported)

## Anchors (measured in this order, before engine code)

1. **Floor (no memory):** only the question's final session in context.
2. **Ceiling (stuffing):** full multi-session history in context (truncated to
   model context limit if needed; truncation rule pre-registered at lock time).
3. **Shelf (off-the-shelf engines):** Zep/Graphiti and Mem0 OSS, run through the
   SAME locked harness, same model, same scoring. Vendor-published numbers
   (Zep 71.2% vs 60.2% full-context; Mem0 claims 94.4; MemPalace claims 96.6)
   are marketing until reproduced here and are mutually contested. The shelf
   number this repo trusts is the one this repo measures.
4. **System:** the engine. Not started until 1–3 are committed as `[BASELINE]`.

## Build/No-Build Gate (added 2026-06-10 after prior-art game-out)

If the best shelf engine meets the Success Threshold on this repo's harness,
a from-scratch engine is NOT built — that would be rebuilding state of practice
for the feeling of building. In that case engram's scope contracts to the
unbenchmarked delta: local-first user-owned storage, cross-model persistence,
forgetting policy over long horizons, persona/voice fidelity — built on top of
the measured shelf winner. Building the engine anyway requires a goalpost-move
commit explaining why.

## Success Threshold

- System accuracy ≥ 0.90 × ceiling accuracy, AND
- System mean prompt tokens/question ≤ 0.20 × ceiling mean prompt tokens/question, AND
- System accuracy > floor accuracy by more than 1 std dev across 3 eval runs.

All three, or it didn't work.

## Give-Up Condition

If after 5 distinct engine iterations (each a separate `[EXPERIMENT]` commit
with its own number) the system is still below 0.75 × ceiling accuracy at the
token budget, stop, commit `[NEGATIVE]` with a writeup, and reassess the
architecture rather than iterating an approach that isn't converging.

## Prior Art Floor

The LongMemEval paper reports long-context vs. oracle-retrieval gaps for
commercial assistants, and numbers for retrieval-augmented memory designs.
Phase 0 task: pull the actual published numbers from the paper, record them
here, and reproduce the floor/ceiling pattern on the pinned model. The floor
is what THIS repo measures, not what the paper claims.

## Anti-theater rules specific to this repo

1. **No per-question-type handlers.** The engine must not branch on probe
   categories (`if temporal: ...`). Extraction/retrieval/consolidation logic is
   general-purpose. The pre-commit hook bans `_try_*`; the spirit of the ban
   covers any benchmark-shaped special-casing — if a rule exists only because
   LongMemEval has a question type, it is prohibited.
2. **No tuning on test.** Any prompt/hyperparameter iteration happens on a
   dev slice carved out and recorded at Phase 0; the locked test slice is run
   only for `[BASELINE]`/`[EXPERIMENT]` commits.
3. **Token counts are part of every reported number.** Accuracy without cost
   is half a measurement.

## Pre-registered Decisions (FINAL at lock, 2026-06-10)

- Eval runs per condition: 3 (variance from judge/model nondeterminism)
- Temperature: 0 for model under test and judge
- Dev/test carve: seed 42 shuffle of question_ids; dev = first 50, test = 450
- Cost subsample: 20 dev questions, stratified by question_type
  (proportional, ≥1 per type), seed 42
- Noise definition: 1 std dev across the 3 eval runs
- Concurrency: 4 parallel requests; retries with exponential backoff, max 5
