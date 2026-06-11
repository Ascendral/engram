# PREREG: An autonomous memory engine recovers ≥90% of full-history-stuffing accuracy at ≤20% of its prompt tokens on a locked multi-session benchmark

**Date:** 2026-06-10
**Status:** draft — Alex locks this, not Claude. No engine code until status = locked.

## Hypothesis

An external memory engine (autonomous write/update/forget + retrieval + injection,
no human curation, no per-question-type handlers) achieves ≥ 90% of the
full-history-stuffing ceiling's QA accuracy on LongMemEval while consuming
≤ 20% of the ceiling's prompt tokens per question.

Secondary (falsifiable) hypothesis: on the **knowledge-update** question subset,
the engine *beats* the stuffing ceiling, because consolidation resolves
contradictions that raw history leaves in context.

## Eval

- **Benchmark:** LongMemEval (multi-session chat memory benchmark; ~500 probe
  questions over constructed multi-session histories; question types include
  single-session recall, multi-session reasoning, temporal reasoning, knowledge
  updates, abstention). Exact version, citation, and download URL to be pinned
  in Phase 0 before locking — VERIFY against the published artifact, do not
  trust this draft's description from memory.
  - Candidate secondary benchmark: LoCoMo (very-long conversational memory).
    Decision whether to include: Phase 0, before lock.
- **Split:** the benchmark's official test set, SHA-locked under `evals/` on
  first download. Hooks refuse commits that modify it.
- **Metric:** QA accuracy per the benchmark's official scoring protocol, plus
  prompt tokens per question. If official scoring uses an LLM judge: judge
  model + judge prompt are pinned and SHA-locked at Phase 0; all judge
  calls logged to disk for audit. Judge-based scoring is a known bias risk —
  accepted for comparability with published numbers, flagged in every report.
- **Model under test:** pinned at Phase 0 (one model for all three anchors —
  floor, ceiling, system — same model, same temperature 0, same max tokens).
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

## Pre-registered Decisions (to finalize at lock)

- Eval runs per condition: 3 (variance from judge/model nondeterminism)
- Temperature: 0 for model under test and judge
- Dev/test carve: recorded at Phase 0 before first engine commit
- Noise definition: 1 std dev across the 3 eval runs
