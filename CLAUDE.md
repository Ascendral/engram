# CLAUDE.md — engram

The root anti-theater protocol (`~/CLAUDE.md`) applies in full. Repo-specific rules:

## Order of operations (enforced by hooks)

1. PREREG.md must be `Status: locked` (by Alex) before any code lands in `src/`.
2. Floor and ceiling anchors are committed as `[BASELINE]` before any engine code.
3. Every `[EXPERIMENT]` commit message contains the measured number it produced.
4. Negative results are committed as `[NEGATIVE]`, never silently discarded.

## Prohibited here specifically

- Any logic that branches on benchmark question type or probe content.
- Reporting accuracy without prompt-token cost in the same breath.
- Touching files under `evals/` after the SHA lock.
- Running the full benchmark before the 20-question cost subsample has been
  run and its dollar cost recorded.
- Claiming the engine "remembers," "learns," or "understands" in any doc —
  state the measured number instead.

## The shortcut test for this repo

"Did the ENGINE decide what to store, or did I?" If a human (or Claude writing
hand-rules) curated the memory, the measurement is void.
