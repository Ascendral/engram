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

Three anchors on a locked multi-session benchmark, in this order:

1. **Floor** — no memory: current session only in context.
2. **Ceiling** — full-history stuffing: everything in context, token cost recorded.
3. **System** — the engine, scored on the same locked probes at a fraction of
   the ceiling's tokens.

No anchor measured = no claim. The floor and ceiling get measured **before**
any engine code is written.

## Status

Pre-registration draft. Zero engine code. Nothing is claimed because nothing
has been measured.
