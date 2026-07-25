"""Anchor eval runner.

  python -m engram.eval --anchor {floor|ceiling} --slice {dev20|dev|test}

Cost gate (PREREG): full slices (dev/test) refuse to run until a dev20
cost-gate summary exists in runs/ for that anchor. Every run writes a full
per-question audit log including judge outputs."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from . import data
from .anchors import MODEL, MAX_TOKENS, SYSTEM, build_prompt
from .judge import JUDGE_MODEL, build_judge_prompt, is_correct

RUNS = Path(__file__).resolve().parents[2] / "runs"
PRICE_IN, PRICE_OUT = 3.0, 15.0  # $/M tokens, claude-sonnet-4-6, pinned in PREREG
CONCURRENCY = 4
MAX_RETRIES = 5

client = anthropic.Anthropic(
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.anthropic.com",
    max_retries=0,  # we retry ourselves to control backoff
)


def _call(model: str, system: str | None, prompt: str, max_tokens: int):
    delay = 2.0
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = dict(
                model=model,
                max_tokens=max_tokens,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            if system:
                kwargs["system"] = system
            return client.messages.create(**kwargs)
        except anthropic.APIStatusError as e:
            if e.status_code != 429 and e.status_code < 500:
                raise  # auth/validation errors won't heal with retries
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2
        except anthropic.APIConnectionError:
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2


def run_question(question: dict, anchor: str, state_dir: Path | None = None) -> dict:
    shelf_stats = None
    if anchor == "shelf_mem0":
        from .shelf import SHELF_SYSTEM, build_shelf_prompt

        prompt, shelf_stats = build_shelf_prompt(question, state_dir)
        system, dropped = SHELF_SYSTEM, 0
    else:
        prompt, dropped = build_prompt(question, anchor)
        system = SYSTEM
    resp = _call(MODEL, system, prompt, MAX_TOKENS)
    answer = resp.content[0].text
    judge_resp = _call(JUDGE_MODEL, None, build_judge_prompt(question, answer), 16)
    judge_out = judge_resp.content[0].text
    return {
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "anchor": anchor,
        "model_answer": answer,
        "judge_output": judge_out,
        "correct": is_correct(judge_out),
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
        "judge_input_tokens": judge_resp.usage.input_tokens,
        "judge_output_tokens": judge_resp.usage.output_tokens,
        "dropped_sessions": dropped,
        **({"shelf": shelf_stats} if shelf_stats else {}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", required=True, choices=["floor", "ceiling", "shelf_mem0"])
    ap.add_argument("--slice", required=True, choices=["dev20", "dev", "test"])
    args = ap.parse_args()

    RUNS.mkdir(exist_ok=True)
    if args.slice in ("dev", "test") and not list(RUNS.glob(f"cost_gate_{args.anchor}_*.json")):
        raise SystemExit(
            f"COST GATE: no dev20 cost-gate run found for anchor '{args.anchor}'. "
            f"Run --slice dev20 first and review the $ cost (PREREG rule)."
        )

    instances = data.load()
    dev, test = data.carve(instances)
    questions = {"dev20": data.cost_subsample(dev), "dev": dev, "test": test}[args.slice]

    print(f"anchor={args.anchor} slice={args.slice} n={len(questions)} model={MODEL}")
    t0 = time.time()
    stamp0 = time.strftime("%Y%m%d_%H%M%S")
    state_dir = None
    concurrency = CONCURRENCY
    if args.anchor == "shelf_mem0":
        from .shelf import _patch_shared_embedder

        _patch_shared_embedder()  # load torch ONCE on the main thread pre-fork
        state_dir = RUNS / "mem0_state" / f"{args.slice}_{stamp0}"
        state_dir.mkdir(parents=True)
        concurrency = 2  # ingestion is many API calls per question; go easy on 429s
    with ThreadPoolExecutor(concurrency) as ex:
        results = list(ex.map(lambda q: run_question(q, args.anchor, state_dir), questions))

    n = len(results)
    acc = sum(r["correct"] for r in results) / n
    by_type: dict[str, list[bool]] = {}
    for r in results:
        by_type.setdefault(r["question_type"], []).append(r["correct"])
    tok_in = sum(r["input_tokens"] for r in results)
    tok_out = sum(r["output_tokens"] for r in results)
    jtok_in = sum(r["judge_input_tokens"] for r in results)
    jtok_out = sum(r["judge_output_tokens"] for r in results)
    cost = (tok_in + jtok_in) / 1e6 * PRICE_IN + (tok_out + jtok_out) / 1e6 * PRICE_OUT

    shelf_summary = {}
    if args.anchor == "shelf_mem0":
        from .shelf import EMBED_MODEL, MEM0_MODEL, RETRIEVAL_K, ingest_usage
        import mem0

        # The usage counter sees every Messages.create in-process, including
        # this runner's answer+judge calls — subtract those to isolate what
        # mem0's ingestion/consolidation spent. Measured, not estimated.
        total = ingest_usage()
        ing_in = total["input_tokens"] - (tok_in + jtok_in)
        ing_out = total["output_tokens"] - (tok_out + jtok_out)
        ing_cost = ing_in / 1e6 * PRICE_IN + ing_out / 1e6 * PRICE_OUT
        cost += ing_cost
        shelf_summary = {
            "shelf_engine": f"mem0-oss {mem0.__version__}",
            "shelf_llm": MEM0_MODEL,
            "shelf_embedder": EMBED_MODEL,
            "retrieval_k": RETRIEVAL_K,
            "ingest_input_tokens": ing_in,
            "ingest_output_tokens": ing_out,
            "ingest_api_calls": total["calls"] - 2 * n,
            "ingest_cost_usd": round(ing_cost, 2),
            "memories_stored_total": sum(r["shelf"]["memories_stored"] for r in results),
            "memories_retrieved_mean": round(
                sum(r["shelf"]["memories_retrieved"] for r in results) / n, 1
            ),
        }

    summary = {
        "anchor": args.anchor,
        "slice": args.slice,
        "n": n,
        "model": MODEL,
        "judge_model": JUDGE_MODEL,
        "accuracy": round(acc, 4),
        "accuracy_by_type": {t: round(sum(v) / len(v), 4) for t, v in sorted(by_type.items())},
        "mean_input_tokens_per_q": round(tok_in / n),
        "total_input_tokens": tok_in,
        "total_output_tokens": tok_out,
        "judge_tokens": jtok_in + jtok_out,
        "cost_usd": round(cost, 2),
        "wall_seconds": round(time.time() - t0),
        "truncated_questions": sum(1 for r in results if r["dropped_sessions"]),
        **shelf_summary,
    }
    stamp = time.strftime("%Y%m%d_%H%M%S")
    prefix = "cost_gate_" if args.slice == "dev20" else ""
    out = RUNS / f"{prefix}{args.anchor}_{args.slice}_{stamp}.json"
    with open(out, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=1)
    print(json.dumps(summary, indent=2))
    print(f"audit log: {out}")


if __name__ == "__main__":
    main()
