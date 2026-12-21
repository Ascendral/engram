"""Local-model runs of the anchors: the answer model (and the judge) run on an
Ollama server instead of the Claude API.

  OLLAMA_HOST=http://<host>:11434 python -m engram.local_eval \\
      --anchor {floor|ceiling|shelf_mem0} --slice dev20 --model qwen3.8:27b

  python -m engram.local_eval --rejudge runs/cost_gate_*.json --model qwen3.8:27b

THIS IS NOT THE PREREG-PINNED CONFIGURATION. PREREG pins claude-sonnet-4-6 as
both model under test and judge. Runs from this module:
  - are written as runs/local_<model>_<anchor>_<slice>_<stamp>.json, so they
    never match the cost_gate_* glob and cannot satisfy the PREREG cost gate;
  - are judged by the local model, not the pinned judge. Accuracy here is NOT
    comparable to the Claude-judged numbers until judge agreement is measured
    (--rejudge re-judges the answers in an existing audit log and reports how
    often the local judge agrees with the recorded verdicts);
  - ceiling: the full history does not fit a local context window, so it is
    truncated with the PREREG rule (drop oldest whole sessions) to --num-ctx;
    dropped sessions are recorded per question;
  - shelf_mem0: ingestion is NOT re-run. Memories are read from an existing
    store (--mem0-state) that an earlier pinned run built with Claude; only
    retrieval and answering happen here. The store is copied before it is
    opened, so the original is never written to.

The server address comes from OLLAMA_HOST and is never written to the log."""
import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import httpx

from . import data
from .anchors import CHARS_PER_TOKEN_EST, MAX_TOKENS, SYSTEM, build_prompt
from .judge import build_judge_prompt, is_correct

RUNS = Path(__file__).resolve().parents[2] / "runs"
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
JUDGE_MAX_TOKENS = 16
MARGIN_TOKENS = 256  # chat-template overhead + slack below num_ctx
MAX_RETRIES = 3

_http = httpx.Client(timeout=httpx.Timeout(3600.0, connect=15.0))


class ContextOverflow(Exception):
    pass


def _post(model: str, messages: list[dict], max_tokens: int, num_ctx: int, json_mode: bool = False) -> dict:
    """One non-streaming, non-thinking, temperature-0 chat call. Raises
    ContextOverflow if the prompt did not fit num_ctx (Ollama would otherwise
    truncate it silently)."""
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "messages": messages,
        "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": max_tokens},
    }
    if json_mode:
        body["format"] = "json"
    delay = 5.0
    for attempt in range(MAX_RETRIES):
        try:
            r = _http.post(f"{HOST}/api/chat", json=body)
            r.raise_for_status()
            d = r.json()
            break
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is not None and status < 500:
                raise
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2
    n_in = d.get("prompt_eval_count", 0)
    if n_in + max_tokens + 8 > num_ctx:
        raise ContextOverflow(f"prompt {n_in} tok + {max_tokens} out does not fit num_ctx {num_ctx}")
    return {
        "text": d["message"].get("content", ""),
        "input_tokens": n_in,
        "output_tokens": d.get("eval_count", 0),
        "done_reason": d.get("done_reason"),
        "seconds": round(d.get("total_duration", 0) / 1e9, 2),
    }


def chat(model: str, system: str | None, prompt: str, max_tokens: int, num_ctx: int) -> dict:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    return _post(model, messages, max_tokens, num_ctx)


class LocalLLM:
    """Stands in for mem0's LLM object so memory extraction runs on the local
    model. Same generate_response contract mem0 calls; usage is counted here
    because nothing goes through the anthropic SDK counter in shelf.py."""

    MAX_TOKENS = 2000  # same extraction budget as the pinned shelf config

    def __init__(self, model: str, num_ctx: int):
        self.model, self.num_ctx = model, num_ctx
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "cut_at_max_tokens": 0}

    def generate_response(self, messages, response_format=None, tools=None, tool_choice="auto", **kwargs):
        json_mode = isinstance(response_format, dict) and response_format.get("type") == "json_object"
        d = _post(self.model, messages, self.MAX_TOKENS, self.num_ctx, json_mode=json_mode)
        self.usage["input_tokens"] += d["input_tokens"]
        self.usage["output_tokens"] += d["output_tokens"]
        self.usage["calls"] += 1
        self.usage["cut_at_max_tokens"] += d["done_reason"] == "length"
        return d["text"]


def ingest_question(question: dict, state_dir: Path, model: str, num_ctx: int, limit_sessions: int | None = None) -> dict:
    """Build one question's memory store with the LOCAL model doing mem0's
    extraction. Resumable: a finished question leaves <qid>.ingested.json and
    is skipped; an unfinished store is rebuilt from scratch. A session whose
    extraction fails (context overflow, server error) is counted, not hidden."""
    from .shelf import _memory_for, session_messages

    qid = question["question_id"]
    marker = state_dir / f"{qid}.ingested.json"
    if marker.exists():
        return json.load(open(marker))
    hist = state_dir / f"{qid}.history.db"
    shutil.rmtree(state_dir / qid, ignore_errors=True)  # partial store from an interrupted run
    hist.unlink(missing_ok=True)

    m = _memory_for(qid, state_dir, history_db_path=str(hist))
    llm = LocalLLM(model, num_ctx)
    m.llm = llm  # mem0 built an anthropic client it will never use
    t0, stored, failed, fed = time.time(), 0, [], 0
    sessions = list(zip(question["haystack_dates"], question["haystack_sessions"]))[:limit_sessions]
    for i, (date, session) in enumerate(sessions):
        messages = session_messages(session)
        if not messages:
            continue
        fed += 1
        try:
            r = m.add(messages, user_id=qid, metadata={"session_date": date})
            stored += len(r.get("results", []))
        except Exception as e:  # recorded per session; the run goes on
            failed.append({"session_index": i, "error": f"{type(e).__name__}: {e}"[:300]})
    m.close() if hasattr(m, "close") else None
    stats = {
        "question_id": qid,
        "sessions_fed": fed,
        "sessions_failed": failed,
        "memories_stored": stored,
        "ingest_input_tokens": llm.usage["input_tokens"],
        "ingest_output_tokens": llm.usage["output_tokens"],
        "ingest_calls": llm.usage["calls"],
        "ingest_cut_at_max_tokens": llm.usage["cut_at_max_tokens"],
        "ingest_seconds": round(time.time() - t0),
        "ingest_model": model,
        "complete": limit_sessions is None,
    }
    if limit_sessions is None:
        with open(marker, "w") as f:
            json.dump(stats, f, indent=1)
    return stats


def _answer(question: dict, anchor: str, model: str, num_ctx: int, mem0_dir: Path | None) -> dict:
    """Build the anchor prompt, shrinking the history budget until the real
    (server-counted) prompt fits num_ctx. Returns the call result + bookkeeping."""
    if anchor == "shelf_mem0":
        from .shelf import SHELF_SYSTEM, _memory_for, ingest_usage, retrieve_prompt

        before = ingest_usage()["calls"]
        m = _memory_for(question["question_id"], mem0_dir)
        prompt, retrieved = retrieve_prompt(question, m)
        if ingest_usage()["calls"] != before:
            raise RuntimeError("mem0 made an LLM call during retrieval — this run must not ingest")
        resp = chat(model, SHELF_SYSTEM, prompt, MAX_TOKENS, num_ctx)
        return {**resp, "dropped_sessions": 0, "shelf": {"memories_retrieved": retrieved}}

    budget = num_ctx - MAX_TOKENS - MARGIN_TOKENS  # in the 4-chars/token estimate
    while True:
        prompt, dropped = build_prompt(question, anchor, budget_tokens=budget)
        try:
            resp = chat(model, SYSTEM, prompt, MAX_TOKENS, num_ctx)
        except ContextOverflow:
            if anchor == "floor" or budget < 2000:
                raise
            budget = int(budget * 0.9)  # estimate undercounted real tokens: drop more
            continue
        return {
            **resp,
            "dropped_sessions": dropped,
            "est_prompt_tokens": len(prompt) // CHARS_PER_TOKEN_EST,
        }


def run_question(question: dict, anchor: str, model: str, num_ctx: int, mem0_dir: Path | None) -> dict:
    a = _answer(question, anchor, model, num_ctx, mem0_dir)
    j = chat(model, None, build_judge_prompt(question, a["text"]), JUDGE_MAX_TOKENS, num_ctx)
    return {
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "anchor": anchor,
        "model_answer": a["text"],
        "answer_done_reason": a["done_reason"],
        "judge_output": j["text"],
        "correct": is_correct(j["text"]),
        "input_tokens": a["input_tokens"],
        "output_tokens": a["output_tokens"],
        "judge_input_tokens": j["input_tokens"],
        "judge_output_tokens": j["output_tokens"],
        "dropped_sessions": a["dropped_sessions"],
        "total_sessions": len(question["haystack_sessions"]),
        "answer_seconds": a["seconds"],
        **({"est_prompt_tokens": a["est_prompt_tokens"]} if "est_prompt_tokens" in a else {}),
        **({"shelf": a["shelf"]} if "shelf" in a else {}),
    }


def _server_facts(model: str) -> dict:
    ver = _http.get(f"{HOST}/api/version").json().get("version")
    det = _http.post(f"{HOST}/api/show", json={"model": model}).json().get("details", {})
    return {
        "runtime": f"ollama {ver}",
        "parameter_size": det.get("parameter_size"),
        "quantization": det.get("quantization_level"),
    }


def _slug(model: str) -> str:
    return model.replace(":", "-").replace("/", "-")


def rejudge(paths: list[str], model: str, num_ctx: int) -> None:
    """Re-judge the answers in existing audit logs with the local judge and
    report agreement with the verdicts recorded there."""
    by_id = {x["question_id"]: x for x in data.load()}
    rows, t0 = [], time.time()
    for p in paths:
        log = json.load(open(p))
        for r in log["results"]:
            q = by_id[r["question_id"]]
            j = chat(model, None, build_judge_prompt(q, r["model_answer"]), JUDGE_MAX_TOKENS, num_ctx)
            rows.append({
                "source_log": Path(p).name,
                "question_id": r["question_id"],
                "question_type": r["question_type"],
                "recorded_judge": log["summary"].get("judge_model"),
                "recorded_correct": r["correct"],
                "local_judge_output": j["text"],
                "local_correct": is_correct(j["text"]),
            })
    agree = sum(r["recorded_correct"] == r["local_correct"] for r in rows)
    summary = {
        "kind": "judge_agreement",
        "local_judge_model": model,
        **_server_facts(model),
        "n": len(rows),
        "agreement": round(agree / len(rows), 4),
        "agree": agree,
        "local_yes_recorded_no": sum(r["local_correct"] and not r["recorded_correct"] for r in rows),
        "local_no_recorded_yes": sum(r["recorded_correct"] and not r["local_correct"] for r in rows),
        "wall_seconds": round(time.time() - t0),
    }
    out = RUNS / f"local_{_slug(model)}_judge_agreement_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump({"summary": summary, "results": rows}, f, indent=1)
    print(json.dumps(summary, indent=2))
    print(f"audit log: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", choices=["floor", "ceiling", "shelf_mem0"])
    ap.add_argument("--slice", choices=["dev20", "dev"], default="dev20")
    ap.add_argument("--model", required=True)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--mem0-state", help="per-question mem0 store dir (shelf_mem0)")
    ap.add_argument(
        "--ingest",
        action="store_true",
        help="shelf_mem0: build the memories with the local model (resumes into --mem0-state if given)",
    )
    ap.add_argument("--rejudge", nargs="+", help="audit logs whose answers to re-judge locally")
    args = ap.parse_args()

    RUNS.mkdir(exist_ok=True)
    if args.rejudge:
        return rejudge(args.rejudge, args.model, args.num_ctx)
    if not args.anchor:
        ap.error("--anchor is required unless --rejudge is given")

    dev, _test = data.carve(data.load())  # test split is never touched from this module
    questions = {"dev20": data.cost_subsample(dev), "dev": dev}[args.slice]

    mem0_dir, tmp, ingest_stats = None, None, None
    if args.anchor == "shelf_mem0":
        if not args.mem0_state and not args.ingest:
            ap.error("shelf_mem0 needs --mem0-state (reuse a store) or --ingest (build one locally)")
        os.environ.setdefault("ANTHROPIC_API_KEY", "unused-retrieval-only")
        from .shelf import _patch_shared_embedder

        _patch_shared_embedder()
        if args.ingest:
            src = (
                Path(args.mem0_state)
                if args.mem0_state
                else RUNS / "mem0_state" / f"local_{_slug(args.model)}_{args.slice}_{time.strftime('%Y%m%d_%H%M%S')}"
            )
            if src.exists() and not src.name.startswith("local_"):
                raise SystemExit(f"refusing to ingest into {src.name}: not a local_* store")
            src.mkdir(parents=True, exist_ok=True)
            print(f"ingesting with {args.model} into {src}", flush=True)
            ingest_stats = []
            for i, q in enumerate(questions, 1):
                st = ingest_question(q, src, args.model, args.num_ctx)
                ingest_stats.append(st)
                print(
                    f"  ingest [{i}/{len(questions)}] {st['question_id']} sessions={st['sessions_fed']}"
                    f" failed={len(st['sessions_failed'])} memories={st['memories_stored']}"
                    f" in={st['ingest_input_tokens']} out={st['ingest_output_tokens']} {st['ingest_seconds']}s",
                    flush=True,
                )
        else:
            src = Path(args.mem0_state)
        missing = [q["question_id"] for q in questions if not (src / q["question_id"]).is_dir()]
        if missing:
            raise SystemExit(f"mem0 state missing for: {missing}")
        tmp = tempfile.mkdtemp(prefix="engram_mem0_copy_")
        mem0_dir = Path(tmp) / src.name
        shutil.copytree(src, mem0_dir)  # answering never opens the original store

    print(f"anchor={args.anchor} slice={args.slice} n={len(questions)} model={args.model} num_ctx={args.num_ctx}")
    t0 = time.time()
    results = []
    try:
        for i, q in enumerate(questions, 1):
            r = run_question(q, args.anchor, args.model, args.num_ctx, mem0_dir)
            results.append(r)
            print(
                f"  [{i}/{len(questions)}] {r['question_id']} {'OK ' if r['correct'] else 'no '}"
                f" in={r['input_tokens']} dropped={r['dropped_sessions']}/{r['total_sessions']}"
                f" {r['answer_seconds']}s",
                flush=True,
            )
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    n = len(results)
    by_type: dict[str, list[bool]] = {}
    for r in results:
        by_type.setdefault(r["question_type"], []).append(r["correct"])
    tok_in = sum(r["input_tokens"] for r in results)
    summary = {
        "anchor": args.anchor,
        "slice": args.slice,
        "n": n,
        "pinned_config": False,
        "model": args.model,
        "judge_model": args.model,
        **_server_facts(args.model),
        "num_ctx": args.num_ctx,
        "thinking": False,
        "accuracy": round(sum(r["correct"] for r in results) / n, 4),
        "accuracy_by_type": {t: round(sum(v) / len(v), 4) for t, v in sorted(by_type.items())},
        "mean_input_tokens_per_q": round(tok_in / n),
        "total_input_tokens": tok_in,
        "total_output_tokens": sum(r["output_tokens"] for r in results),
        "judge_tokens": sum(r["judge_input_tokens"] + r["judge_output_tokens"] for r in results),
        "cost_usd": 0.0,
        "wall_seconds": round(time.time() - t0),
        "truncated_questions": sum(1 for r in results if r["dropped_sessions"]),
        "mean_dropped_session_fraction": round(
            sum(r["dropped_sessions"] / r["total_sessions"] for r in results) / n, 3
        ),
        "answers_cut_at_max_tokens": sum(1 for r in results if r["answer_done_reason"] == "length"),
        **(
            {
                "mem0_state_source": src.name,
                "mem0_ingestion": (
                    f"built locally by {args.model}"
                    if ingest_stats
                    else "reused from pinned run (claude-sonnet-4-6); not re-run here"
                ),
            }
            if args.anchor == "shelf_mem0"
            else {}
        ),
        **(
            {
                "ingest_input_tokens": sum(x["ingest_input_tokens"] for x in ingest_stats),
                "ingest_output_tokens": sum(x["ingest_output_tokens"] for x in ingest_stats),
                "ingest_calls": sum(x["ingest_calls"] for x in ingest_stats),
                "ingest_wall_s": sum(x["ingest_seconds"] for x in ingest_stats),
                "ingest_cost_usd": 0.0,
                "ingest_sessions_failed": sum(len(x["sessions_failed"]) for x in ingest_stats),
                "ingest_cut_at_max_tokens": sum(x["ingest_cut_at_max_tokens"] for x in ingest_stats),
                "memories_stored_total": sum(x["memories_stored"] for x in ingest_stats),
            }
            if ingest_stats
            else {}
        ),
    }
    out = RUNS / f"local_{_slug(args.model)}_{args.anchor}_{args.slice}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump(
            {"summary": summary, "results": results, **({"ingest": ingest_stats} if ingest_stats else {})},
            f,
            indent=1,
        )
    print(json.dumps(summary, indent=2))
    print(f"audit log: {out}")


if __name__ == "__main__":
    main()
