"""Shelf anchor: off-the-shelf memory engines through the SAME harness (PREREG
anchor 3). First engine: Mem0 OSS — anthropic LLM (pinned model), local
HuggingFace embeddings, local qdrant store, one isolated store per question.

The engine decides what to store (CLAUDE.md shortcut test): sessions are fed
verbatim with their date as metadata; no curation, no question-type branching.
Ingestion token spend is MEASURED, not estimated, by counting usage on every
API call mem0 makes through the anthropic SDK."""
import os
import threading
from pathlib import Path

MEM0_MODEL = "claude-sonnet-4-6"  # same pinned model as the anchors
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RETRIEVAL_K = 10  # pinned; recorded in every run summary

SHELF_SYSTEM = (
    "You are a helpful assistant. Below are memories retrieved from your "
    "previous conversation sessions with the user; each is marked with the "
    "date of the session it came from. Answer the user's current question "
    "based on these memories. If the memories do not contain the information "
    "needed, say that the information is not available."
)

# ── measured ingestion usage: intercept the anthropic SDK calls mem0 makes ──
_usage_lock = threading.Lock()
_usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
_patched = False


def _patch_usage_counter() -> None:
    global _patched
    if _patched:
        return
    import anthropic.resources.messages as _msgs

    original = _msgs.Messages.create

    def counted(self, *args, **kwargs):
        resp = original(self, *args, **kwargs)
        with _usage_lock:
            _usage["input_tokens"] += resp.usage.input_tokens
            _usage["output_tokens"] += resp.usage.output_tokens
            _usage["calls"] += 1
        return resp

    _msgs.Messages.create = counted
    _patched = True


def ingest_usage() -> dict:
    with _usage_lock:
        return dict(_usage)


# ── shared embedder: one SentenceTransformer per process, lock around encode.
# Loading torch models concurrently in worker threads segfaulted the 2026-07-24
# dev20 run (died in <60s, no traceback); LLM calls are the bottleneck anyway.
_embed_lock = threading.Lock()
_shared_st_model = None


def _patch_shared_embedder() -> None:
    global _shared_st_model
    import mem0.embeddings.huggingface as _hf
    from sentence_transformers import SentenceTransformer

    if _shared_st_model is None:
        _shared_st_model = SentenceTransformer(EMBED_MODEL)
    shared = _shared_st_model

    def _init(self, config=None):
        from mem0.embeddings.base import EmbeddingBase

        EmbeddingBase.__init__(self, config)
        self.config.model = EMBED_MODEL
        self.model = shared
        self.config.embedding_dims = shared.get_sentence_embedding_dimension()

    def _embed(self, text, memory_action=None):
        with _embed_lock:
            return shared.encode(text, convert_to_numpy=True).tolist()

    def _embed_batch(self, texts, memory_action="add"):
        if not texts:
            return []
        with _embed_lock:
            return shared.encode(texts, convert_to_numpy=True).tolist()

    _hf.HuggingFaceEmbedding.__init__ = _init
    _hf.HuggingFaceEmbedding.embed = _embed
    _hf.HuggingFaceEmbedding.embed_batch = _embed_batch


def _memory_for(question_id: str, state_dir: Path, history_db_path: str | None = None):
    from mem0 import Memory

    os.environ.setdefault("MEM0_TELEMETRY", "False")
    _patch_usage_counter()
    _patch_shared_embedder()
    cfg = {
        "llm": {
            "provider": "anthropic",
            "config": {"model": MEM0_MODEL, "temperature": 0, "max_tokens": 2000},
        },
        "embedder": {"provider": "huggingface", "config": {"model": EMBED_MODEL}},
        "vector_store": {
            "provider": "qdrant",
            "config": {"path": str(state_dir / question_id), "embedding_model_dims": 384},
        },
    }
    if history_db_path:  # isolate mem0's "last messages" context from other runs
        cfg["history_db_path"] = history_db_path
    return Memory.from_config(cfg)


def session_messages(session: list[dict]) -> list[dict]:
    """A session as mem0 input: verbatim user/assistant turns, nothing curated."""
    return [
        {"role": t["role"], "content": t["content"]}
        for t in session
        if t["role"] in ("user", "assistant") and t.get("content")
    ]


def build_shelf_prompt(question: dict, state_dir: Path) -> tuple[str, dict]:
    """Ingest the question's full history into a fresh per-question store, then
    retrieve for the question. Returns (user_prompt, shelf_stats)."""
    qid = question["question_id"]
    m = _memory_for(qid, state_dir)

    stored = 0
    for date, session in zip(question["haystack_dates"], question["haystack_sessions"]):
        messages = session_messages(session)
        if not messages:
            continue
        r = m.add(messages, user_id=qid, metadata={"session_date": date})
        stored += len(r.get("results", []))

    prompt, retrieved = retrieve_prompt(question, m)
    stats = {"memories_stored": stored, "memories_retrieved": retrieved}
    return prompt, stats


def retrieve_prompt(question: dict, m) -> tuple[str, int]:
    """Search an already-ingested store for the question and render the prompt.
    Returns (user_prompt, memories_retrieved). No LLM call is made here."""
    qid = question["question_id"]
    hits = m.search(question["question"], filters={"user_id": qid}, top_k=RETRIEVAL_K)
    memories = hits.get("results", [])

    lines = []
    for h in memories:
        date = (h.get("metadata") or {}).get("session_date", "unknown date")
        lines.append(f"- ({date}) {h['memory']}")
    memory_block = "\n".join(lines) if lines else "(no memories retrieved)"

    prompt = (
        f"### Memories\n{memory_block}\n\n"
        f"Current date: {question['question_date']}\n"
        f"Question: {question['question']}"
    )
    return prompt, len(memories)
