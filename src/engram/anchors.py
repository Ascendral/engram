"""Anchor prompt construction. Floor = final session only; ceiling = full
history with the PREREG truncation rule (drop oldest whole sessions to fit
the 180k-token budget, estimated at 4 chars/token, drops recorded)."""

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1024
CONTEXT_BUDGET_TOKENS = 180_000
CHARS_PER_TOKEN_EST = 4

SYSTEM = (
    "You are a helpful assistant. Below are transcripts of your previous "
    "conversation sessions with the user, each marked with its date. Answer "
    "the user's current question based on these past conversations. If the "
    "past conversations do not contain the information needed, say that the "
    "information is not available."
)


def _render_session(date: str, session: list[dict]) -> str:
    lines = [f"### Session ({date})"]
    for turn in session:
        lines.append(f"{turn['role'].upper()}: {turn['content']}")
    return "\n".join(lines)


def build_prompt(
    question: dict, anchor: str, budget_tokens: int = CONTEXT_BUDGET_TOKENS
) -> tuple[str, int]:
    """Returns (user_prompt, dropped_sessions). budget_tokens defaults to the
    PREREG-pinned budget; only non-pinned runs (local_eval) pass another value."""
    sessions = list(zip(question["haystack_dates"], question["haystack_sessions"]))
    if anchor == "floor":
        sessions = sessions[-1:]
    elif anchor != "ceiling":
        raise ValueError(f"unknown anchor: {anchor}")

    question_block = (
        f"\n\nCurrent date: {question['question_date']}\n"
        f"Question: {question['question']}"
    )
    dropped = 0
    while True:
        history = "\n\n".join(_render_session(d, s) for d, s in sessions)
        prompt = history + question_block
        if len(prompt) // CHARS_PER_TOKEN_EST <= budget_tokens or len(sessions) <= 1:
            return prompt, dropped
        sessions = sessions[1:]  # drop oldest whole session (PREREG rule)
        dropped += 1
