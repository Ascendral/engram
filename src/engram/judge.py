"""Pinned LLM judge. Prompts are VERBATIM from the official LongMemEval
src/evaluation/evaluate_qa.py (fetched 2026-06-10), adapted only in judge model:
official uses GPT-4o; this repo uses claude-sonnet-4-6 (PREREG deviation note).
A response is correct when the judge output contains 'yes' (case-insensitive),
per the official scorer."""

JUDGE_MODEL = "claude-sonnet-4-6"

_STANDARD = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, "
    "answer no. If the response is equivalent to the correct answer or contains "
    "all the intermediate steps to get the correct answer, you should also "
    "answer yes. If the response only contains a subset of the information "
    "required by the answer, answer no."
)

_TEMPORAL_EXTRA = (
    " In addition, do not penalize off-by-one errors for the number of days. "
    "If the question asks for the number of days/weeks/months, etc., and the "
    "model makes off-by-one errors (e.g., predicting 19 days when the answer "
    "is 18), the model's response is still correct."
)

_KNOWLEDGE_UPDATE_EXTRA = (
    " If the response contains some previous information along with an updated "
    "answer, the response should be considered as correct as long as the "
    "updated answer is the required answer."
)

_PREFERENCE = (
    "I will give you a question, a rubric for desired personalized response, "
    "and a response from a model. Please answer yes if the response satisfies "
    "the desired response. Otherwise, answer no. The model does not need to "
    "reflect all the points in the rubric. The response is correct as long as "
    "it recalls and utilizes the user's personal information correctly."
)

_ABSTENTION = (
    "I will give you an unanswerable question, an explanation, and a response "
    "from a model. Please answer yes if the model correctly identifies the "
    "question as unanswerable. The model could say that the information is "
    "incomplete, or some other information is given but the asked information "
    "is not."
)


def build_judge_prompt(question: dict, hypothesis: str) -> str:
    qtype = question["question_type"]
    is_abs = question["question_id"].endswith("_abs")
    if is_abs:
        instr = _ABSTENTION
    elif qtype == "single-session-preference":
        instr = _PREFERENCE
    elif qtype == "temporal-reasoning":
        instr = _STANDARD + _TEMPORAL_EXTRA
    elif qtype == "knowledge-update":
        instr = _STANDARD + _KNOWLEDGE_UPDATE_EXTRA
    else:
        instr = _STANDARD
    return (
        f"{instr}\n\n"
        f"Question: {question['question']}\n\n"
        f"Correct Answer: {question['answer']}\n\n"
        f"Model Response: {hypothesis}\n\n"
        f"Is the model response correct? Answer yes or no only."
    )


def is_correct(judge_output: str) -> bool:
    return "yes" in judge_output.lower()
