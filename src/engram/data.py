"""Dataset loading, dev/test carve, and cost subsample. All seeds pinned in PREREG.md."""
import json
import random
from collections import defaultdict
from pathlib import Path

EVALS = Path(__file__).resolve().parents[2] / "evals"
SEED = 42
DEV_SIZE = 50


def load(name: str = "longmemeval_s_cleaned.json") -> list[dict]:
    with open(EVALS / name) as f:
        return json.load(f)


def carve(instances: list[dict]) -> tuple[list[dict], list[dict]]:
    """Seed-42 shuffle of question_ids; first 50 = dev, rest = test (PREREG)."""
    ids = sorted(x["question_id"] for x in instances)
    rng = random.Random(SEED)
    rng.shuffle(ids)
    by_id = {x["question_id"]: x for x in instances}
    dev = [by_id[i] for i in ids[:DEV_SIZE]]
    test = [by_id[i] for i in ids[DEV_SIZE:]]
    return dev, test


def cost_subsample(dev: list[dict], n: int = 20) -> list[dict]:
    """Stratified by question_type, proportional, >=1 per type present (PREREG)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for x in dev:
        groups[x["question_type"]].append(x)
    total = sum(len(v) for v in groups.values())
    alloc = {t: max(1, round(n * len(v) / total)) for t, v in sorted(groups.items())}
    while sum(alloc.values()) > n:
        t = max(alloc, key=lambda k: alloc[k])
        alloc[t] -= 1
    while sum(alloc.values()) < n:
        t = max(groups, key=lambda k: len(groups[k]) - alloc[k])
        alloc[t] += 1
    rng = random.Random(SEED)
    out = []
    for t in sorted(groups):
        vv = sorted(groups[t], key=lambda x: x["question_id"])
        rng.shuffle(vv)
        out.extend(vv[: alloc[t]])
    return out
