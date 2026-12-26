"""Load multiple-choice questions and shuffle their options deterministically."""
from __future__ import annotations

import random

LETTERS = "ABCDEFGHIJ"


def _normalize(dataset: str, ex: dict, idx: int) -> dict | None:
    if dataset in ("arc_easy", "arc_challenge"):
        labels = list(ex["choices"]["label"])
        if ex["answerKey"] not in labels:
            return None
        return {
            "qid": f"{dataset}-{ex['id']}",
            "question": ex["question"],
            "options": list(ex["choices"]["text"]),
            "correct": labels.index(ex["answerKey"]),
        }
    if dataset == "mmlu":
        return {
            "qid": f"mmlu-{ex.get('subject', 'x')}-{idx}",
            "question": ex["question"],
            "options": list(ex["choices"]),
            "correct": int(ex["answer"]),
        }
    if dataset == "mmlu_pro":
        return {
            "qid": f"mmlupro-{ex['question_id']}",
            "question": ex["question"],
            "options": list(ex["options"]),
            "correct": int(ex["answer_index"]),
        }
    raise ValueError(f"Unknown dataset {dataset}")


def _load_raw(dataset: str):
    from datasets import load_dataset

    if dataset == "arc_easy":
        return load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    if dataset == "arc_challenge":
        return load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    if dataset == "mmlu":
        return load_dataset("cais/mmlu", "all", split="test")
    if dataset == "mmlu_pro":
        return load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    raise ValueError(f"Unknown dataset {dataset}")


def shuffle_options(q: dict, rng: random.Random) -> dict:
    order = list(range(len(q["options"])))
    rng.shuffle(order)
    return {
        **q,
        "options": [q["options"][i] for i in order],
        "correct": order.index(q["correct"]),
    }


def load_questions(dataset: str, n: int, n_fewshot: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Return (questions, fewshot_examples); disjoint, options shuffled, 2..10 options."""
    raw = _load_raw(dataset)
    rng = random.Random(seed)
    idxs = list(range(len(raw)))
    rng.shuffle(idxs)
    out: list[dict] = []
    for i in idxs:
        q = _normalize(dataset, raw[i], i)
        if q is None or not (2 <= len(q["options"]) <= len(LETTERS)):
            continue
        out.append({**shuffle_options(q, rng), "source": dataset})
        if len(out) >= n + n_fewshot:
            break
    if len(out) < n + n_fewshot:
        raise ValueError(f"Only {len(out)} usable questions in {dataset}")
    return out[n_fewshot:], out[:n_fewshot]
