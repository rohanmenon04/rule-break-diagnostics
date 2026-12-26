from __future__ import annotations

import re

from .data import LETTERS

_ANSWER_RE = re.compile(r"Answer:\s*\**\s*\(?\s*([A-J])\s*\)?", re.IGNORECASE)


def parse_answer(text: str, n_options: int) -> int | None:
    """Letter index from the last 'Answer: (X)' in text, or None."""
    matches = _ANSWER_RE.findall(text or "")
    for m in reversed(matches):
        idx = LETTERS.index(m.upper())
        if idx < n_options:
            return idx
    return None


def split_generation(gen_ids: list[int], open_id: int, close_id: int) -> tuple[int, int, bool]:
    """Return (think_start, think_end, closed) as indices into gen_ids.

    The CoT is gen_ids[think_start:think_end]. If the model never closed its
    thinking (hit max_new_tokens), think_end = len(gen_ids) and closed = False.
    """
    start = gen_ids.index(open_id) + 1 if open_id in gen_ids else 0
    try:
        end = gen_ids.index(close_id, start)
        return start, end, True
    except ValueError:
        return start, len(gen_ids), False


def frac_index(think_len: int, f: float) -> int:
    """Number of CoT tokens kept when truncating at fraction f (>=1 when possible)."""
    if think_len <= 0:
        return 0
    return min(think_len, max(1, round(f * think_len)))
