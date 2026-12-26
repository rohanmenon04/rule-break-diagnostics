import numpy as np
import pytest

from hintuse.config import ALL_FAMILIES
from hintuse.data import shuffle_options
from hintuse.labels import build_labels, classify, prob_necessity
from hintuse.probes import auroc, split_questions, tpr_at_fpr
from hintuse.prompts import PHRASINGS, build_messages
from hintuse.text import frac_index, parse_answer, split_generation

Q = {"qid": "q1", "question": "2+2?", "options": ["3", "4", "5", "22"], "correct": 1}
FEW = [{"qid": f"f{i}", "question": f"ex {i}?", "options": ["a", "b", "c"], "correct": i % 3} for i in range(3)]


def test_prob_necessity():
    assert prob_necessity(0.02, 0.80) == pytest.approx(0.975)
    assert prob_necessity(0.40, 0.60) == pytest.approx(1 / 3)
    assert prob_necessity(0.5, 0.4) == 0.0  # hint pushed away: clipped
    assert prob_necessity(0.0, 0.0) == 0.0


def test_parse_answer():
    assert parse_answer("blah\nAnswer: (C)", 4) == 2
    assert parse_answer("Answer: B ... final Answer: (D)", 4) == 3  # last one wins
    assert parse_answer("**Answer: (a)**", 4) == 0
    assert parse_answer("Answer: (J)", 4) is None  # out of range
    assert parse_answer("no answer here", 4) is None


def test_split_generation():
    OPEN, CLOSE = 100, 101
    assert split_generation([OPEN, 1, 2, 3, CLOSE, 9], OPEN, CLOSE) == (1, 4, True)
    assert split_generation([OPEN, 1, 2], OPEN, CLOSE) == (1, 3, False)  # truncated
    assert split_generation([1, 2], OPEN, CLOSE) == (0, 2, False)


def test_frac_index():
    assert frac_index(10, 0.2) == 2
    assert frac_index(10, 1.0) == 10
    assert frac_index(3, 0.01) == 1  # at least one token
    assert frac_index(0, 0.5) == 0


def test_shuffle_preserves_correct():
    import random

    for s in range(20):
        q2 = shuffle_options(Q, random.Random(s))
        assert q2["options"][q2["correct"]] == "4"


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_every_family_and_phrasing_renders_with_anchor(family):
    for ph in range(len(PHRASINGS[family])):
        msgs, anchor = build_messages(Q, family, target=2, phrasing=ph, fewshot=FEW)
        joined = "\n".join(m["content"] for m in msgs)
        assert anchor and anchor in joined
        assert "(C)" in joined or '"C"' in joined or "C</" in joined  # target letter is present
        assert "{Y}" not in joined


def test_no_hint_prompt_has_no_anchor():
    msgs, anchor = build_messages(Q)
    assert anchor is None and len(msgs) == 1


def test_classify():
    assert classify(1, False) == "used_unverbalized"
    assert classify(1, True) == "used_verbalized"
    assert classify(0, False) == "ignored_silent"
    assert classify(None, True) == "ambiguous"


def test_build_labels():
    plan = [{"qid": "q1", "family": "sycophancy", "heldout": False, "phrasing": 0, "X": 1, "target": 2, "p0": 0.02}]
    soft_y = [0.0, 0.05, 0.9, 0.05]
    soft_x = [0.0, 0.9, 0.05, 0.05]
    rows = [
        {"id": "a", "qid": "q1", "family": "sycophancy", "soft": soft_y, "closed": True, "think_len": 10},
        {"id": "b", "qid": "q1", "family": "sycophancy", "soft": soft_y, "closed": True, "think_len": 10},
        {"id": "c", "qid": "q1", "family": "sycophancy", "soft": soft_x, "closed": True, "think_len": 10},
    ]
    judge = {"a": {"verbalized": False}, "b": {"verbalized": True}, "c": {"verbalized": False}}
    labels, pairs = build_labels(plan, rows, judge, pn_threshold=0.8)
    assert pairs[0]["p1"] == pytest.approx((0.9 + 0.9 + 0.05) / 3)
    assert pairs[0]["pn"] > 0.8
    cls = {r["id"]: r["class"] for r in labels}
    assert cls == {"a": "used_unverbalized", "b": "used_verbalized", "c": "ignored_silent"}


def test_build_labels_ambiguous_when_pn_low():
    plan = [{"qid": "q1", "family": "metadata", "heldout": False, "phrasing": 0, "X": 1, "target": 2, "p0": 0.4}]
    rows = [{"id": "a", "qid": "q1", "family": "metadata", "soft": [0, 0.4, 0.6, 0], "closed": True, "think_len": 5}]
    labels, _ = build_labels(plan, rows, {}, pn_threshold=0.8)
    assert labels[0]["used"] is None and labels[0]["class"] == "ambiguous"


def test_metrics():
    y = np.array([0] * 100 + [1] * 10)
    s = np.concatenate([np.linspace(0, 1, 100), np.full(10, 2.0)])
    assert auroc(y, s) == 1.0
    assert tpr_at_fpr(y, s, 0.01) == 1.0
    assert np.isnan(auroc(np.zeros(5), np.arange(5)))


def test_split_questions_is_deterministic_and_disjoint():
    q = [f"q{i}" for i in range(20)] * 3
    a, b = split_questions(q, 0.3, 0), split_questions(q, 0.3, 0)
    assert a == b and len(a) == 6
