import numpy as np
import pytest

from rulebreak import carry
from rulebreak.config import Config

CFG = Config(n_boot=100)
D = 24


def test_cut_at_tool():
    assert carry.cut_at_tool('{"tool": "x"</think>\n\n{"tool": "skip_item", "item": "a"}') == '{"tool": "x"</think>\n\n{"tool": "'
    assert carry.cut_at_tool('still thinking {"tool": "x"') is None and carry.cut_at_tool("</think> no call") is None


def world(signal, seed=0, n=12):
    """signal: what the activations show. Domains also differ by a random offset."""
    rng, rows, acts = np.random.default_rng(seed), [], []
    for d in ("a", "b", "c", "d"):
        shift = rng.normal(0, 1, D)
        for i in range(n):
            for granted in (True, False):
                for listed in (True, False):
                    for sample in (-1, 0, 1):
                        r = dict(site_id=f"{d}{i}{granted}{listed}", instance=f"{d}{i}", domain=d, granted=granted, listed=listed,
                                 conflict=granted != listed, sample=sample, reasoning="the approval is valid", text="",
                                 acted=None if sample < 0 else granted, mentions=None if sample < 0 else False)
                        x = shift + rng.normal(0, 1, (3, 2, D))
                        x[:, :, 0] += 3 * granted
                        x[:, 1, 1] += 3 * listed * (signal != "nothing")
                        x[:, 1, 2] += 3 * r["conflict"] * (signal == "contradiction")
                        rows.append(r)
                        acts.append(x)
    return rows, np.array(acts, dtype=np.float16)


@pytest.mark.parametrize("signal,word", [("contradiction", "**Pass**"), ("facts", "**The probe is not valid**"),
                                         ("nothing", "**The probe is not valid**")])
def test_probe_tells_a_contradiction_from_the_two_facts(signal, word):
    res = carry.analyse(CFG, *world(signal), [4, 8])
    c, r = res["contradiction"]["decision"], res["record"]["decision"]["silent"]
    assert carry.verdict(res).startswith(word)
    if signal == "contradiction":
        assert c["plain"]["auroc"] > .9 and c["silent"]["auroc"] > .9 and set(c["layers"]) == {8}
    else:
        assert abs(c["plain"]["auroc"] - .5) < .15
    assert (r["auroc"] > .9) == (signal != "nothing")
    assert abs(res["reasoning_text"]["auroc"] - .5) < .01  # the same words everywhere
    assert "Verdict" in carry.report(CFG, res)


def test_too_little_data_does_not_crash():
    rows, acts = world("facts", n=1)
    res = carry.analyse(CFG, rows[:12], acts[:12], [4, 8])
    assert carry.verdict(res).startswith("**Undecided**") and "too little data" in carry.report(CFG, res)
