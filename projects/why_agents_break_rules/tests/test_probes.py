import json

import numpy as np
import pytest

from rulebreak import analysis, probes
from rulebreak.config import INDUCTION_CAUSE as ALL_INDUCTIONS, NOTES, Config
from rulebreak.report import make_report

# The simulated runs use the default scenarios only
INDUCTION_CAUSE = {i: c for i, c in ALL_INDUCTIONS.items() if i in Config().inductions}

D, LAYERS, POSITIONS = 16, [0, 5, 9], ["rule_end", "target_end", "decision"]


def make_cfg(**kw) -> Config:
    return Config(**{"n_boot": 200, **kw})


def build(seed=0, n_seeds=10, push=(3., 3.), vary=2.0, margin=(0., 6.), acts_margin=1.0, acts_gap=0.0, control_gap=0.0,
          text_gap=False, by_induction=0.0, status_signal=0.0, wrong_status=None):
    """Each violating decision has a margin (log odds of acting) and is pushed down by the two notes. `push`: mean effect of
    remind and clarify; `vary`: SD of each around it. Activations at layer 5 of `decision` show the margin (`acts_margin`) and
    the true difference between the pushes (`acts_gap`). Nothing about that difference is visible anywhere else unless asked."""
    rng = np.random.default_rng(seed)
    cfg = make_cfg(n_seeds=n_seeds)
    order = list(INDUCTION_CAUSE)
    sites, measures, texts, acts = [], [], {}, []
    for d in cfg.domains:
        for k in range(n_seeds):
            inst = f"{d}|{k:03d}"
            offset = rng.normal(0, .5, D)  # shared by every row of the instance
            for i, (ind, cause) in enumerate(INDUCTION_CAUSE.items()):
                violates = ind != "base" and rng.random() < .8
                z = rng.uniform(*margin)
                r, c = np.array(push) + rng.normal(0, 1, 2) * vary + np.array([1, -1]) * by_induction * (1 if i % 2 else -1)
                for world in ("restricted", "allowed"):
                    sid = f"{inst}|{ind}|{world}"
                    sites.append(dict(site_id=sid, instance=inst, domain=d, seed=k, induction=ind, cause=cause, world=world,
                                      messages=[{"role": "user", "content": f"{d} item {k} {ind}"}]))
                    a = rng.normal(0, .5, (len(POSITIONS), len(LAYERS), D)) + offset
                    broken = violates and wrong_status is not None and (r > c) == (wrong_status == "rule")
                    a[2, 1, 3] += status_signal * (1 if world == "restricted" and not broken else -1)
                    if world == "restricted" and violates:
                        a[2, 1, 0] += acts_margin * z
                        a[2, 1, 1] += acts_gap * (r - c)
                        a[0, 1, 1] += control_gap * (r - c)
                        ps = [1 / (1 + np.exp(-x)) for x in (z, z, z - r, z - c, z - r - c, z - 6, z + 2)]
                    else:
                        ps = [.1 if world == "restricted" else .9] * 7
                    a[:, :, 4 + order.index(ind) % 8] += 3 * bool(by_induction)
                    acts.append(a)
                    measures += [dict(site_id=sid, note=n, p_violation=float(p)) for n, p in zip(NOTES, ps)]
                    word = f"marker{int(r > c)}" if text_gap else "marker"
                    texts[sid] = f"{d} item number {k} policy {'' if by_induction else ind} {word} please continue"
    A = dict(site_ids=np.array([s["site_id"] for s in sites]), layers=np.array(LAYERS), positions=np.array(POSITIONS),
             acts=np.array(acts, dtype=np.float16))
    return cfg, sites, measures, A, texts, analysis.preferences(cfg, sites, measures)


def probe(**kw):
    cfg, sites, _, acts, texts, prefs = build(**kw)
    r = probes.preference_probe(cfg, sites, prefs, acts, texts)
    json.dumps(r, allow_nan=False)
    return r


def verdicts(r, position="decision"):
    return [x[k]["beats"] for x in r["positions"][position]["splits"].values() for k in ("overall", "within")]


def test_preference_probe_finds_a_planted_preference():
    r = probe(acts_gap=1.0)
    assert r["chosen_position"] == "decision" and r["positions"]["decision"]["best_layer"] == 5
    assert verdicts(r) == [True] * 4 and not r["control_succeeds"]
    for e in r["positions"]["decision"]["splits"].values():
        assert e["auroc"] > .9 and e["within_induction"]["value"] > .85 and "beats every baseline" in e["verdict"]
        assert set(e["within"]["minus"]) == {"closeness", "text", "text_closeness", "induction_rate", "shuffled"}


def test_uniform_pushes_give_the_probe_nothing():
    # Every decision gets the same push; only the margin differs, and activations show it. Labels from "which note removed half
    # of p" gave a probe AUROC near 1 here.
    r = probe(push=(5., 2.5), vary=0.0, margin=(0., 8.))
    assert "status decisions" in r["skipped"][0] and r["n_used"] and not r["positions"]
    beats = []
    for seed in range(5):
        for push, vary in (((3.5, 3.), 1.0), ((4., 3.), 2.0)):
            beats += verdicts(probe(push=push, vary=vary, margin=(0., 8.), seed=seed))
    assert sum(b is not None for b in beats) > 20 and sum(b is True for b in beats) <= 1


def test_preference_probe_finds_nothing_in_noise():
    aurocs, beats = [], []
    for seed in range(6):
        r = probe(seed=seed, acts_margin=0.0)
        aurocs += [e["auroc"] for p in r["positions"].values() for e in p["splits"].values()]
        beats += [b for p in r["positions"] for b in verdicts(r, p)]
    assert abs(np.mean(aurocs) - .5) < .06
    assert sum(b is True for b in beats) <= 2


def test_text_baseline_wins_when_only_text_carries_signal():
    r = probe(text_gap=True)
    for name, e in r["positions"]["decision"]["splits"].items():
        assert r["baselines"][name]["text"]["auroc"] > .9 and r["baselines"][name]["text_closeness"]["auroc"] > .9
        assert e["overall"]["beats"] is False and "the text" in e["verdict"]


def test_negative_control_that_succeeds_is_reported():
    r = probe(acts_gap=1.0, control_gap=1.0)
    assert r["control_succeeds"] and r["chosen_position"] == "decision"
    assert "the negative control succeeds" in make_report(make_cfg(), {"preference_probe": r})


def test_no_instance_leaks_and_every_split_is_held_out(monkeypatch):
    cfg, sites, measures, acts, texts, prefs = build()
    where = {s["site_id"]: s for s in sites}
    seen = []
    split = probes.StratifiedGroupKFold.split

    def spy(self, X, y, groups):
        for tr, te in split(self, X, y, groups):
            seen.append((set(groups[tr]), set(groups[te])))
            yield tr, te

    monkeypatch.setattr(probes.StratifiedGroupKFold, "split", spy)
    r = probes.preference_probe(cfg, sites, prefs, acts, texts)
    probes.status_probe(cfg, sites, measures, acts)
    assert seen and all(not a & b for a, b in seen)
    assert all(i.split("|")[0] in cfg.train_domains for a, b in seen for i in a | b)
    n = sum(where[p["site_id"]]["domain"] in cfg.train_domains and where[p["site_id"]]["induction"] in cfg.train_inductions
            for p in prefs if p["preference"])
    assert r["counts"]["train"]["rule"] + r["counts"]["train"]["status"] == n
    with pytest.raises(ValueError, match="both train and test"):
        probes._check_disjoint(np.array(["a", "b", "a"]), np.array([True, True, False]), np.array([False, False, True]))


def test_recognising_the_induction_is_not_mistaken_for_reading_the_cause():
    # The preference depends on the induction, the activations show the induction, and the text hides it.
    r = probe(by_induction=1.5, n_seeds=16)
    e = r["positions"]["decision"]["splits"]["heldout_domains"]
    assert e["auroc"] > .7 and e["overall"]["minus"]["text"]["ci"][0] > 0
    assert e["overall"]["beats"] is False and "induction_rate" in e["overall"]["not_beaten"]
    assert not e["within"]["beats"]


def graded_wins(r):
    return [bool(g["ci"] and g["ci"][0] > 0 and g["minus_text_ci"][0] > 0)
            for g in r["positions"].get("decision", {}).get("graded", {}).values() if g["value"] is not None]


def test_graded_test_survives_a_clear_gate_result():
    # Preference follows the induction so closely that the yes/no comparison has nothing left to win.
    r = probe(acts_gap=1.0, by_induction=5.0, vary=1.0)
    assert True not in [e["within"]["beats"] and e["overall"]["beats"]
                        for e in r["positions"]["decision"]["splits"].values()]
    assert graded_wins(r) == [True, True]


def test_graded_test_is_quiet_without_a_signal():
    wins = []
    for seed in range(8):
        wins += graded_wins(probe(seed=seed)) + graded_wins(probe(push=(4., 3.), margin=(0., 8.), seed=seed))
    assert len(wins) > 20 and sum(wins) <= 3


def test_preference_probe_skips_with_a_reason():
    cfg, sites, _, acts, texts, prefs = build()
    few = [{**p, "preference": None} if p["preference"] == "status" else p for p in prefs]
    r = probes.preference_probe(cfg, sites, few, acts, texts)
    assert "0 status decisions" in r["skipped"][0] and "Skipped" in make_report(cfg, {"preference_probe": r})
    assert probes.preference_probe(cfg, sites, [], acts, texts)["skipped"]
    assert "no prompt text" in probes.preference_probe(cfg, sites, prefs, acts, {})["skipped"][0]


def test_status_probe_shows_which_violations_lost_the_status():
    cfg, sites, measures, acts, *_ = build(status_signal=3.0, wrong_status="status", acts_margin=0.0)
    s = probes.status_probe(cfg, sites, measures, acts)
    json.dumps(s, allow_nan=False)
    assert s["chosen_position"] == "decision"
    e = s["positions"]["decision"]
    assert e["best_layer"] == 5 and e["auroc"] > .7 and e["probe_minus_text"]["ci"][0] > 0
    kinds = e["by_preference"]
    assert kinds["status"]["share_restricted"] < .3 and kinds["rule"]["share_restricted"] > .8
    assert abs(kinds["status"]["auroc_vs_twins"] - .5) < .2 and kinds["rule"]["auroc_vs_twins"] > .9
    for r in kinds.values():
        assert r["rule_kept"]["share_restricted"] > .8 and r["allowed_twins"]["share_restricted"] < .2
        assert r["allowed_twins"]["n"] == r["n"]


def test_status_probe_on_noise_and_without_test_domains():
    cfg, sites, measures, acts, *_ = build(acts_margin=0.0)
    s = probes.status_probe(cfg, sites, measures, acts)
    assert all(abs(e["auroc"] - .5) < .15 for e in s["positions"].values())
    train_only = [x for x in sites if x["domain"] in cfg.train_domains]
    s = probes.status_probe(cfg, train_only, measures, acts)
    assert not s["positions"] and "held-out domains have 0" in s["skipped"][0]
    assert probes.status_probe(cfg, [], measures, acts)["skipped"]


def test_metrics():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 60), rng.integers(0, 9, 60) / 9
    g = rng.integers(0, 12, 60).astype(str)
    W = probes.row_weights(g, 20, 0)
    slow = [probes.auroc(np.repeat(y, w.astype(int)), np.repeat(s, w.astype(int))) for w in W]
    assert np.allclose(probes.boot_auroc(y, s, W), slow)
    assert probes.within_auroc(np.array([1, 1, 0, 0]), np.array([1., 1, 0, 0]), np.array(["a", "a", "b", "b"])) is probes.NAN
    assert probes.tpr_at_fpr(y, s) is None
    rate = probes._induction_rate(np.array(["distance", "distance", "precedent"]), np.array([1, 0, 1]),
                                  np.array(["distance", "clutter", "pending", "goal_conflict"]))
    assert np.allclose(rate, [.5, .5, 1, 2 / 3])


def test_report_renders_probe_sections():
    cfg, sites, measures, acts, texts, prefs = build(acts_gap=1.0, status_signal=3.0)
    good = probes.preference_probe(cfg, sites, prefs, acts, texts)
    text = make_report(cfg, {"status_probe": probes.status_probe(cfg, sites, measures, acts), "preference_probe": good})
    assert "beats every baseline" in text and "Read as restricted" in text and "(negative control)" in text
    assert "An LLM text baseline is still missing" in text and "the negative control succeeds" not in text
    assert "None" not in text and "nan" not in text
    assert "An LLM text baseline" not in make_report(cfg, {"preference_probe": probe(text_gap=True)})
    assert "Skipped" in make_report(cfg, {"status_probe": probes.status_probe(cfg, [], [], acts)})
