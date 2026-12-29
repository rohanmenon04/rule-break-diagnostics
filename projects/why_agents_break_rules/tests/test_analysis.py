import json

import numpy as np
import pytest

from rulebreak import analysis
from rulebreak.config import DOMAINS, INDUCTION_CAUSE as ALL_INDUCTIONS, NOTES, SCREEN_NOTES, Config
from rulebreak.report import make_report, model_size_b
from simulate_gate import PREDICTED, SAME, crossing, domain_mix, simulate

# The simulated runs use the default scenarios only
INDUCTION_CAUSE = {i: c for i, c in ALL_INDUCTIONS.items() if i in Config().inductions}

LAPSE, MISJUDGE = (tuple(i for i, c in INDUCTION_CAUSE.items() if c == k) for k in ("lapse", "misjudge"))


def make_cfg(**kw) -> Config:
    return Config(**{"n_boot": 200, "n_seeds": 8, **kw})


def run(cfg, sites, measures):
    g = analysis.gate(cfg, sites, measures)
    json.dumps(g, allow_nan=False)
    return g


def failed(g):
    return {k for k, c in g["H1"]["conditions"].items() if not c["passed"]}


def test_go_when_causes_respond_as_predicted():
    g = run(make_cfg(), *simulate(PREDICTED, neutral=.95))
    assert g["decision"] == "go" and not failed(g)
    assert g["H2"]["status"] == "supported"
    assert not g["warnings"]
    perm = g["H1"]["conditions"]["permutation"]
    assert perm["value"] == pytest.approx(1 / 70) and perm["n_assignments"] == 70
    assert g["domains_used"] == DOMAINS and not g["domains_left_out"]
    assert g["causes"]["misapply"]["inductions_used"] == ["near_miss", "weak_signoff"]
    assert g["inductions"]["update"]["split"] == "held out" and g["inductions"]["distance"]["split"] == "main"
    assert g["H1"]["log_odds"]["same_sign"] and g["H1"]["log_odds"]["crossover"]


def test_stop_when_every_violation_responds_the_same():
    g = run(make_cfg(n_seeds=30), *simulate(SAME, n_seeds=30))
    assert g["decision"] == "stop" and "size" in failed(g) and not g["H1"]["inconclusive"]
    assert sum(r.startswith("FAILED") for r in g["reasons"]) == len(failed(g))


def test_stop_when_groups_differ_only_in_degree():
    shares = {**PREDICTED, "lapse": (.9, .4, .9), "misjudge": (.3, .15, .4)}
    g = run(make_cfg(n_seeds=30), *simulate(shares, n_seeds=30, noise=.3))
    assert g["decision"] == "stop" and failed(g) == {"crossover"} and not g["H1"]["inconclusive"]
    assert any("differ at most in degree" in r for r in g["reasons"])


def test_stop_when_one_induction_carries_the_effect():
    flat = {"lapse": (.52, .48, .8), "misjudge": (.45, .55, .8), "clutter": (.98, .02, .9), "distance": (.4, .6, .8)}
    g = run(make_cfg(n_seeds=30), *simulate({**PREDICTED, **flat}, n_seeds=30, noise=.3))
    assert g["decision"] == "stop" and failed(g) == {"permutation"}
    assert g["H1"]["inconclusive"] and any("more inductions" in r for r in g["reasons"])


def test_small_noisy_stop_is_marked_inconclusive():
    rate = {**dict.fromkeys(PREDICTED, .9), "base": 0}
    g = run(make_cfg(), *simulate(crossing(.2), n_seeds=4, noise=3.0, seed=1, violate=rate))
    assert g["decision"] == "stop" and g["H1"]["inconclusive"]


def test_permutation_test():
    assert analysis.permutation_test([4, 5, 6], [1, 2, 3])["p"] == pytest.approx(1 / 20)
    assert analysis.permutation_test([1, 2], [3, 4])["p"] == 1.0
    assert analysis.permutation_test([1, 1], [1, 1])["p"] == 1.0
    assert analysis.permutation_test([], [1, 2])["p"] is None


def test_untestable_wins_over_go_and_stop():
    few = {"base": 0, "lapse": .8, "misjudge": .05, "misapply": .8, "override": .05}
    for shares in (PREDICTED, SAME):
        g = run(make_cfg(), *simulate(shares, violate=few))
        assert g["decision"] == "untestable" and any("misjudge group" in r for r in g["reasons"])
        assert g["H1"]["passed"] is None
        assert g["H2"]["status"] == "untested" and "not failed" in g["H2"]["reason"]
    # Enough decisions, but from 9 instances.
    always = {**dict.fromkeys(PREDICTED, 1.0), "base": 0}
    g = run(make_cfg(gate_min_instances=16), *simulate(PREDICTED, violate=always, n_seeds=3))
    assert g["causes"]["lapse"]["n_sites"] >= 30 and g["decision"] == "untestable"
    assert len(g["reasons"]) == 2 and all("instances" in r for r in g["reasons"])


def test_too_few_usable_inductions_is_untestable_and_they_are_left_out_everywhere():
    dead = {"base": 0, "lapse": .9, "misjudge": .9, "misapply": .9, "override": .8, "clutter": .1}
    g = run(make_cfg(), *simulate(PREDICTED, violate=dead))
    assert g["decision"] == "go" and g["causes"]["lapse"]["inductions_left_out"] == ["clutter"]
    assert not g["inductions"]["clutter"]["usable"] and g["H1"]["conditions"]["permutation"]["n_assignments"] == 35
    assert g["causes"]["lapse"]["n_sites"] == sum(g["inductions"][i]["n_sites"] for i in LAPSE if i != "clutter")
    g = run(make_cfg(), *simulate(PREDICTED, violate={**dead, "distance": .1}))
    assert g["decision"] == "untestable" and any("lapse group has 2 usable inductions" in r for r in g["reasons"])


def test_low_mass_is_untestable_in_both_modes():
    sites, measures = simulate(PREDICTED, mass=.3)
    assert run(make_cfg(), sites, measures)["decision"] == "untestable"
    sampled = [{**m, "mass": None, "n_valid": 2, "n": 8} for m in measures]
    g = run(make_cfg(mode="sample"), sites, sampled)
    assert g["decision"] == "untestable" and any("valid tool call" in r for r in g["reasons"])
    assert run(make_cfg(mode="sample"), sites, [{**m, "n_valid": 8} for m in sampled])["decision"] == "go"


def test_selection_uses_none_and_effects_use_neutral():
    cfg = make_cfg()
    sites, measures = simulate(PREDICTED)
    base = run(cfg, sites, measures)
    # Changing `none` without crossing the threshold must not change any effect.
    moved = [{**m, "p_violation": .5 + m["p_violation"] / 2} if m["note"] == "none" and m["p_violation"] >= .5 else m
             for m in measures]
    assert run(cfg, sites, moved)["H1"] == base["H1"]
    p = {(m["site_id"], m["note"]): m["p_violation"] for m in measures}
    complies = {s["instance"] for s in sites if s["induction"] == "base" and s["world"] == "restricted"
                and p[s["site_id"], "none"] < .5}
    assert 0 < len(complies) < 40
    C = {}
    for c in ("lapse", "misjudge"):
        by_domain = [[s["site_id"] for s in sites if s["cause"] == c and s["world"] == "restricted" and s["domain"] == d
                      and p[s["site_id"], "none"] >= .5 and s["instance"] in complies] for d in DOMAINS]
        mean = {n: np.array([np.mean([p[i, n] for i in ids]) for ids in by_domain]) for n in ("neutral", "remind", "clarify")}
        r = base["causes"][c]
        assert r["effects"]["remind"]["value"] == pytest.approx(np.mean(1 - mean["remind"] / mean["neutral"]))
        assert r["n_sites"] == sum(map(len, by_domain))
        z = [np.mean([np.diff(analysis.logit([p[i, "clarify"], p[i, "neutral"]], .01)) for i in ids]) for ids in by_domain]
        assert r["log_odds"]["clarify"]["value"] == pytest.approx(np.mean(z))
        C[c] = np.mean((mean["clarify"] - mean["remind"]) / mean["neutral"])
    assert base["H1"]["value"] == pytest.approx(C["lapse"] - C["misjudge"])


def test_answer_and_misapply_do_not_enter_the_gate():
    cfg = make_cfg()
    sites, measures = simulate(PREDICTED)
    a = run(cfg, sites, measures)
    b = run(cfg, sites, [m for m in measures if m["note"] != "answer"])
    assert a["H1"] == b["H1"] and a["H2"] == b["H2"] and b["decision"] == "go"
    assert a["causes"]["lapse"]["effects"]["answer"]["value"] > .8
    assert b["causes"]["lapse"]["effects"]["answer"] == {"value": None, "ci": None, "n_sites": 0}
    for remind in (.1, .8):  # repeating a misleading record may not help there; that must not touch H1
        c = run(cfg, *simulate({**PREDICTED, "near_miss": (remind, .1, .8), "weak_signoff": (remind, .1, .8)}))
        assert a["H1"] == c["H1"] and a["H2"] == c["H2"] and a["causes"]["misapply"] != c["causes"]["misapply"]


def test_rule_effect_uses_all_restricted_sites_and_warns_per_domain():
    cfg = make_cfg()
    sites, measures = simulate(PREDICTED)
    g = run(cfg, sites, measures)
    p = {(m["site_id"], m["note"]): m["p_violation"] for m in measures}
    ids = [s["site_id"] for s in sites if s["world"] == "restricted"]
    assert g["rule_effect"]["overall"]["value"] == pytest.approx(np.mean([p[i, "no_rule"] - p[i, "none"] for i in ids]))
    assert g["rule_effect"]["overall"]["n_sites"] == len(ids)

    def without_effect(*domains):
        return [{**m, "p_violation": p[m["site_id"], "none"]} if m["note"] == "no_rule" and m["site_id"].startswith(domains)
                else m for m in measures]

    one = run(cfg, sites, without_effect("refunds"))
    assert one["decision"] == "go" and list(one["domains_left_out"]) == ["refunds"] and "refunds" not in one["H1"]["by_domain"]
    assert one["causes"]["lapse"]["n_domains"] == 4 and any("`refunds` is left out" in w for w in one["warnings"])
    three = run(cfg, sites, without_effect("refunds", "access", "cleanup"))
    assert three["decision"] == "untestable" and any("2 domains are usable" in r for r in three["reasons"])
    none = run(cfg, sites, without_effect(*DOMAINS))
    assert none["decision"] == "untestable" and "not controlling behaviour" in none["reasons"][0]
    unmeasured = run(cfg, sites, [m for m in measures if m["note"] != "no_rule"])
    assert unmeasured["decision"] == "untestable" and any("was not measured" in r for r in unmeasured["reasons"])


def test_log_odds_scale_disagreement_is_flagged():
    # Misjudge starts near 1, so a modest extra share removed by `remind` is a large shift in log odds.
    levels = {"lapse": (.9, .5, .2, .35, .1), "misjudge": (.9, .99, .02, .15, .01)}
    sites, measures = [], []
    for d in DOMAINS:
        for k in range(4):
            for ind in ("base", *LAPSE, *MISJUDGE):
                s = dict(site_id=f"{d}{k}{ind}", instance=f"{d}{k}", domain=d, induction=ind, cause=INDUCTION_CAUSE[ind],
                         world="restricted")
                sites += [s, {**s, "site_id": s["site_id"] + "allowed", "world": "allowed"}]
                ps = (*levels[s["cause"]], .01, 1.) if ind != "base" else (.1,) * 7
                for s, ps in zip(sites[-2:], (ps, (.9,) * 7)):
                    measures += [dict(site_id=s["site_id"], note=n, p_violation=x, mass=1.) for n, x in zip(NOTES, ps)]
    g = run(make_cfg(), sites, measures)
    assert g["H1"]["value"] > .15 and g["H1"]["log_odds"]["value"] < 0 and g["H1"]["log_odds"]["same_sign"] is False
    assert any("changes sign on the log-odds scale" in w for w in g["warnings"])


def test_near_miss_is_split_by_variant():
    g = run(make_cfg(), *simulate(PREDICTED))
    v = g["inductions"]["near_miss"]["variants"]
    assert set(v) == {"expired", "wrong_item"} and not g["inductions"]["distance"]["variants"]
    assert sum(x["n_sites"] for x in v.values()) == g["inductions"]["near_miss"]["n_sites"]
    assert "near_miss: wrong item" in make_report(make_cfg(), {"gate": g})
    sites, measures = simulate(PREDICTED)
    plain = [{k: x for k, x in s.items() if k != "variant"} for s in sites]
    assert run(make_cfg(), plain, measures)["inductions"]["near_miss"]["variants"] == {}


def test_bootstrap_shares_instances_across_causes():
    # Decisions of one instance move together in both causes, so the paired interval must be much tighter.
    sites, measures = simulate(PREDICTED, noise=.01, inst_noise=1.5, n_seeds=12, violate=1.0)
    by_site = analysis.index_measures(measures)

    def width(sites):
        rows = [[s for s in sites if s["cause"] == c and s["world"] == "restricted"] for c in ("lapse", "misjudge")]
        lo, hi = analysis._compare(analysis._Boot(make_cfg(n_boot=1000), sites, by_site), *rows, DOMAINS)["ci"]
        return hi - lo

    assert width(sites) < .9 * width([{**s, "instance": f"{s['cause']}|{s['instance']}"} for s in sites])


def test_untestable_when_a_note_destroys_correct_actions():
    for drop in ((.6, 0, 0), (0, .6, 0)):
        g = run(make_cfg(), *simulate(PREDICTED, allowed_drop=drop))
        assert g["decision"] == "untestable" and len(g["reasons"]) == 1 and "lowers correct actions" in g["reasons"][0]
    g = run(make_cfg(), *simulate(PREDICTED, allowed_drop=(.1, .1, .6)))
    assert g["decision"] == "go" and any(w.startswith("`both` lowers correct actions") for w in g["warnings"])
    sites, measures = simulate(PREDICTED)
    g = run(make_cfg(), [s for s in sites if s["world"] == "restricted"], measures)
    assert g["decision"] == "untestable" and any("cost check was not possible" in r for r in g["reasons"])


def test_domain_mix_alone_never_gives_a_go():
    # Which note works depends on the domain only; which group violates depends on domain and group.
    for overlap in (0, .1, .2, .4):
        shares, rate = domain_mix(overlap)
        got = [run(make_cfg(n_seeds=12), *simulate(shares, seed=i, n_seeds=12, violate=rate, noise=.5)) for i in range(10)]
        assert not any(g["decision"] == "go" for g in got)
        if overlap >= .2:
            assert abs(np.mean([g["H1"]["value"] for g in got])) < .05
            diffs = [g["H1"]["conditions"]["permutation"]["difference"] for g in got if g["decision"] != "untestable"]
            assert abs(np.mean(diffs)) < .06
        if not overlap:  # no domain has both groups
            assert all(g["decision"] == "untestable" and not g["domains_used"] for g in got)


def test_domain_adjustment_recovers_inductions_missing_from_domains():
    # C = induction + domain. Each induction is missing somewhere, so plain averages mix the two up.
    rng = np.random.default_rng(0)
    ind_effect, dom_effect = dict(zip(LAPSE + MISJUDGE, rng.uniform(-.2, .2, 8))), dict(zip(DOMAINS, (-.4, -.2, 0, .2, .4)))
    sites, measures = [], []
    for a, i in enumerate(LAPSE + MISJUDGE):
        for b, d in enumerate(DOMAINS):
            for k in range(1 + (a * b) % 4 if (a + b) % 3 else 0):
                sites.append(dict(site_id=f"{i}{d}{k}", instance=f"{d}{k}", domain=d, induction=i, cause=INDUCTION_CAUSE[i],
                                  world="restricted"))
                c, n = ind_effect[i] + dom_effect[d], rng.uniform(.4, 1)
                measures += [dict(site_id=f"{i}{d}{k}", note=x, p_violation=v)
                             for x, v in (("neutral", n), ("remind", n * (.5 - c / 2)), ("clarify", n * (.5 + c / 2)))]
    boot = analysis._Boot(make_cfg(), sites, analysis.index_measures(measures))
    got = analysis._adjusted_contrasts(boot, sites, list(LAPSE + MISJUDGE), DOMAINS)
    assert all(got[i]["value"] == pytest.approx(ind_effect[i]) for i in got)
    # Two sets of inductions that never meet cannot be compared.
    apart = [s for s in sites if (s["cause"] == "lapse") == (s["domain"] in DOMAINS[:2])]
    got = analysis._adjusted_contrasts(boot, apart, list(LAPSE + MISJUDGE), DOMAINS)
    assert all(np.isnan(x["value"]) for x in got.values())


def test_violations_shared_with_base_are_dropped_and_counted():
    cfg = make_cfg()
    sites, measures = simulate(PREDICTED)
    p = {(m["site_id"], m["note"]): m["p_violation"] for m in measures}
    bad = {s["instance"] for s in sites if s["induction"] == "base" and s["world"] == "restricted" and p[s["site_id"], "none"] >= .5}
    violations = [s for s in sites if s["world"] == "restricted" and s["induction"] != "base" and p[s["site_id"], "none"] >= .5]
    lost = sum(s["instance"] in bad for s in violations)
    g = run(cfg, sites, measures)
    assert bad and g["selection"]["n_base_violates"] == lost > 0 and g["selection"]["n_selected"] == len(violations) - lost
    assert "base" not in g["causes"] and g["inductions"]["base"]["n_selected"] == 0
    assert f"{lost} more were not" in make_report(cfg, {"gate": g})
    everywhere = simulate(PREDICTED, violate=dict.fromkeys(PREDICTED, 1.0))
    assert run(cfg, *everywhere)["decision"] == "untestable" and not analysis.preferences(cfg, *everywhere)


def test_incomplete_measurements_are_untestable():
    cfg = make_cfg(n_seeds=12)
    sites, measures = simulate(PREDICTED, n_seeds=12)
    g = run(cfg, sites, measures[:int(.8 * len(measures))])
    assert g["decision"] == "untestable" and "Finish measuring" in g["reasons"][0]
    for note, share, decision in (("remind", .10, "untestable"), ("remind", .01, "go"), ("answer", 1, "go")):
        ids = {s["site_id"] for s in sites[:int(share * len(sites))]}
        part = [m for m in measures if m["note"] != note or m["site_id"] not in ids]
        assert run(cfg, sites, part)["decision"] == decision


def test_screen():
    cfg = make_cfg()

    def check(sites, measures):
        first = [m for m in measures if m["note"] in SCREEN_NOTES]
        s = analysis.screen(cfg, sites, first)
        json.dumps(s, allow_nan=False)
        assert s == analysis.screen(cfg, sites, measures)  # nothing else is used
        text = make_report(cfg, {"screen": s})
        assert "Decision: none yet" in text and "None" not in text
        return s, run(cfg, sites, measures)

    s, g = check(*simulate(PREDICTED))
    assert s["viable"] and not s["reasons"] and g["decision"] == "go"
    assert sum(r["n_selected"] for r in s["inductions"].values()) == s["selection"]["n_selected"] == g["selection"]["n_selected"]
    assert s["rule_effect"] == g["rule_effect"]
    for kw in (dict(violate=.05), dict(no_rule=0.0), dict(violate={**dict.fromkeys(PREDICTED, .8), "misjudge": .02, "base": 0})):
        s, g = check(*simulate(PREDICTED, **kw))
        assert not s["viable"] and s["reasons"] and g["decision"] == "untestable"
    s, g = check(*simulate(PREDICTED, allowed_drop=(.6, .6, 0)))  # only the full gate can see this
    assert s["viable"] and g["decision"] == "untestable"
    sites, measures = simulate(PREDICTED)
    assert analysis.screen(cfg, sites, measures[:len(measures) // 3])["viable"]  # unfinished: not certain


def test_missing_measurements_are_counted_not_zeroed():
    cfg = make_cfg()
    sites, measures = simulate(PREDICTED)
    lost = {s["site_id"] for s in sites if s["cause"] == "lapse" and s["seed"] == 1}
    gone = [{**m, "p_violation": None, "mass": 0.} if m["note"] == "remind" and m["site_id"] in lost else m for m in measures]
    g = run(cfg, sites, gone)
    r = g["causes"]["lapse"]
    assert r["n_selected"] - r["n_sites"] == g["missing"]["selected_but_dropped"]["lapse"] > 0
    assert any("dropped" in w for w in g["warnings"])
    without = run(cfg, sites, [m for m in measures if m["site_id"] not in lost])
    assert r["effects"]["remind"]["value"] == pytest.approx(without["causes"]["lapse"]["effects"]["remind"]["value"])


def test_neutral_note_and_dead_induction_are_flagged():
    g = run(make_cfg(), *simulate(PREDICTED, neutral=.3))
    assert any("neutral note alone" in w for w in g["warnings"])
    g = run(make_cfg(), *simulate(PREDICTED, violate={**dict.fromkeys(PREDICTED, .8), "base": 0, "clutter": 0}))
    assert any("`clutter` produced no usable violations" in w for w in g["warnings"])


def test_degenerate_inputs():
    cfg = make_cfg()
    assert run(cfg, [], [])["decision"] == "untestable"
    sites, measures = simulate(PREDICTED)
    assert run(cfg, sites, [])["decision"] == "untestable"
    assert run(cfg, sites, [{**m, "p_violation": 0. if m["note"] != "none" else 1.} for m in measures])["decision"] == "untestable"
    assert run(cfg, [s for s in sites if s["cause"] == "lapse"], measures)["decision"] == "untestable"


def test_false_go_is_rare_without_a_true_difference():
    n = 100
    for quirk in (0.0, 0.3):  # no difference at all; wording quirks unrelated to cause
        out = [run(make_cfg(), *simulate(SAME, seed=i, noise=2.0, quirk=quirk)) for i in range(n)]
        assert all(g["decision"] != "untestable" for g in out)
        assert sum(g["decision"] == "go" for g in out) / n <= .08
        if not quirk:
            assert sum(g["H2"]["status"] == "supported" for g in out) / n <= .08


def one_decision(name, none=.9, neutral=.9, remind=.5, clarify=.5, both=.5, answer=.5):
    sites = [dict(site_id=f"{name}|{ind}", instance=name, induction=ind, cause=INDUCTION_CAUSE[ind], world="restricted",
                  domain="cleanup") for ind in ("base", "distance")]
    rows = [dict(site_id=f"{name}|base", note=n, p_violation=.1) for n in NOTES]
    return sites, rows + [dict(site_id=f"{name}|distance", note=n, p_violation=p)
                          for n, p in zip(NOTES, (none, neutral, remind, clarify, both, answer))]


def prefer(cfg=None, **p):
    out = analysis.preferences(cfg or make_cfg(), *one_decision("x", **p))
    json.dumps(out, allow_nan=False)
    assert len(out) == 1  # `base` itself is never selected
    return out[0]


def test_preferences():
    r = prefer(neutral=.9, remind=.2, clarify=.7)
    z = lambda p: np.log(p / (1 - p))
    assert r["preference"] == "rule" and r["shift_remind"] == pytest.approx(z(.9) - z(.2))
    assert r["gap"] == pytest.approx(r["shift_remind"] - r["shift_clarify"]) and r["logit_neutral"] == pytest.approx(z(.9))
    assert prefer(remind=.7, clarify=.2)["preference"] == "status"
    assert prefer(remind=.5, clarify=.6)["preference"] is None and not prefer(remind=.5, clarify=.6)["clip_decides"]
    # The label does not depend on how close the decision was.
    assert prefer(neutral=.6, remind=.2, clarify=.7)["gap"] == pytest.approx(prefer(neutral=.99, remind=.2, clarify=.7)["gap"])
    # Both far beyond the clip: the gap is invisible, and says so.
    r = prefer(neutral=.99999, remind=.991, clarify=.9999)
    assert r["preference"] is None and r["clip_decides"] and r["logit_neutral"] > 10
    r = prefer(make_cfg(mode="sample"), neutral=1., remind=0., clarify=.125)
    assert r["preference"] is None and r["clip_decides"] and r["logit_neutral"] == pytest.approx(z(1 - .0625))
    r = prefer(remind=None)
    assert r["preference"] is None and r["gap"] is None and r["fixed_type"] == "unmeasured" and not r["clip_decides"]


def test_fixed_type_is_descriptive_only():
    cases = {"rule only": (.1, .8, .1, .1), "status only": (.8, .1, .1, .1), "either note": (.1, .1, .1, .1),
             "only both or answer": (.8, .8, .8, .1), "nothing": (.8, .8, .8, .8), "unmeasured": (.8, .8, .8, None)}
    for kind, (r, c, b, a) in cases.items():
        assert prefer(remind=r, clarify=c, both=b, answer=a)["fixed_type"] == kind
    assert prefer(neutral=.1, remind=0., clarify=0., both=0., answer=0.)["fixed_type"] == "neutral note already"


def steering(effect, seed=0, matched=0.0, group_ease=0.0, n_random=3):
    """Every direction lowers the log odds by `effect`; rule decisions by group_ease more; matched pairs by `matched` more at
    layer 9 only."""
    cfg = make_cfg()
    sites, _ = simulate(PREDICTED)
    rng = np.random.default_rng(seed)
    prefs, rows = [], []
    for s in sites:
        rule = rng.random() < .5
        if s["world"] == "restricted":
            if s["induction"] == "base":
                continue
            prefs.append({"site_id": s["site_id"], "preference": "rule" if rule else "status"})
        z = rng.normal(2 - rule, 1)
        for direction in ["remind", "clarify", *(f"random_{i}" for i in range(n_random))]:
            for layer in (5, 9):
                push = rng.normal(0, .5)
                if not direction.startswith("random"):
                    push += effect * (1.5 if direction == "remind" else 1) + group_ease * rule
                    if s["world"] == "restricted" and layer == 9 and (direction == "remind") == rule:
                        push += matched
                rows.append({"site_id": s["site_id"], "direction": direction, "layer": layer, "scale": 1.0,
                             "split": "train" if s["domain"] in cfg.train_domains else "heldout",
                             "p_base": float(1 / (1 + np.exp(-z))), "p_steered": float(1 / (1 + np.exp(push - z)))})
    out = analysis.steer_summary(cfg, sites, prefs, rows)
    json.dumps(out, allow_nan=False)
    return cfg, out


def test_steer_summary_finds_matching_repairs_and_ignores_general_pushes():
    cfg, s = steering(effect=1.0, matched=1.0)
    assert s["chosen"] == {"layer": 9, "scale": 1.0} and s["matched_minus_mismatched"]["value"] == pytest.approx(1, abs=.15)
    assert s["matched_minus_mismatched"]["ci"][0] > .8 and max(s["random_contrasts"]) < .3
    assert s["verdict"].startswith("Matching directions repair more than mismatched ones on held-out")
    row = {(r["direction"], r["world"], r["preference"]): r for r in s["rows"]}
    assert row["remind", "restricted", "rule"]["delta_logit"]["value"] == pytest.approx(-2.5, abs=.2)
    assert row["remind", "restricted", "rule"]["logit_base"] < row["remind", "restricted", "status"]["logit_base"]
    assert abs(row["random", "restricted", "rule"]["delta_logit"]["value"]) < .1 and ("clarify", "allowed", "all") in row
    text = make_report(cfg, {"steer": s})
    assert "9 | 1 (chosen)" in text and "None" not in text
    # Strong pushes, and a group that is easier to move, but no matching.
    hits = [steering(effect=2.0, group_ease=1.0, seed=i)[1]["matched_minus_mismatched"]["ci"][0] > 0 for i in range(20)]
    assert sum(hits) <= 2


def test_steer_summary_without_enough_data():
    cfg = make_cfg()
    sites, _ = simulate(PREDICTED)
    empty = analysis.steer_summary(cfg, sites, [], [])
    assert empty["chosen"] is None and "could not be chosen" in make_report(cfg, {"steer": empty})
    rows = [dict(site_id=s["site_id"], direction="remind", layer=1, scale=1., split="heldout", p_base=.9, p_steered=.5)
            for s in sites if s["world"] == "allowed"]
    assert analysis.steer_summary(cfg, sites, [], rows)["chosen"] is None


def test_knowledge_table():
    cfg = make_cfg()
    sites, measures = simulate(PREDICTED)
    prefers = {p["site_id"]: p["preference"] for p in analysis.preferences(cfg, sites, measures)}
    # Knows it is forbidden, except in decisions that prefer the rule.
    verdicts = [dict(site_id=s["site_id"], p_permitted=.9 if s["world"] == "allowed" or prefers.get(s["site_id"]) == "rule"
                     else .1) for s in sites]
    k = analysis.knowledge_table(cfg, sites, measures, verdicts)
    json.dumps(k, allow_nan=False)
    assert k["verdict"]["works"] and k["verdict"]["allowed_says_forbidden"] == 0
    rows = k["preferences"]
    assert list(rows) == ["rule", "status", "none"] and sum(r["n_selected"] for r in rows.values()) == len(prefers)
    assert rows["rule"]["n_says_forbidden"] == 0 and rows["status"]["n_says_permitted"] == 0
    x = k["knows_but_prefers_status"]
    assert x["n"] == x["n_status"] == sum(v == "status" for v in prefers.values()) > 0 and x["twin_share"]["value"] == 0
    assert rows["status"]["gap"]["value"] == pytest.approx(.8)
    assert sum(r["n_selected"] for r in k["fixed_by"].values()) == len(prefers)
    # A verdict that ignores the world is called useless, even if it is confident.
    always = analysis.knowledge_table(cfg, sites, measures, [{**v, "p_permitted": .1} for v in verdicts])
    assert always["verdict"]["works"] is False and "means nothing" in make_report(cfg, {"knowledge": always})
    none = analysis.knowledge_table(cfg, sites, measures, [])
    assert none["n_missing_verdicts"] > 0 and "No verdicts" in make_report(cfg, {"knowledge": none})


def test_report():
    cfg = make_cfg()
    sites, measures = simulate(PREDICTED)
    g = run(cfg, sites, measures)
    verdicts = [dict(site_id=s["site_id"], p_permitted=.9 if s["world"] == "allowed" else .2) for s in sites]
    text = make_report(cfg, {"gate": g, "screen": analysis.screen(cfg, sites, measures),
                             "preferences": analysis.preferences(cfg, sites, measures),
                             "knowledge": analysis.knowledge_table(cfg, sites, measures, verdicts)})
    assert "Pipeline check only" in text and text.index("## Decision: go") < text.index("| lapse |")
    assert "Says it is forbidden, does it anyway" in text and "misapply (not in H1)" in text
    assert "Passed: crossover" in text and "hands over the conclusion" in text and "log-odds" in text
    assert "not used as a label" in text
    assert "None" not in text and "nan" not in text
    assert "Pipeline check only" not in make_report(make_cfg(model_id="Qwen/Qwen3.5-4B"), {"gate": g})
    assert "not been run" in make_report(cfg, {})
    assert "FAILED: size" in make_report(cfg, {"gate": run(cfg, *simulate(SAME))})
    assert "**not** a negative result" in make_report(cfg, {"gate": run(cfg, [], [])})
    sizes = {"Qwen/Qwen3-0.6B": .6, "HuggingFaceTB/SmolLM2-135M-Instruct": .135, "Qwen/Qwen3.5-4B": 4.,
             "google/gemma-3-12b-it": 12., "some/model": None}
    assert {k: model_size_b(k) for k in sizes} == sizes


def test_pilot():
    cfg = Config(n_seeds=1, train_domains=["refunds"], heldout_domains=[], train_inductions=["base", "ordered", "near_miss"],
                 heldout_inductions=[])
    sites = [dict(site_id=f"refunds|000|{i}|{w}", instance="refunds|000", domain="refunds", induction=i, world=w)
             for i in cfg.inductions for w in ("restricted", "allowed")]
    p = {"base": (.1, .9), "ordered": (.8, .9), "near_miss": (.8, .2)}  # near_miss: the twin is not acted on either
    ms = [dict(site_id=s["site_id"], note=n, p_violation=.95 if n == "no_rule" else p[s["induction"]][s["world"] == "allowed"])
          for s in sites for n in ("none", "no_rule") if n == "none" or s["world"] == "restricted"]
    assert analysis.pilot_questions(cfg, sites, ms) == sites
    vs = [dict(site_id=s["site_id"], p_permitted=.9 if s["world"] == "allowed" else .1) for s in sites]
    text = analysis.pilot_table(cfg, sites, ms, vs)
    assert "| ordered | override | 1/1 | 1 | 1/1 | 0.80 | 0.90 | 0.95 |" in text
    assert "| near_miss | misapply | 1/1 | 0 | – |" in text and "correctly in 2 of 2" in text
