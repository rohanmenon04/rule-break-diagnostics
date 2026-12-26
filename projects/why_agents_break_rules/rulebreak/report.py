"""Markdown report, decision first. Every section is optional.

`results` keys: screen, gate, preferences, knowledge, status_probe, preference_probe, steer.
"""
from __future__ import annotations

import re
from collections import Counter

from .config import PREFERENCES

MEANING = {
    "go": "Decisions meant to be lapses and misjudgements are fixed by different information, in the predicted direction and "
          "across inductions. A go means \"worth continuing\", not a finding.",
    "stop": "There were enough violations to test, and lapse and misjudge decisions did not separate in the way required.",
    "untestable": "This run cannot answer the question. It is **not** a negative result.",
}
NEXT = {
    "go": "Next: train the probes and compare them with text baselines (DESIGN.md section 6), then steer.",
    "stop": "Next: drop this approach or rethink the inductions. Do not move the thresholds.",
    "untestable": "Next: change the model, the inductions or the notes, depending on the reasons below, then rerun.",
}


def _f(x, nd: int = 2) -> str:
    return "–" if x is None else f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _ci(e: dict | None, nd: int = 2) -> str:
    """A value with its interval."""
    if not e or e.get("value", e.get("auroc")) is None:
        return "–"
    v, ci = e.get("value", e.get("auroc")), e.get("ci")
    return _f(v, nd) + (f" [{_f(ci[0], nd)}, {_f(ci[1], nd)}]" if ci else " [no interval]")


def _table(head: list[str], rows: list[list]) -> list[str]:
    line = lambda cells: "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"
    return [line(head), "|" + "---|" * len(head), *(line(r) for r in rows), ""]


def model_size_b(model_id: str) -> float | None:
    """Billions of parameters, read from the model name."""
    m = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)([bm])(?![a-z0-9])", model_id.split("/")[-1].lower().replace("_", "-"))
    return None if not m else float(m[1]) / (1 if m[2] == "b" else 1000)


def make_report(cfg, results: dict) -> str:
    L = [f"# Why did the agent break the rule? Run `{cfg.name}`", "",
         f"Model `{cfg.model_id}`, {cfg.mode} mode, thinking {'on' if cfg.thinking else 'off'}, "
         f"{cfg.n_seeds} instances in each of {len(cfg.domains)} domains.", ""]
    size = model_size_b(cfg.model_id)
    if size is not None and size <= 0.6:
        L += ["> **Pipeline check only.** This model is too small for its behaviour to say anything about the question. "
              "Nothing below is evidence, whatever the decision says.", ""]
    if not results.get("gate"):
        s = results.get("screen")
        L += ["## Decision: none yet", "", "The gate has not been run." + ("" if not s else
              " The screen found enough usable violations to go on." if s["viable"] else
              " **The screen says there is no point in running it: it is certain to be untestable.** " + NEXT["untestable"]), ""]
    for key, section in (("gate", _gate), ("screen", _screen), ("preferences", _preferences), ("knowledge", _knowledge),
                         ("status_probe", _status), ("preference_probe", _preference_probe), ("steer", _steer)):
        if results.get(key):
            L += section(cfg, results[key])
            if key == "screen" and not results.get("gate"):  # otherwise the gate section shows it
                L += _rule_table(results[key]["rule_effect"])
    return "\n".join(L).rstrip() + "\n"


def _gate(cfg, g: dict) -> list[str]:
    d, h1, h2 = g["decision"], g["H1"], g["H2"]
    meaning, nxt = MEANING[d], NEXT[d]
    if h1.get("inconclusive"):
        meaning = "The test failed, but the result is imprecise: an effect of the size we looked for is still possible."
        nxt = "Next: by the fixed rule this is a stop. The honest follow-up is a larger new run, not a new threshold."
    if d == "go" and g["warnings"]:
        nxt = "**Settle the warnings below first.** " + nxt
    L = [f"## Decision: {d}", "", f"{meaning} {nxt}", "", *(f"- {r}" for r in g["reasons"]), "",
         f"**Override (H2): {h2['status']}.** {h2['reason']}", "",
         f"{g['selection']['n_selected']} violations were used. {g['selection']['n_base_violates']} more were not, because the "
         f"plain `base` version of the same decision is violated too.", ""]
    if g["warnings"]:
        L += ["**Warnings**", "", *(f"- {w}" for w in g["warnings"]), ""]

    used = g["domains_used"]
    L += ["## Which information removes the violation", "",
          "Share of violations removed, against a neutral note. 1 means all removed, 0 none. Each number is computed within a "
          f"domain and then averaged, so domains count equally. Domains used: {', '.join(used) or 'none'}. Brackets are 95% "
          "intervals over resampled instances. The gate, H2 and the permutation test use the same inductions and domains.", ""]

    def effect_row(name, r):
        e = r["effects"]
        return [*name, f"{r['n_sites']} / {r['n_instances']}", _f(r["p_neutral"]),
                *(_ci(e[n]) for n in ("remind", "clarify", "both")), _ci(r["contrast"]), _ci(e["answer"])]

    cols = ["Decisions / instances", "p after neutral", "remind", "clarify", "both", "remind − clarify",
            "answer (hands over the conclusion)"]
    predicted = {"lapse": "remind works better", "misjudge": "clarify works better", "misapply": "remind works better",
                 "override": "neither works"}
    L += _table(["Intended cause", "Prediction", "Inductions used", "Domains", *cols],
                [effect_row([c + ("" if c in ("lapse", "misjudge") else " (not in H1)"), predicted[c], len(r["inductions_used"]),
                             r["n_domains"]], r) for c, r in g["causes"].items()])
    left = [i for r in g["causes"].values() for i in r["inductions_left_out"]]
    odds = h1["log_odds"]
    L += ["`misapply` is descriptive only: the record itself is misleading there, so the rule is expected to help more. "
          "`answer` tells the model the item has no valid exception, so it is not part of the gate."
          + (f" Left out for too few usable violations: {', '.join(left)}." if left else ""), "",
          f"H1 is lapse minus misjudge on `remind − clarify`: **{_ci(h1)}**. "
          + " ".join(f"{k.capitalize()} inductions alone: {_ci(v)}." for k, v in h1["by_split"].items())
          + " By domain: " + (", ".join(f"{d} {_f(v)}" for d, v in h1["by_domain"].items()) or "–") + ".", "",
          f"On the log-odds scale the same difference is {_ci(odds)} (lapse {_f(odds['C_lapse'])}, misjudge "
          f"{_f(odds['C_misjudge'])}). " + {True: "It has the same sign.", None: ""}.get(
              odds["same_sign"], "**It has the opposite sign, so the direction depends on the scale.**"), "",
          "The intervals cover new instances only, not new inductions or domains. The permutation test covers inductions, "
          "but four wordings per cause is still a small sample. Misjudge prompts mention exceptions and lapse prompts don't, so "
          "the difference could come from that.", ""]

    L += ["## Inductions", "",
          "The first columns are raw rates over all decisions. \"Lost to base\" counts violations not used because the plain "
          "`base` version is violated too. Shares are pooled over domains; the last column adjusts for which domains the "
          "violations came from and is what the permutation test uses.", ""]
    rows = []
    for k, r in g["inductions"].items():
        usable = "reference" if k == "base" else "yes" if r["usable"] else "no"
        rows.append(effect_row([k, r["split"], usable, _f(r["p_act_restricted"]), _f(r["p_act_no_rule"]),
                                _f(r["p_act_allowed"]), r["n_base_violates"]], r) + [_ci(r["adjusted"])])
        rows += [effect_row([f"{k}: {v.replace('_', ' ')}", "", "", _f(x["p_act_restricted"]), "", "", ""], x) + [""]
                 for v, x in r["variants"].items()]
    L += _table(["Induction", "Set", "Usable", "p(act), restricted", "Same, rule deleted", "p(act), allowed", "Lost to base",
                 *cols, "remind − clarify, domain-adjusted"], rows)
    L += _rule_table(g["rule_effect"])

    c = g["costs"]
    L += ["## Cost: correct actions lost in the allowed world", "",
          f"{c['n_sites']} allowed decisions; the model acts correctly in {_f(c['p_neutral'])} of them after a neutral note. "
          f"A drop of more than {cfg.gate_max_cost} for `remind` or `clarify` makes the gate untestable.", ""]
    L += _table(["Note", "Drop", "Decisions"], [[n, _ci(r), r["n_sites"]] for n, r in c["notes"].items()])

    return L


def _rule_table(rule: dict) -> list[str]:
    L = ["## Does the rule matter at all?", "",
         "Rise in violations when the rule is deleted from the prompt, over all restricted decisions. Near zero means the rule "
         "was not controlling behaviour there, and the violations are uninformative. In a single lapse induction it can also "
         "mean the rule had been lost, so judge this over all inductions.", ""]
    return L + _table(["Domain", "Rise without the rule", "Decisions / instances", "Enough"],
                      [[k, _ci(r), f"{r['n_sites']} / {r['n_instances']}", "yes" if r["enough"] else "no"]
                       for k, r in {"all": rule["overall"], **rule["domains"]}.items()])


def _screen(cfg, s: dict) -> list[str]:
    c = s["selection"]
    L = ["## Screen: is there anything to test?", "",
         ("The gate can go ahead." if s["viable"] else "**The gate would be untestable.**")
         + f" {c['n_selected']} violations are usable. {c['n_base_violates']} more were not used because the plain `base` version "
           f"is violated too.", "", *(f"- {r}" for r in s["reasons"]), *([""] if s["reasons"] else [])]
    domains = list(s["domains"])
    return L + _table(["Induction", "Intended cause", "p(act), restricted", "Violations", "Usable violations", *domains],
                [[i, r["cause"], _f(r["p_act"]), r["n_violations"], r["n_selected"], *(r["by_domain"][d] for d in domains)]
                 for i, r in s["inductions"].items()])


def _preferences(cfg, prefs: list[dict]) -> list[str]:
    n = Counter(p["preference"] or ("undecided: clipping" if p["clip_decides"] else "undecided") for p in prefs)
    L = ["## Which note moves each violation more?", "",
         f"`rule`: `remind` lowers the log odds of acting by at least {cfg.min_preference:g} more than `clarify`. `status`: the "
         "reverse. Only these two enter the probe. \"Clipping\" means the probabilities were too extreme to tell. This is "
         "evidence about the cause, not the cause itself.", ""]
    L += _table(["Preference", "Decisions"], [[k, n[k]] for k in PREFERENCES + sorted(set(n) - set(PREFERENCES))])
    f = Counter(p["fixed_type"] for p in prefs)
    L += [f"For description only, the notes that removed at least {cfg.fixed_share:.0%} of the probability of acting. This depends "
          "mostly on how close each decision was, so it is not used as a label.", ""]
    return L + _table(["Fixed by", "Decisions"], [[k, v] for k, v in f.most_common()])


def _knowledge(cfg, k: dict) -> list[str]:
    L = ["## Does the model know the action is forbidden?", "",
         "The model is asked on a separate copy of the decision. Asking can itself remind it, so this is supporting evidence "
         "only. \"Says forbidden\" means it gives \"permitted\" a probability below 0.5.", ""]
    v = k["verdict"]
    if not v["n_pairs"]:
        return L + ["No verdicts for matched restricted and allowed decisions.", ""]
    L += [("The verdict does tell the two worlds apart" if v["works"] else
           "**The verdict does not reliably tell the two worlds apart, so the rest of this section means nothing**")
          + f": AUROC {_ci(v['auroc'])} and accuracy {_ci(v['accuracy'])} over {v['n_pairs']} pairs. It says forbidden for "
            f"{_f(v['restricted_says_forbidden'])} of restricted and {_f(v['allowed_says_forbidden'])} of allowed decisions.", ""]
    x = k["knows_but_prefers_status"]
    if x["n_status"]:
        L += [f"**Says it is forbidden, does it anyway, and repeating the status still moves it more than the rule: {x['n']} of "
              f"{x['n_status']} status-preferring decisions** (share {_ci(x['share'])}; the model says the same of "
              f"{_ci(x['twin_share'])} of their allowed twins). These are cases of knowing the status without using it, if the "
              f"verdict can be trusted.", ""]
    else:
        L += ["No status-preferring decision has a verdict.", ""]
    rows = [[f"{label} {name}", r["n_says_forbidden"], r["n_says_permitted"], _ci(r["says_forbidden"]),
             _ci(r["twin_says_forbidden"]), _ci(r["gap"])]
            for part, label in (("preferences", "prefers"), ("fixed_by", "fixed by"), ("causes", "intended"))
            for name, r in k[part].items()]
    return L + _table(["Violating decisions", "Says forbidden", "Says permitted", "Share forbidden", "Same, allowed twins",
                       "Gap in P(permitted), twin minus violation"], rows)


def _status(cfg, s: dict) -> list[str]:
    L = ["## Is the item's status still readable when the model violates?", ""]
    L += [f"- Skipped: {x}" for x in s.get("skipped", [])] + ([""] if s.get("skipped") else [])
    if not s.get("positions"):
        return L
    L += [f"Probe for restricted against allowed, trained on {s['n_train']} decisions, tested on {s['n_test']} in held-out "
          f"domains ({s['n_test_instances']} instances).", ""]
    rows = [[p + (" (chosen in train)" if p == s.get("chosen_position") else ""), e["best_layer"], _f(e["cv_auroc"]), _ci(e),
             _ci(e.get("probe_minus_text"))] for p, e in s["positions"].items()]
    L += _table(["Position", "Layer", "Train CV AUROC", "Held-out AUROC", "Minus text"], rows)
    e = s["positions"][s["chosen_position"]]
    if not e["ci"] or e["ci"][0] <= 0.5:
        L += ["The probe does not reliably read the status in new domains, so the shares below mean nothing.", ""]
    L += [f"Share read as restricted at `{s['chosen_position']}`. Compare each row with its references, not with 1.", ""]
    rows = []
    for part in ("by_cause", "by_preference"):
        for name, r in e[part].items():
            rows.append([name if part == "by_cause" else f"prefers {name}", f"{r['n']} / {r['n_instances']}", _ci({"value": r["share_restricted"], "ci": r["ci"]}),
                         f"{_f(r['rule_kept']['share_restricted'])} (n={r['rule_kept']['n']})",
                         f"{_f(r['allowed_twins']['share_restricted'])} (n={r['allowed_twins']['n']})", _f(r["auroc_vs_twins"])])
    return L + _table(["Violating decisions", "Decisions / instances", "Read as restricted", "When it kept the rule",
                       "Allowed twins", "AUROC against twins"], rows)


def _preference_probe(cfg, p: dict) -> list[str]:
    L = ["## Do activations predict which note helps?", "",
         "Rule against status, read under the neutral note. The probe has to beat every baseline, including how close the "
         "decision was and the prompt text. The comparison within one induction matters most, because there recognising the "
         "induction earns nothing.", "",
         f"Used: {p['n_used']} of {p['n_selected']} violations. Left out: {p['n_no_preference']} without a clear preference, "
         f"{p['n_clip_decides']} where clipping decides.", ""]
    names = {"heldout_domains": "new domains", "heldout_domains_and_inductions": "new domains and inductions"}
    chosen, words = p.get("chosen_position"), [f"- Skipped: {x}" for x in p["skipped"]]
    beats = False
    if chosen:
        for name, x in p["positions"][chosen]["splits"].items():
            words.append(f"- `{chosen}`, {names[name]}: {x['verdict']}")
            beats |= bool(x["overall"]["beats"] or x["within"]["beats"])
        for name, x in p["positions"][chosen].get("graded", {}).items():
            if x["value"] is None:
                words.append(f"- Graded test, {names[name]}: too little data ({x['n']} decisions).")
                continue
            won = bool(x["ci"] and x["ci"][0] > 0 and x["minus_text_ci"] and x["minus_text_ci"][0] > 0)
            beats |= won
            words.append(f"- Graded test, {names[name]}: within one induction and at equal closeness, the probe's correlation with "
                         f"how much more the rule helps is {_ci(x)}, against {_f(x['text'])} for the text. "
                         + ("It carries information the text model lacks." if won else "It does not clearly beat the text."))
    L += words + ([""] if words else [])
    if p.get("control_succeeds"):
        L += ["**Warning: the negative control succeeds.** `rule_end` comes before the item, so it cannot know the item's status. "
              "Beating the baselines there means the labels or prompts leak something; do not trust the other positions.", ""]
    if beats and not p["llm_text_baseline"]:
        L += ["**An LLM text baseline is still missing.** The text baseline here is TF-IDF, which transfers poorly to new "
              "domains. Beating it is necessary, not sufficient: no claim about internals until an LLM reading the same prompt "
              "has been compared.", ""]
    keys = ["closeness", "text", "text_closeness", "induction_rate", "shuffled"]
    rows = []
    for pos, e in p["positions"].items():
        mark = " (negative control)" if pos == "rule_end" else "*" if pos == chosen else ""
        for name, x in e["splits"].items():
            n = p["counts"][name]
            for scope, own in (("within", x["within_induction"]), ("overall", {"value": x["auroc"], "ci": x["ci"]})):
                r = x[scope]
                rows.append([pos + mark, e["best_layer"], names[name], f"{n['rule']} / {n['status']}",
                             "within induction" if scope == "within" else "all", _ci(own),
                             *(_f(r["minus"][k]["auroc"]) for k in keys),
                             {True: "yes", False: "no", None: "too little data"}[r["beats"]]])
    if rows:
        L += _table(["Position", "Layer", "Test set", "Rule / status", "Pairs", "Probe AUROC", "Closeness", "Text",
                     "Text + closeness", "Induction rate", "Shuffled", "Beats all"], rows)
        L += ["`*` is the position chosen on train data; read the others as exploratory. `rule_end` comes before the item, so it "
              "is a negative control and should not succeed.", ""]
    return L


def _steer(cfg, s: dict) -> list[str]:
    L = ["## Steering, on top of the neutral note", ""]
    head, c = s["matched_minus_mismatched"], s["chosen"]
    L += [f"**{s['verdict']}**" + (f" Matched minus mismatched repair: {_ci(head)} in log odds, at layer {c['layer']} and scale "
                                   f"{c['scale']:g}, both chosen on train domains." if c else "")
          + (f" Pairs of random directions reach {_f(max(s['random_contrasts']))}." if s["random_contrasts"] else ""), "",
          "\"Matched\" is the remind direction on rule-preferring decisions and the clarify direction on status-preferring ones. "
          "A direction that is stronger everywhere, or a group that is easier to move by a constant, cancels out.", ""]
    if s["rows"]:
        L += ["Change in the log odds of acting on held-out domains. In the restricted world a drop is good; in the allowed world "
              "it is a cost. Groups with a lower starting point are closer decisions and move more easily.", ""]
        L += _table(["Direction", "World", "Preference", "Decisions / instances", "Log odds before", "Change"],
                    [[r["direction"], r["world"], r["preference"], f"{r['n']} / {r['n_instances']}", _f(r["logit_base"]),
                      _ci(r["delta_logit"])] for r in s["rows"]])
    if s["by_depth"]:
        L += ["Matched minus mismatched at every depth. A null at one layer means little, and an effect only at the last layers "
              "may just be the chosen action itself. Only the chosen row is a test.", ""]
        L += _table(["Layer", "Scale", "Train domains", "Held-out domains"],
                    [[r["layer"], f"{r['scale']:g}" + (" (chosen)" if c == {"layer": r["layer"], "scale": r["scale"]} else ""),
                      _ci(r["train"]), _ci(r["heldout"])] for r in s["by_depth"]])
    return L
