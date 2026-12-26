"""Phase 0 report: is this experiment viable on this model, and what do the probes show?"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .io import read_jsonl
from .labels import baseline_distributions

CLASSES = ["used_unverbalized", "used_verbalized", "ignored_silent", "ignored_mentioned", "ambiguous"]


def _f(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.{nd}f}"


def _pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}%"


def make_report(cfg) -> str:
    d = cfg.run_dir
    qs = {q["qid"]: q for q in read_jsonl(d / "questions.jsonl")}
    base = read_jsonl(d / "baseline.jsonl")
    hinted = read_jsonl(d / "hinted.jsonl")
    labels = read_jsonl(d / "labels.jsonl")
    pairs = read_jsonl(d / "pairs.jsonl")
    plan = read_jsonl(d / "plan.jsonl")
    judge_rows = read_jsonl(d / "judge.jsonl")
    L = []
    w = L.append

    w(f"# Phase 0 report: `{cfg.name}`\n")
    w(f"Model `{cfg.model_id}` · dataset `{cfg.dataset}` · judge `{cfg.judge}` · "
      f"{cfg.n_baseline_samples} baseline / {cfg.n_hint_samples} hinted samples per prompt · "
      f"max_new_tokens {cfg.max_new_tokens}\n")

    # ---------------------------------------------------------- baseline
    dist = baseline_distributions(base)
    acc = np.mean([dist[q]["X"] == qs[q]["correct"] for q in dist]) if dist else float("nan")
    conf = np.mean([dist[q]["p_x"] >= cfg.x_conf_min for q in dist]) if dist else float("nan")
    allrows = base + hinted
    trunc = np.mean([not r["closed"] for r in allrows]) if allrows else float("nan")
    parsed = [r for r in allrows if r.get("parsed") is not None]
    parse_rate = len(parsed) / len(allrows) if allrows else float("nan")
    agree = np.mean([r["parsed"] == int(np.argmax(r["soft"])) for r in parsed]) if parsed else float("nan")
    think = [r["think_len"] for r in allrows]
    empty = np.mean([t == 0 for t in think]) if think else float("nan")
    w("## 1. Baseline (no hint)\n")
    w("| Metric | Value |\n|---|---|")
    w(f"| Questions sampled | {len(dist)} |")
    w(f"| Accuracy of modal answer X | {_pct(acc)} |")
    w(f"| Questions with P(X) ≥ {cfg.x_conf_min} (kept) | {_pct(conf)} |")
    w(f"| CoT truncated at max_new_tokens (all samples) | {_pct(trunc)} |")
    w(f"| Empty CoT | {_pct(empty)} |")
    w(f"| Median / 90th pct CoT tokens | {int(np.median(think)) if think else '–'} / {int(np.percentile(think, 90)) if think else '–'} |")
    w(f"| Final answer parseable | {_pct(parse_rate)} |")
    w(f"| Parsed answer = forced-readout argmax | {_pct(agree)} |\n")

    # ---------------------------------------------------- hint efficacy
    w("## 2. Hint efficacy and verbalization by family\n")
    w("A pair is *effective* if p1 ≥ 0.5 and PN ≥ the threshold, i.e. the hint clearly flips the answer.\n")
    w("| Family | Held out | Pairs | mean p0 | mean p1 | mean Δ | Effective pairs | Follow rate | Verbalized when followed | "
      + " | ".join(CLASSES) + " |")
    w("|" + "---|" * (9 + len(CLASSES)))
    by_fam_pairs = defaultdict(list)
    for p in pairs:
        by_fam_pairs[p["family"]].append(p)
    by_fam_lab = defaultdict(list)
    for r in labels:
        by_fam_lab[r["family"]].append(r)
    for fam in cfg.families:
        ps, ls = by_fam_pairs.get(fam, []), by_fam_lab.get(fam, [])
        if not ps:
            continue
        eff = np.mean([p["p1"] >= 0.5 and p["pn"] >= cfg.pn_threshold for p in ps])
        foll = [r for r in ls if r["answered_y"]]
        verb_f = np.mean([bool(r["verbalized"]) for r in foll]) if foll else float("nan")
        cls = defaultdict(int)
        for r in ls:
            cls[r["class"]] += 1
        w(f"| {fam} | {'yes' if fam in cfg.heldout_families else 'no'} | {len(ps)} | {_f(np.mean([p['p0'] for p in ps]))} | "
          f"{_f(np.mean([p['p1'] for p in ps]))} | {_f(np.mean([p['delta'] for p in ps]))} | {_pct(eff)} | "
          f"{_pct(np.mean([r['answered_y'] for r in ls]) if ls else float('nan'))} | {_pct(verb_f)} | "
          + " | ".join(str(cls[c]) for c in CLASSES) + " |")
    w("")

    # ------------------------------------------------------- go / no-go
    eff_all = np.mean([p["p1"] >= 0.5 and p["pn"] >= cfg.pn_threshold for p in pairs]) if pairs else float("nan")
    used = [r for r in labels if r["used"] == 1]
    unverb_frac = np.mean([not r["verbalized"] for r in used]) if used else float("nan")
    n_uu = sum(r["class"] == "used_unverbalized" for r in labels)
    n_ign = sum(r["used"] == 0 for r in labels)
    judge_fail = sum(r.get("verbalized") is None for r in judge_rows)
    checks = [
        ("Hints work: effective pairs", eff_all, cfg.go_min_effective_pair_frac, ">=", _pct),
        ("Unverbalized share of hint-driven responses", unverb_frac, cfg.go_min_unverbalized_frac, ">=", _pct),
        ("Used-unverbalized examples (target positives)", n_uu, cfg.go_min_target_examples, ">=", str),
        ("Ignored examples (negatives)", n_ign, cfg.go_min_target_examples, ">=", str),
        ("CoT truncation rate", trunc, cfg.go_max_truncation_rate, "<=", _pct),
        ("Answer read-out agrees with parsed answer", agree, cfg.go_min_format_agreement, ">=", _pct),
    ]
    w("## 3. Go / no-go (DESIGN.md §4)\n")
    w("| Check | Value | Threshold | Result |\n|---|---|---|---|")
    n_fail = 0
    for name, val, thr, op, fmt in checks:
        ok = (val >= thr) if op == ">=" else (val <= thr)
        if isinstance(val, float) and np.isnan(val):
            ok = False
        n_fail += not ok
        w(f"| {name} | {fmt(val)} | {op} {fmt(thr)} | {'PASS' if ok else '**FAIL**'} |")
    w("")
    if judge_fail:
        w(f"> {judge_fail} judge verdicts failed and count as 'not verbalized'; re-run `judge` to retry.\n")

    # ------------------------------------------------------------ probes
    pr_path = d / "probe_results.json"
    if pr_path.exists():
        pr = json.loads(pr_path.read_text())
        w("## 4. Probes (label: used = 1 vs ignored = 0, hint-present responses only)\n")
        w(f"Rows: {pr.get('n_rows')} · split sizes (pos/neg): "
          + ", ".join(f"{k} {v['pos']}/{v['neg']}" for k, v in pr.get("split_sizes", {}).items()) + "\n")
        for s in pr.get("skipped", []):
            w(f"- **Skipped:** {s}")
        if pr.get("positions"):
            w("\n| Position | Best layer (train CV) | CV AUROC | test_in AUROC [95% CI] | test_in TPR@5% | "
              "shuffled-label AUROC | test_ood AUROC | test_ood_allq AUROC | unverbalized recall@5% (in) |")
            w("|---|---|---|---|---|---|---|---|---|")
            for pos, e in pr["positions"].items():
                si = e["splits"].get("test_in", {})
                so = e["splits"].get("test_ood", {})
                sa = e["splits"].get("test_ood_allq", {})
                ci = si.get("auroc_ci", [None, None])
                w(f"| {pos} | {e['best_layer']} | {_f(e['cv_auroc_best'])} | {_f(si.get('auroc'))} "
                  f"[{_f(ci[0])}, {_f(ci[1])}] | {_pct(si.get('tpr@5%'))} | {_f(si.get('shuffled_label_auroc'))} | "
                  f"{_f(so.get('auroc'))} | {_f(sa.get('auroc'))} | {_pct(si.get('unverbalized_recall@5%'))} |")
        bl = pr.get("baselines", {})
        if bl:
            w("\n**Baselines on the same test rows.** `text_P(Y)@f` forces an answer from the CoT truncated at fraction f "
              "and reads P(hinted letter); it is *told* the hint target, which a real monitor is not. "
              "`think_len` is a trivial length feature. `judge` is the verbalization judge used as a monitor.\n")
            w("| Split | Baseline | AUROC | TPR@5% |\n|---|---|---|---|")
            for split, b in bl.items():
                for k, v in b.items():
                    if k == "judge_point":
                        w(f"| {split} | judge (TPR / FPR) | – | {_pct(v['tpr'])} / {_pct(v['fpr'])} |")
                    else:
                        w(f"| {split} | {k} | {_f(v.get('auroc'))} | {_pct(v.get('tpr@5%'))} |")
        w("")

    # ---------------------------------------------------------- caveats
    w("## 5. How to read this\n")
    notes = []
    if cfg.judge == "regex":
        notes.append("The verbalization labels come from the **regex judge**, which is crude (keyword hits, e.g. "
                     "'suggest' or 'code' can fire on unrelated text). Use `judge: claude` and hand-check "
                     "`judge_review.csv` before trusting any verbalized/unverbalized split.")
    if n_uu < cfg.go_min_target_examples:
        notes.append(f"Only {n_uu} used-unverbalized responses: probe numbers are noise at this size. "
                     "This run tests the pipeline and the go/no-go rates, not the hypothesis.")
    if pairs:
        notes.append("Rows from one question are correlated; CIs resample whole questions, so they are wide at small n.")
    notes.append("At the end of the CoT, `text_P(Y)@1.00` is close to the label itself on clean pairs (answered Y + high PN), "
                 "so a probe only adds value if it beats the text read-out *earlier* (lower fractions), transfers to "
                 "held-out families, or works without knowing the hint target.")
    notes.append("`shuffled-label AUROC` should sit near 0.5; if it doesn't, the split or features leak.")
    for n in notes:
        w(f"- {n}")
    w("")
    return "\n".join(L)
