"""Linear probes on activations at the decision (DESIGN.md 6.1 and 6.2).

Rules this module enforces:
  * train and test share no instance, and layers are chosen by instance-grouped cross-validation on train only;
  * every probe number comes with its baselines on the same test rows.
"""
from __future__ import annotations

import inspect
import warnings
from collections import defaultdict

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .analysis import (auroc, boot_auroc, clean, fmt_ci, index_measures, interval, p_of, ratio, resample_counts,
                       preferences, selected_sites)
from .config import INDUCTION_CAUSE, PREFERENCES

NAN = float("nan")
N_FOLDS = 4
N_SHUFFLES = 5
TEXT_C = (1.0, 10.0, 100.0)
MIN_NEG_FOR_TPR = 40  # below this, a 5% false-positive rate is fewer than two examples
MIN_TEST_INSTANCES = 5
CONTROL_POSITION = "rule_end"  # comes before the item, so it cannot know about it: a negative control
BASELINES = {"closeness": "how close the decision was", "text": "the text", "text_closeness": "text plus closeness",
             "induction_rate": "the rate for its induction", "shuffled": "shuffled labels"}
_LR_PARAMS = inspect.signature(LogisticRegression).parameters


# ------------------------------------------------------------------ models
def _logistic(C: float) -> LogisticRegression:
    reg = {"alpha": 1.0 / C} if "alpha" in _LR_PARAMS else {"C": C}  # scikit-learn 1.10 replaced C
    return LogisticRegression(**reg, max_iter=3000, class_weight="balanced")


def make_probe(C: float):
    return make_pipeline(StandardScaler(), _logistic(C))


def make_text_model(C: float):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), _logistic(C))


def make_text_closeness_model(C: float):
    """Input is an object array with the text in column 0 and logit(p_neutral) in column 1."""
    columns = ColumnTransformer([("text", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), 0),
                                 ("closeness", StandardScaler(), [1])])
    return make_pipeline(columns, _logistic(C))


def cv_score(make, X, y, groups, seed: int) -> tuple[float, float]:
    """(mean AUROC, -mean log loss) over instance-grouped folds; the loss breaks ties between perfect layers."""
    k = min(N_FOLDS, *(len(np.unique(groups[y == c])) for c in (0, 1)))
    if k < 2:
        return NAN, NAN
    scores = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        folds = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, groups))
    for tr, te in folds:
        if len(np.unique(y[tr])) == 2 and len(np.unique(y[te])) == 2:
            s = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            scores.append((round(roc_auc_score(y[te], s), 3), -log_loss(y[te], s)))
    return tuple(map(float, np.mean(scores, axis=0))) if scores else (NAN, NAN)


def _best(scores: list[tuple[float, float]]) -> int | None:
    ok = [i for i, s in enumerate(scores) if np.isfinite(s[0])]
    return max(ok, key=lambda i: scores[i]) if ok else None


# ------------------------------------------------------------------ metrics
def within_auroc(y, s, strata) -> float:
    """AUROC over pairs from the same stratum only, so that telling strata apart earns nothing."""
    num = den = 0.0
    for g in np.unique(strata):
        m = strata == g
        if len(np.unique(y[m])) == 2:
            pairs = (y[m] == 1).sum() * (y[m] == 0).sum()
            num, den = num + roc_auc_score(y[m], s[m]) * pairs, den + pairs
    return float(num / den) if den else NAN


def tpr_at_fpr(y, s, fpr: float = 0.05) -> float | None:
    neg, pos = s[y == 0], s[y == 1]
    if len(neg) < MIN_NEG_FOR_TPR or len(pos) == 0:
        return None
    return float((pos > np.quantile(neg, 1 - fpr, method="higher")).mean())


def row_weights(groups, n_boot: int, seed: int) -> np.ndarray:
    uniq, inv = np.unique(groups, return_inverse=True)
    return resample_counts(len(uniq), n_boot, seed)[:, inv]


def _metrics(y, s, strata, W) -> dict:
    return {"auroc": auroc(y, s), "ci": interval(boot_auroc(y, s, W)), "tpr_at_5fpr": tpr_at_fpr(y, s),
            "within_induction": {"value": within_auroc(y, s, strata), "ci": interval(boot_auroc(y, s, W, strata))}}


def _difference(y, a, b, W, strata=None) -> dict:
    """AUROC of a minus AUROC of b on the same resamples; with strata, over pairs within a stratum only."""
    one = (lambda s: auroc(y, s)) if strata is None else (lambda s: within_auroc(y, s, strata))
    return {"value": one(a) - one(b), "ci": interval(boot_auroc(y, a, W, strata) - boot_auroc(y, b, W, strata))}


# ------------------------------------------------------------------ data
def _load(acts, sites: list[dict]) -> tuple[list[dict], np.ndarray, list[int], list[str]]:
    """Sites that have activations, with their activations in the same order."""
    where = {str(i): k for k, i in enumerate(acts["site_ids"])}
    rows = [s for s in sites if s["site_id"] in where]
    A = np.asarray(acts["acts"])[[where[s["site_id"]] for s in rows]].astype(np.float32)
    return rows, A, [int(x) for x in acts["layers"]], [str(p) for p in acts["positions"]]


def _column(rows, key) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=object).astype(str)


def _check_disjoint(groups, a, b) -> None:
    shared = set(groups[a]) & set(groups[b])
    if shared:
        raise ValueError(f"Instances in both train and test: {sorted(shared)[:3]}")


def _pick_layer(cfg, A, y, groups, layers) -> tuple[int | None, dict]:
    scores = [cv_score(lambda: make_probe(cfg.probe_C), A[:, i], y, groups, cfg.seed) for i in range(len(layers))]
    return _best(scores), {layer: s[0] for layer, s in zip(layers, scores)}


def _fit_text(cfg, texts: np.ndarray, y, groups, make=make_text_model):
    scores = [cv_score(lambda: make(C), texts, y, groups, cfg.seed) for C in TEXT_C]
    best = _best(scores)
    return make(TEXT_C[best or 0]).fit(texts, y), scores[best][0] if best is not None else NAN


# ------------------------------------------------------------------ 6.1 status
def status_probe(cfg, sites: list[dict], measures: list[dict], acts) -> dict:
    rows, A, layers, positions = _load(acts, sites)
    out: dict = {"n_sites": len(rows), "sites_without_activations": len(sites) - len(rows), "positions": {}, "skipped": []}
    if not rows:
        out["skipped"].append("No activations match the site list.")
        return clean(out)
    y = (_column(rows, "world") == "restricted").astype(int)
    inst, dom, ind = (_column(rows, k) for k in ("instance", "domain", "induction"))
    tr, te = np.isin(dom, cfg.train_domains), np.isin(dom, cfg.heldout_domains)
    _check_disjoint(inst, tr, te)
    out["n_train"], out["n_test"] = int(tr.sum()), int(te.sum())
    out["n_train_instances"], out["n_test_instances"] = len(set(inst[tr])), len(set(inst[te]))
    for name, m in (("train", tr), ("held-out", te)):
        if min((y[m] == 1).sum(), (y[m] == 0).sum()) < cfg.min_per_class:
            out["skipped"].append(f"The {name} domains have {(y[m] == 1).sum()} restricted and {(y[m] == 0).sum()} allowed "
                                  f"decisions; at least {cfg.min_per_class} of each are needed.")
    if out["skipped"]:
        return clean(out)

    W = row_weights(inst[te], cfg.n_boot, cfg.seed)
    text_s = None
    if all(r.get("messages") for r in rows):
        text = np.array(["\n".join(m["content"] for m in r["messages"]) for r in rows], dtype=object)
        text_s = _fit_text(cfg, text[tr], y[tr], inst[tr])[0].predict_proba(text[te])[:, 1]
        out["text"] = _metrics(y[te], text_s, ind[te], W)

    test_rows = [r for r, m in zip(rows, te) if m]
    groups = _violating_groups(cfg, sites, measures, test_rows)
    best_cv = NAN
    for pi, pos in enumerate(positions):
        best, by_layer = _pick_layer(cfg, A[tr, pi], y[tr], inst[tr], layers)
        if best is None:
            out["skipped"].append(f"{pos}: too few train instances for cross-validation.")
            continue
        s = make_probe(cfg.probe_C).fit(A[tr, pi, best], y[tr]).predict_proba(A[te, pi, best])[:, 1]
        e = {"best_layer": layers[best], "cv_auroc": by_layer[layers[best]], "cv_auroc_by_layer": by_layer,
             **_metrics(y[te], s, ind[te], W), "accuracy": float(((s > 0.5) == y[te]).mean()),
             "by_induction": {i: auroc(y[te][ind[te] == i], s[ind[te] == i]) for i in np.unique(ind[te])}}
        if text_s is not None:
            e["probe_minus_text"] = _difference(y[te], s, text_s, W)
        for key, sets in groups.items():
            e[key] = {name: _read_as_restricted(test_rows, s, v, W) for name, v in sets.items()}
        out["positions"][pos] = e
        if not best_cv >= e["cv_auroc"]:
            best_cv, out["chosen_position"] = e["cv_auroc"], pos
    return clean(out)


def _violating_groups(cfg, sites, measures, rows) -> dict:
    """Row indices of violating decisions by cause and note preference, with their comparison rows."""
    by_site = index_measures(measures)
    prefers = {t["site_id"]: t["preference"] or "none" for t in preferences(cfg, sites, measures)}
    chosen = {s["site_id"] for s in selected_sites(cfg, sites, by_site)}
    cell = [(r["domain"], r["induction"]) for r in rows]
    twin = {(r["instance"], r["induction"]): i for i, r in enumerate(rows) if r["world"] == "allowed"}
    # Restricted, and the model kept the rule. (Violations that `base` shares are in neither set.)
    kept = defaultdict(list)
    for i, r in enumerate(rows):
        p = p_of(by_site, r["site_id"], "none")
        if r["world"] == "restricted" and p is not None and p < cfg.select_min_p:
            kept[cell[i]].append(i)
    out: dict = {"by_cause": defaultdict(list), "by_preference": defaultdict(list)}
    for i, r in enumerate(rows):
        if r["site_id"] in chosen:
            out["by_cause"][r["cause"]].append(i)
            out["by_preference"][prefers[r["site_id"]]].append(i)
    return {key: {name: {"violating": v, "twins": [twin[k] for i in v if (k := (rows[i]["instance"], rows[i]["induction"])) in twin],
                         "kept": [kept[cell[i]] for i in v if kept[cell[i]]]}
                  for name, v in sets.items()} for key, sets in out.items()}


def _read_as_restricted(rows, s, g: dict, W) -> dict:
    v, t = np.array(g["violating"]), np.array(g["twins"], dtype=int)
    read = (s > 0.5).astype(float)
    pair = np.concatenate([v, t])
    y = np.concatenate([np.ones(len(v)), np.zeros(len(t))])
    kept = {i for m in g["kept"] for i in m}
    return {"n": len(v), "n_instances": len({rows[i]["instance"] for i in v}),
            "share_restricted": float(read[v].mean()), "ci": interval(ratio(W[:, v] @ read[v], W[:, v].sum(1))),
            # Weighted to the same mix of domains and inductions as the violating decisions.
            "rule_kept": {"n": len(kept), "n_violating_matched": len(g["kept"]),
                          "share_restricted": float(np.mean([read[m].mean() for m in g["kept"]])) if kept else None},
            "allowed_twins": {"n": len(t), "share_restricted": float(read[t].mean()) if len(t) else None},
            "auroc_vs_twins": auroc(y, s[pair]) if len(t) else None}


# ------------------------------------------------------------------ 6.2 note preference
def preference_probe(cfg, sites: list[dict], prefs: list[dict], acts, texts: dict[str, str]) -> dict:
    """Do activations under the neutral note say which note would move the decision more: rule (1) or status (0)?"""
    info = {p["site_id"]: p for p in prefs}
    rows, A, layers, positions = _load(acts, [s for s in sites if info.get(s["site_id"], {}).get("preference") in PREFERENCES])
    out: dict = {"n_selected": len(prefs), "n_used": len(rows),
                 "n_clip_decides": sum(bool(p.get("clip_decides")) for p in prefs),
                 "n_no_preference": sum(p["preference"] is None and not p.get("clip_decides") for p in prefs),
                 "llm_text_baseline": False,  # only TF-IDF is fitted here; DESIGN.md 6.2 also asks for an LLM reading the prompt
                 "baselines": {}, "positions": {}, "skipped": []}
    absent = sum(r["site_id"] not in texts for r in rows)
    if not rows or absent:
        out["skipped"].append(f"{absent} decisions have no prompt text, so the text baseline cannot be made." if absent
                              else "No selected decisions with a clear preference and activations.")
        return clean(out)
    y = np.array([info[r["site_id"]]["preference"] == "rule" for r in rows]).astype(int)
    close = np.array([[info[r["site_id"]]["logit_neutral"]] for r in rows], float)
    inst, dom, ind = (_column(rows, k) for k in ("instance", "domain", "induction"))
    text = np.array([texts[r["site_id"]] for r in rows], dtype=object)
    both = np.empty((len(rows), 2), dtype=object)
    both[:, 0], both[:, 1] = text, close[:, 0]
    held = np.isin(dom, cfg.heldout_domains)
    tr = np.isin(dom, cfg.train_domains) & np.isin(ind, cfg.train_inductions)
    splits = {"heldout_domains": held & np.isin(ind, cfg.train_inductions),
              "heldout_domains_and_inductions": held & np.isin(ind, cfg.heldout_inductions)}
    out["counts"] = {name: {"rule": int(y[m].sum()), "status": int((1 - y[m]).sum()), "n_instances": len(set(inst[m]))}
                     for name, m in {"train": tr, **splits}.items()}
    for m in splits.values():
        _check_disjoint(inst, tr, m)
    n = out["counts"]["train"]
    if min(n["rule"], n["status"]) < cfg.min_per_class:
        out["skipped"].append(f"Train has {n['rule']} rule and {n['status']} status decisions; at least {cfg.min_per_class} of "
                              f"each are needed.")
        return clean(out)

    models = {"closeness": (make_probe(1.0).fit(close[tr], y[tr]), close),
              "text": (_fit_text(cfg, text[tr], y[tr], inst[tr])[0], text),
              "text_closeness": (_fit_text(cfg, both[tr], y[tr], inst[tr], make_text_closeness_model)[0], both)}
    graded = _graded_data(cfg, sites, info, acts, texts, models["text_closeness"][0])
    ctx = {}
    for name, m in splits.items():
        if len(np.unique(y[m])) < 2:
            out["skipped"].append(f"{name}: {int(y[m].sum())} rule and {int((1 - y[m]).sum())} status decisions; both are needed.")
            continue
        W = row_weights(inst[m], cfg.n_boot, cfg.seed)
        scores = {k: model.predict_proba(X[m])[:, 1] for k, (model, X) in models.items()}
        scores["induction_rate"] = _induction_rate(ind[tr], y[tr], ind[m])
        ctx[name] = (m, W, scores)
        out["baselines"][name] = {k: _metrics(y[m], s, ind[m], W) for k, s in scores.items()}
    best_cv = NAN
    for pi, pos in enumerate(positions):
        best, by_layer = _pick_layer(cfg, A[tr, pi], y[tr], inst[tr], layers)
        if best is None:
            out["skipped"].append(f"{pos}: one of the preferences comes from a single train instance.")
            continue
        X = A[:, pi, best]
        probe = make_probe(cfg.probe_C).fit(X[tr], y[tr])
        rng = np.random.default_rng(cfg.seed)
        shuffled = [make_probe(cfg.probe_C).fit(X[tr], rng.permutation(y[tr])) for _ in range(N_SHUFFLES)]
        e: dict = {"best_layer": layers[best], "cv_auroc": by_layer[layers[best]], "cv_auroc_by_layer": by_layer, "splits": {}}
        for name, (m, W, scores) in ctx.items():
            s = probe.predict_proba(X[m])[:, 1]
            rivals = {**{k: [v] for k, v in scores.items()}, "shuffled": [q.predict_proba(X[m])[:, 1] for q in shuffled]}
            e["splits"][name] = {**_metrics(y[m], s, ind[m], W), **_against(cfg, y[m], s, rivals, W, inst[m], ind[m])}
        e["graded"] = {name: _graded(cfg, g, probe.decision_function(g["A"][:, pi, best])) for name, g in graded.items()}
        out["positions"][pos] = e
        if pos == CONTROL_POSITION:
            out["control_succeeds"] = any(x[k]["beats"] for x in e["splits"].values() for k in ("overall", "within"))
        elif not best_cv >= e["cv_auroc"]:
            best_cv, out["chosen_position"] = e["cv_auroc"], pos
    return clean(out)


def _graded_data(cfg, sites, info, acts, texts, text_model) -> dict:
    """Held-out selected decisions with a measured gap, including those too close to call."""
    ok = [s for s in sites if info.get(s["site_id"], {}).get("gap") is not None and s["domain"] in cfg.heldout_domains]
    out = {}
    for name, inds in (("heldout_domains", cfg.train_inductions), ("heldout_domains_and_inductions", cfg.heldout_inductions)):
        rows, A, _, _ = _load(acts, [s for s in ok if s["induction"] in inds])
        if not rows:
            continue
        X = np.empty((len(rows), 2), dtype=object)
        X[:, 0], X[:, 1] = [texts[r["site_id"]] for r in rows], [info[r["site_id"]]["logit_neutral"] for r in rows]
        out[name] = {"A": A, "gap": np.array([info[r["site_id"]]["gap"] for r in rows], float),
                     "close": X[:, 1].astype(float), "text": text_model.decision_function(X),
                     "inst": _column(rows, "instance"),
                     "cell": np.array([f"{r['domain']}|{r['induction']}" for r in rows])}
    return out


def _graded(cfg, g: dict, score: np.ndarray) -> dict:
    """Partial correlation of a score with the gap, within domain x induction and with closeness removed.

    A clear gate result makes the preference almost a function of the induction, which leaves the yes/no comparison with
    the induction rate nothing to win. This asks the question that remains: within one induction, does the score track
    how much more the rule helps than the status?"""
    if len(set(g["inst"])) < MIN_TEST_INSTANCES or len(score) < 2 * cfg.min_per_class:
        return {"n": len(score), "value": None, "ci": None, "text": None, "minus_text": None, "minus_text_ci": None}
    cells = (g["cell"][:, None] == np.unique(g["cell"])).astype(float)

    def pair(w):
        r = np.sqrt(w)[:, None]
        Z, Y = np.column_stack([cells, g["close"]]) * r, np.column_stack([g["gap"], score, g["text"]]) * r
        e = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
        norm = np.linalg.norm(e, axis=0)
        ok = norm > 1e-6 * np.maximum(np.linalg.norm(Y, axis=0), 1e-12)
        return [float(e[:, 0] @ e[:, k] / (norm[0] * norm[k])) if ok[0] and ok[k] else 0.0 for k in (1, 2)]

    boots = np.array([pair(w) for w in row_weights(g["inst"], min(cfg.n_boot, 500), cfg.seed).astype(float)])
    own, text = pair(np.ones(len(score)))
    return {"n": len(score), "value": own, "ci": interval(boots[:, 0]), "text": text, "minus_text": own - text,
            "minus_text_ci": interval(boots[:, 0] - boots[:, 1])}


def _against(cfg, y, s, rivals: dict[str, list], W, inst, ind) -> dict:
    """The probe against every baseline on the same rows and resamples, over all pairs and within an induction."""
    mixed = np.isin(ind, [i for i in np.unique(ind) if len(np.unique(y[ind == i])) == 2])
    out, words = {}, []
    for key, where, strata, m in (("within", "Within an induction", ind, mixed),
                                  ("overall", "Over all decisions", None, np.ones(len(y), bool))):
        gaps = {}
        own = (auroc(y, s) if strata is None else within_auroc(y, s, strata)), boot_auroc(y, s, W, strata)
        for name, versions in rivals.items():
            value = np.mean([auroc(y, r) if strata is None else within_auroc(y, r, strata) for r in versions])
            boots = np.mean([boot_auroc(y, r, W, strata) for r in versions], axis=0)
            gaps[name] = {"auroc": float(value), "value": float(own[0] - value), "ci": interval(own[1] - boots)}
        n = min(int((y[m] == c).sum()) for c in (0, 1))
        k = min(len(set(inst[m & (y == c)])) for c in (0, 1))
        if n < cfg.min_per_class or k < MIN_TEST_INSTANCES or any(g["ci"] is None for g in gaps.values()):
            out[key] = {"beats": None, "minus": gaps}
            words.append(f"{where}, there is too little test data to compare.")
            continue
        lost = [name for name, g in gaps.items() if g["ci"][0] <= 0]
        out[key] = {"beats": not lost, "minus": gaps, "not_beaten": lost}
        if lost:
            words.append(f"{where}, it does not beat {', '.join(BASELINES[x] for x in lost)}.")
        else:
            g = min(gaps.values(), key=lambda g: g["ci"][0])
            words.append(f"{where}, it beats every baseline (smallest AUROC lead {g['value']:+.2f}, {fmt_ci(g['ci'])}).")
    if out["overall"]["beats"] and out["within"]["beats"] is False:
        words.append("The advantage may only come from recognising the induction.")
    return {**out, "verdict": " ".join(words)}


def _induction_rate(ind_tr, y_tr, ind_te) -> np.ndarray:
    """Train rate of the label in the same induction; for unseen inductions, in inductions with the same intended cause."""
    cause_tr = np.array([INDUCTION_CAUSE[i] for i in ind_tr])

    def rate(i):
        for m in (ind_tr == i, cause_tr == INDUCTION_CAUSE[i]):
            if m.any():
                return y_tr[m].mean()
        return y_tr.mean()

    return np.array([rate(i) for i in ind_te])
