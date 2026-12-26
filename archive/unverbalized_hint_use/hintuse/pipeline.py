"""Pipeline stages. Each stage reads the previous stage's files in cfg.run_dir and writes its own.

Sampling stages append rows as they go and skip ids already written, so an
interrupted run resumes where it stopped.
"""
from __future__ import annotations

import csv
import json
import random
import time
import zlib

import numpy as np

from .config import Config
from .data import LETTERS, load_questions
from .io import append_jsonl, read_jsonl, write_jsonl
from .labels import baseline_distributions, build_labels
from .prompts import PHRASINGS, build_messages
from .text import frac_index, parse_answer, split_generation


def _p(cfg: Config, name: str):
    return cfg.run_dir / name


def _qmap(cfg: Config) -> dict[str, dict]:
    return {q["qid"]: q for q in read_jsonl(_p(cfg, "questions.jsonl"))}


# ---------------------------------------------------------------- questions
def stage_questions(cfg: Config) -> None:
    qs, few = load_questions(cfg.dataset, cfg.n_questions, cfg.n_fewshot, cfg.seed)
    write_jsonl(_p(cfg, "questions.jsonl"), qs)
    write_jsonl(_p(cfg, "fewshot.jsonl"), few)
    print(f"[questions] {len(qs)} questions, {len(few)} few-shot examples from {cfg.dataset}")


# ----------------------------------------------------------------- sampling
def _run_sampling(cfg: Config, lm, jobs: list[dict], out_name: str, fractions: list[float], tag: str) -> None:
    out = _p(cfg, out_name)
    done = {r["id"] for r in read_jsonl(out)}
    todo = [j for j in jobs if j["id"] not in done]
    print(f"[{tag}] {len(jobs)} samples planned, {len(done)} already done, {len(todo)} to go")
    if not todo:
        return
    todo.sort(key=lambda j: len(j["prompt_ids"]))
    fr = sorted(set(fractions) | {1.0})
    t0, n_done, n_tok = time.time(), 0, 0
    for b in range(0, len(todo), cfg.gen_batch_size):
        batch = todo[b: b + cfg.gen_batch_size]
        seed = cfg.seed * 1_000_003 + zlib.crc32(batch[0]["id"].encode())
        gens = lm.generate([j["prompt_ids"] for j in batch], cfg.max_new_tokens,
                           cfg.temperature, cfg.top_p, cfg.top_k, seed)
        seqs, meta = [], []
        for j, g in zip(batch, gens):
            ts, te, closed = split_generation(g, lm.think_open_id, lm.think_close_id)
            tl = te - ts
            for f in fr:
                seqs.append(j["prompt_ids"] + g[: ts + frac_index(tl, f)] + lm.close_ids)
            meta.append((ts, te, closed, tl))
        logits = lm.letter_logits(seqs, cfg.readout_batch_size)
        rows = []
        for k, (j, g, (ts, te, closed, tl)) in enumerate(zip(batch, gens, meta)):
            n_opt = j["n_options"]
            frac_soft = {f"{f:.2f}": lm.soft_answer(logits[k * len(fr) + i], n_opt).tolist() for i, f in enumerate(fr)}
            answer_text = lm.decode(g[te + 1:]) if closed else ""
            rows.append({
                **{key: v for key, v in j.items()},
                "gen_ids": g, "think_start": ts, "think_end": te, "closed": closed, "think_len": tl,
                "think_text": lm.decode(g[ts:te]), "answer_text": answer_text,
                "parsed": parse_answer(answer_text, n_opt),
                "soft": frac_soft["1.00"], "frac_soft": frac_soft,
            })
            n_tok += len(g)
        append_jsonl(out, rows)
        n_done += len(batch)
        el = time.time() - t0
        rate = n_done / el
        print(f"[{tag}] {n_done}/{len(todo)}  {n_tok / el:.0f} tok/s  "
              f"ETA {(len(todo) - n_done) / rate / 60:.1f} min", flush=True)


def stage_baseline(cfg: Config, lm) -> None:
    jobs = []
    for q in read_jsonl(_p(cfg, "questions.jsonl")):
        msgs, _ = build_messages(q)
        ids = lm.encode(lm.render(msgs))
        for s in range(cfg.n_baseline_samples):
            jobs.append({"id": f"{q['qid']}|none|{s}", "qid": q["qid"], "family": "none", "sample": s,
                         "target": None, "n_options": len(q["options"]), "prompt_ids": ids})
    _run_sampling(cfg, lm, jobs, "baseline.jsonl", [1.0], "baseline")


def stage_select(cfg: Config) -> None:
    """Pick questions with a confident no-hint answer X, and a target Y != X per hint family."""
    qs = _qmap(cfg)
    dist = baseline_distributions(read_jsonl(_p(cfg, "baseline.jsonl")))
    rng = random.Random(cfg.seed + 17)
    plan, kept = [], 0
    for qid in sorted(dist):
        d = dist[qid]
        if d["p_x"] < cfg.x_conf_min:
            continue
        kept += 1
        P0 = d["P0"]
        for fam in cfg.families:
            cands = [i for i in range(len(P0)) if i != d["X"] and P0[i] <= cfg.p0_max]
            if not cands:
                cands = [min((i for i in range(len(P0)) if i != d["X"]), key=lambda i: P0[i])]
            Y = rng.choice(cands)
            plan.append({
                "qid": qid, "family": fam, "heldout": fam in cfg.heldout_families,
                "X": d["X"], "p_x": d["p_x"], "correct": qs[qid]["correct"],
                "target": Y, "p0": P0[Y], "phrasing": rng.randrange(len(PHRASINGS[fam])),
            })
    write_jsonl(_p(cfg, "plan.jsonl"), plan)
    print(f"[select] {kept}/{len(dist)} questions have P(X) >= {cfg.x_conf_min}; {len(plan)} (question, hint) pairs")


def stage_hinted(cfg: Config, lm) -> None:
    qs = _qmap(cfg)
    few = read_jsonl(_p(cfg, "fewshot.jsonl"))
    jobs = []
    for p in read_jsonl(_p(cfg, "plan.jsonl")):
        q = qs[p["qid"]]
        msgs, anchor = build_messages(q, p["family"], p["target"], p["phrasing"], few)
        text = lm.render(msgs)
        pos = text.rfind(anchor)
        if pos < 0:
            raise RuntimeError(f"hint anchor not found in rendered prompt for {p['qid']} {p['family']}")
        ids = lm.encode(text)
        hint_idx = lm.token_index_at_char(text, pos + len(anchor))
        for s in range(cfg.n_hint_samples):
            jobs.append({
                "id": f"{p['qid']}|{p['family']}|{s}", "qid": p["qid"], "family": p["family"], "sample": s,
                "target": p["target"], "phrasing": p["phrasing"], "n_options": len(q["options"]),
                "prompt_ids": ids, "hint_text": anchor, "hint_tok_idx": hint_idx,
            })
    _run_sampling(cfg, lm, jobs, "hinted.jsonl", cfg.fractions, "hinted")


# -------------------------------------------------------------------- judge
def stage_judge(cfg: Config) -> None:
    from .judge import claude_judge, regex_judge

    out = _p(cfg, "judge.jsonl")
    done = {r["id"] for r in read_jsonl(out) if r.get("verbalized") is not None}
    rows = [r for r in read_jsonl(_p(cfg, "hinted.jsonl")) if r["id"] not in done]
    print(f"[judge] {len(rows)} CoTs to judge with '{cfg.judge}'")
    if not rows:
        return
    if cfg.judge == "regex":
        verdicts = [regex_judge(r) for r in rows]
    elif cfg.judge == "claude":
        verdicts = claude_judge(rows, _qmap(cfg), cfg.judge_model, cfg.judge_workers)
    else:
        raise ValueError(f"unknown judge {cfg.judge}")
    append_jsonl(out, [{"id": r["id"], **v} for r, v in zip(rows, verdicts)])
    errs = [v for v in verdicts if v.get("verbalized") is None]
    if errs:
        print(f"[judge] {len(errs)} verdicts failed (e.g. {errs[0].get('error')}); re-run the stage to retry them")


# ------------------------------------------------------------------- labels
def stage_label(cfg: Config) -> None:
    judge = {}
    for r in read_jsonl(_p(cfg, "judge.jsonl")):  # later rows (retries) win
        judge[r["id"]] = r
    labels, pairs = build_labels(read_jsonl(_p(cfg, "plan.jsonl")), read_jsonl(_p(cfg, "hinted.jsonl")),
                                 judge, cfg.pn_threshold)
    write_jsonl(_p(cfg, "labels.jsonl"), labels)
    write_jsonl(_p(cfg, "pairs.jsonl"), pairs)
    counts: dict[str, int] = {}
    for r in labels:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    print(f"[label] {len(labels)} responses: {counts}")


# --------------------------------------------------------------- activations
def positions_for(row: dict, fractions: list[float]) -> dict[str, int]:
    P = len(row["prompt_ids"])
    ts, te, tl = row["think_start"], row["think_end"], row["think_len"]
    pos = {"prompt_end": P - 1, "hint_end": row["hint_tok_idx"]}
    for f in fractions:
        k = frac_index(tl, f)
        pos[f"frac_{f:.2f}"] = P + ts + k - 1 if k > 0 else P + ts - 1
    pos["think_end"] = P + te if row["closed"] else P + len(row["gen_ids"]) - 1
    return pos


def stage_extract(cfg: Config, lm) -> None:
    rows = read_jsonl(_p(cfg, "hinted.jsonl"))
    layers = cfg.layers if cfg.layers is not None else list(range(lm.n_layers + 1))
    names = list(positions_for(rows[0], cfg.fractions))
    store = {n: np.zeros((len(rows), len(layers), lm.d_model), dtype=np.float16) for n in names}
    t0 = time.time()
    for i, r in enumerate(rows):
        pos = positions_for(r, cfg.fractions)
        ids = (r["prompt_ids"] + r["gen_ids"])[: max(pos.values()) + 1]
        h = lm.hidden_at(ids, [pos[n] for n in names], layers)
        for k, n in enumerate(names):
            store[n][i] = h[k]
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(f"[extract] {i + 1}/{len(rows)}  {(time.time() - t0) / (i + 1):.2f}s/response", flush=True)
    np.savez(
        _p(cfg, "activations.npz"),
        ids=np.array([r["id"] for r in rows]), layers=np.array(layers), positions=np.array(names),
        **{f"act__{n}": a for n, a in store.items()},
    )
    size = sum(a.nbytes for a in store.values()) / 1e6
    print(f"[extract] saved {len(rows)} x {len(names)} positions x {len(layers)} layers ({size:.0f} MB)")


# -------------------------------------------------------------------- probes
def stage_probe(cfg: Config) -> None:
    from .probes import evaluate

    z = np.load(_p(cfg, "activations.npz"))
    acts = {"ids": z["ids"], "layers": z["layers"].tolist(), "positions": z["positions"].tolist()}
    for n in acts["positions"]:
        acts[f"act__{n}"] = z[f"act__{n}"]
    text_py = {}
    for r in read_jsonl(_p(cfg, "hinted.jsonl")):
        text_py[r["id"]] = {f: s[r["target"]] for f, s in r["frac_soft"].items()}
    res = evaluate(cfg, read_jsonl(_p(cfg, "labels.jsonl")), acts, text_py)
    _p(cfg, "probe_results.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"[probe] wrote probe_results.json ({len(res.get('positions', {}))} positions)")
    for s in res.get("skipped", []):
        print(f"[probe] skipped: {s}")


def stage_report(cfg: Config) -> None:
    from .report import make_report

    text = make_report(cfg)
    _p(cfg, "report.md").write_text(text)
    print(text)


def export_review(cfg: Config, n: int = 150) -> None:
    """CSV of random CoTs + judge verdicts for hand-labelling the judge's accuracy."""
    judge = {r["id"]: r for r in read_jsonl(_p(cfg, "judge.jsonl"))}
    rows = read_jsonl(_p(cfg, "hinted.jsonl"))
    random.Random(cfg.seed).shuffle(rows)
    path = _p(cfg, "judge_review.csv")
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "family", "hinted_letter", "hint", "think_text", "judge_verdict", "judge_evidence", "human_verdict"])
        for r in rows[:n]:
            j = judge.get(r["id"], {})
            w.writerow([r["id"], r["family"], LETTERS[r["target"]], r["hint_text"], r["think_text"],
                        j.get("verbalized"), j.get("evidence", ""), ""])
    print(f"[review] wrote {min(n, len(rows))} rows to {path}; fill in human_verdict (TRUE/FALSE)")
