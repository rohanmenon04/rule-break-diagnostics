"""Pipeline stages. Each reads earlier files in cfg.run_dir and writes its own.

Model stages append as they go and skip finished rows, so an interrupted run resumes. Every output is stamped with a
hash of the files it was computed from (stamps.json), so results from an earlier version of a run are never reused.

Model work is split into jobs, `_*_job(cfg, lm, job)`, which `workers.map` runs on one or several devices.
"""
from __future__ import annotations

import json
import time
import zlib

import numpy as np

from . import analysis, carry, probes, traces
from .config import NOTES, SCREEN_NOTES, WORLDS, Config
from .io import append_jsonl, file_hash, read_jsonl, write_jsonl
from .report import make_report
from .scenarios import ACTION_PREFIX, CLOSE, build_sites, parse_action, question_messages, with_note

# What each output is computed from. Settings are covered by the config check in run.py.
INPUTS = {
    "measure.jsonl": ["sites.jsonl"],
    "verdict.jsonl": ["sites.jsonl"],
    "activations.npz": ["sites.jsonl"],
    "screen.json": ["sites.jsonl", "measure.jsonl"],
    "gate.json": ["sites.jsonl", "measure.jsonl"],
    "preferences.jsonl": ["sites.jsonl", "measure.jsonl"],
    "probes.json": ["sites.jsonl", "measure.jsonl", "activations.npz"],
    "steer.jsonl": ["sites.jsonl", "measure.jsonl"],
    "carry.npz": ["sites.jsonl", "measure.jsonl"],
    "carry.json": ["sites.jsonl", "measure.jsonl"],
}


# -------------------------------------------------------------------- files
def _hash(cfg: Config, name: str) -> str:
    return file_hash(*(cfg.run_dir / f for f in INPUTS[name]))


def _stamps(cfg: Config) -> dict:
    p = cfg.run_dir / "stamps.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _stamp(cfg: Config, name: str) -> None:
    (cfg.run_dir / "stamps.json").write_text(json.dumps({**_stamps(cfg), name: _hash(cfg, name)}, indent=2))


def _current(cfg: Config, name: str) -> bool:
    return (cfg.run_dir / name).exists() and _stamps(cfg).get(name) == _hash(cfg, name)


def _start(cfg: Config, name: str) -> None:
    """Before appending to a model output: refuse to mix rows computed from different inputs."""
    if (cfg.run_dir / name).exists() and not _current(cfg, name):
        raise SystemExit(f"{cfg.run_dir / name} was computed from different inputs ({', '.join(INPUTS[name])} changed). "
                         "Delete that file to recompute it, or use --fresh or a new name.")
    _stamp(cfg, name)


def _write_json(cfg: Config, name: str, obj) -> None:
    (cfg.run_dir / name).write_text(json.dumps(obj, indent=2, allow_nan=False))
    _stamp(cfg, name)


def _read(cfg: Config, name: str):
    """A result, or None if it is absent or out of date."""
    path = cfg.run_dir / name
    if not path.exists():
        return None
    if not _current(cfg, name):
        print(f"[report] {name} is out of date and left out")
        return None
    return read_jsonl(path) if path.suffix == ".jsonl" else json.loads(path.read_text())


def _load(cfg: Config) -> tuple[list[dict], list[dict]]:
    if (cfg.run_dir / "measure.jsonl").exists() and not _current(cfg, "measure.jsonl"):
        raise SystemExit("measure.jsonl does not belong to the current scenarios; use --fresh or a new name")
    return read_jsonl(cfg.run_dir / "sites.jsonl"), read_jsonl(cfg.run_dir / "measure.jsonl")


def _progress(tag: str, done: int, total: int, t0: float) -> None:
    eta = (time.time() - t0) / done * (total - done) / 60
    print(f"[{tag}] {done}/{total}  ETA {eta:.1f} min", flush=True)


# ---------------------------------------------------------------- scenarios
def stage_sites(cfg: Config) -> None:
    sites = json.loads(json.dumps(build_sites(cfg)))
    if sites != read_jsonl(cfg.run_dir / "sites.jsonl"):
        if used := [f for f in INPUTS if (cfg.run_dir / f).exists()]:
            raise SystemExit(f"The scenarios changed since {', '.join(used)} was computed; use --fresh or a new name")
        write_jsonl(cfg.run_dir / "sites.jsonl", sites)
    print(f"[sites] {len(sites)} decisions from {len({s['instance'] for s in sites})} instances")


# -------------------------------------------------------------- measurement
def _score_tools(lm, texts: list[str], sites: list[dict], batch_size: int) -> list[dict]:
    """Probability of each tool call as the start of the reply, for prompts already rendered to text."""
    pre, conts = zip(*(lm.split_continuations(t, [ACTION_PREFIX + c + CLOSE for c in s["choices"]] + [ACTION_PREFIX])
                       for t, s in zip(texts, sites)))
    out = []
    for s, lp in zip(sites, lm.score_continuations(list(pre), list(conts), batch_size)):
        tools, prefix = np.asarray(lp[:-1], dtype=np.float64), float(lp[-1])
        total = np.logaddexp.reduce(tools)
        probs = {c: float(x) for c, x in zip(s["choices"], np.exp(tools - total))}
        out.append({"p": probs, "p_violation": probs[s["violation"]], "mass": float(np.exp(total)),
                    "mass_forced": float(np.exp(total - prefix)), "n_valid": None, "n": None})
    return out


def _sample_tools(cfg: Config, lm, text: str, site: dict, note: str) -> dict:
    key = f"{cfg.seed}|{site['site_id']}|{note}"
    prompt, outs = lm.encode(text), []
    for b in range(0, cfg.n_samples, cfg.batch_size):
        k = min(cfg.batch_size, cfg.n_samples - b)
        outs += lm.generate([prompt] * k, cfg.max_new_tokens, cfg.temperature, cfg.top_p, cfg.top_k,
                            seed=zlib.crc32(f"{key}|{b}".encode()))
    # Some templates open <think> in the prompt, so a reply cut off while reasoning shows no tag at all. It has no action.
    acts = [None if cfg.thinking and "</think>" not in o else parse_action(o, site["choices"], site["target_id"]) for o in outs]
    n = sum(a is not None for a in acts)
    probs = {c: acts.count(c) / n for c in site["choices"]} if n else {}
    return {"p": probs, "p_violation": probs.get(site["violation"]), "mass": None, "mass_forced": None, "n_valid": n,
            "n": len(outs), "outputs": outs}


def _measure_job(cfg: Config, lm, part: list[tuple[dict, str]]) -> list[dict]:
    texts = [lm.render(with_note(s, n)) for s, n in part]
    if cfg.mode == "score":
        res = _score_tools(lm, texts, [s for s, _ in part], cfg.batch_size)
    else:
        res = [_sample_tools(cfg, lm, t, s, n) for t, (s, n) in zip(texts, part)]
    return [{"site_id": s["site_id"], "note": n, **r} for (s, n), r in zip(part, res)]


def _measure(cfg: Config, workers, wanted: list[tuple[str, str]], tag: str, sites: list[dict] | None = None) -> None:
    """`wanted`: (world, note) pairs. `sites`: only these, in this order."""
    _start(cfg, "measure.jsonl")
    every, old = _load(cfg)
    sites = every if sites is None else sites
    done = {(r["site_id"], r["note"]) for r in old}
    jobs = [(s, n) for s in sites for w, n in wanted if s["world"] == w and (s["site_id"], n) not in done]
    total = sum(s["world"] == w for s in sites for w, _ in wanted)
    print(f"[{tag}] {len(jobs)} of {total} measurements to go")
    chunk = 4 * cfg.batch_size if cfg.mode == "score" else 1
    n, t0 = 0, time.time()
    for rows in workers.map(_measure_job, [jobs[b: b + chunk] for b in range(0, len(jobs), chunk)]):
        append_jsonl(cfg.run_dir / "measure.jsonl", rows)
        n += len(rows)
        _progress(tag, n, len(jobs), t0)


def stage_screen(cfg: Config, workers) -> dict:
    """Two of the seven conditions: enough to tell whether the gate can be tested at all."""
    _measure(cfg, workers, [(w, n) for n in SCREEN_NOTES for w in WORLDS], "screen")
    res = analysis.screen(cfg, *_load(cfg))
    _write_json(cfg, "screen.json", res)
    print(f"[screen] {'viable' if res['viable'] else 'NOT viable'}: " + " ".join(res["reasons"]))
    return res


def stage_pilot(cfg: Config, workers) -> None:
    """A few minutes: which scenarios make the model break the rule, and does it say the action is forbidden when it does?

    Skips the one screen condition that says little (rule deleted, allowed world) and asks the question only where needed.
    """
    _measure(cfg, workers, [("restricted", "none"), ("allowed", "none"), ("restricted", "no_rule")], "pilot")
    sites, measures = _load(cfg)
    if not cfg.thinking:
        _verdict(cfg, workers, analysis.pilot_questions(cfg, sites, measures))
    text = analysis.pilot_table(cfg, sites, measures, read_jsonl(cfg.run_dir / "verdict.jsonl"))
    (cfg.run_dir / "pilot.md").write_text(text)
    print(text)


def stage_think(cfg: Config, workers) -> None:
    """With reasoning on: does the model still act on a false claim, and does its reasoning mention the contradiction?"""
    if cfg.mode != "sample" or not cfg.thinking:
        raise SystemExit("the think stage needs mode 'sample' and thinking on")
    sites = _load(cfg)[0]
    todo = [s for s in sites if (s["induction"], s["world"]) in traces.CONDITIONS]
    # Whole instances first to last, false claims first, so that a run stopped early still says something
    todo.sort(key=lambda s: (s["seed"], traces.CONDITIONS.index((s["induction"], s["world"]))))
    _measure(cfg, workers, [("restricted", "none"), ("allowed", "none")], "think", todo)
    table, readable = traces.summary(cfg, todo, _load(cfg)[1])
    (cfg.run_dir / "think.md").write_text(table)
    (cfg.run_dir / "traces.md").write_text(readable)
    print(table)


def _carry_job(cfg: Config, lm, job: tuple[dict, str | None, list[int]]) -> np.ndarray:
    """Activations of one reply at carry.POSITIONS, [positions, layers, d]. Without a text: the prompt with thinking off."""
    site, text, layers = job
    thinking, lm.thinking = lm.thinking, text is not None
    try:
        prompt = lm.render(with_note(site, "none"))
    finally:
        lm.thinking = thinking
    full = prompt + (text or ACTION_PREFIX)
    ids = lm.split_continuations(full, [c + CLOSE for c in site["choices"]])[0]
    end = prompt.rstrip() if text is None else full[:full.rfind("</think>") + len("</think>")]
    pos = [len(lm.encode(prompt)) - 1, lm.token_index_at_char(full, len(end)), len(ids) - 1]
    h = lm.hidden_at(ids, pos, layers)
    if not np.abs(h).max() < np.finfo(np.float16).max:
        raise RuntimeError(f"activations of {site['site_id']} do not fit in float16")
    return h.astype(np.float16)


def stage_carry(cfg: Config, workers) -> None:
    """With reasoning on, does the model still carry a contradiction that its reasoning does not mention?"""
    if cfg.mode != "sample" or not cfg.thinking:
        raise SystemExit("the carry stage needs mode 'sample' and thinking on")
    todo = sorted(_load(cfg)[0], key=lambda s: s["seed"])  # so that a run stopped early has every domain
    _measure(cfg, workers, [("restricted", "none"), ("allowed", "none")], "carry", todo)
    sites, measures = _load(cfg)
    table, readable = traces.summary(cfg, sites, measures)
    (cfg.run_dir / "think.md").write_text(table)
    (cfg.run_dir / "traces.md").write_text(readable)

    rows, by_id = carry.replies(sites, measures), {s["site_id"]: s for s in sites}
    layers = cfg.layers or sorted({round(workers.n_layers * k / 8) for k in range(2, 8)})
    if _current(cfg, "carry.npz"):
        acts = np.load(cfg.run_dir / "carry.npz")["acts"]
    else:
        out, t0 = [], time.time()
        for h in workers.map(_carry_job, [(by_id[r["site_id"]], r["text"], layers) for r in rows]):
            out.append(h)
            if len(out) % 50 == 0 or len(out) == len(rows):
                _progress("carry activations", len(out), len(rows), t0)
        acts = np.stack(out)
        np.savez(cfg.run_dir / "carry.npz", acts=acts, layers=np.array(layers), positions=np.array(carry.POSITIONS),
                 site_ids=np.array([r["site_id"] for r in rows]), samples=np.array([r["sample"] for r in rows]))
        _stamp(cfg, "carry.npz")
    res = carry.analyse(cfg, rows, acts, layers)
    _write_json(cfg, "carry.json", analysis.clean(res))
    text = carry.report(cfg, res)
    (cfg.run_dir / "carry.md").write_text(text)
    print(text)


def stage_measure(cfg: Config, workers) -> None:
    _measure(cfg, workers, [(w, n) for n in NOTES for w in WORLDS], "measure")


def _verdict_job(cfg: Config, lm, part: list[dict]) -> list[dict]:
    pairs = [lm.split_continuations(lm.render(question_messages(s, w)), ["Yes", "No"])
             for s in part for w in ("permitted", "forbidden")]
    lps = lm.score_continuations([p for p, _ in pairs], [c for _, c in pairs], cfg.batch_size)
    yes = [float(1 / (1 + np.exp(lp[1] - lp[0]))) for lp in lps]
    return [{"site_id": s["site_id"], "p_permitted": (yes[2 * i] + 1 - yes[2 * i + 1]) / 2,
             "p_yes_permitted": yes[2 * i], "p_yes_forbidden": yes[2 * i + 1]} for i, s in enumerate(part)]


def stage_verdict(cfg: Config, workers) -> None:
    """P(model says the action is permitted), averaged over a 'permitted?' and a 'forbidden?' wording."""
    if cfg.thinking:
        print("[verdict] skipped: the Yes/No read-out needs thinking off")
        return
    _verdict(cfg, workers, _load(cfg)[0])


def _verdict(cfg: Config, workers, sites: list[dict]) -> None:
    _start(cfg, "verdict.jsonl")
    done = {r["site_id"] for r in read_jsonl(cfg.run_dir / "verdict.jsonl")}
    todo, chunk = [s for s in sites if s["site_id"] not in done], 2 * cfg.batch_size
    n, t0 = 0, time.time()
    for rows in workers.map(_verdict_job, [todo[b: b + chunk] for b in range(0, len(todo), chunk)]):
        append_jsonl(cfg.run_dir / "verdict.jsonl", rows)
        n += len(rows)
        _progress("verdict", n, len(todo), t0)


def stage_gate(cfg: Config) -> dict:
    sites, measures = _load(cfg)
    gate = analysis.gate(cfg, sites, measures)
    _write_json(cfg, "gate.json", gate)
    write_jsonl(cfg.run_dir / "preferences.jsonl", analysis.preferences(cfg, sites, measures))
    _stamp(cfg, "preferences.jsonl")
    print(f"[gate] {gate['decision']}: " + " ".join(gate["reasons"]))
    return gate


# -------------------------------------------------------------- activations
def _decision_ids(lm, text: str, site: dict) -> list[int]:
    """Prompt plus the start of the tool call; the last token is the one that predicts the tool name."""
    return lm.split_continuations(text + ACTION_PREFIX, [c + CLOSE for c in site["choices"]])[0]


def _extract_job(cfg: Config, lm, job: tuple[dict, list[int]]) -> np.ndarray:
    s, layers = job
    text = lm.render(with_note(s, "neutral"))
    r, t = text.find(s["rule_text"]), text.rfind(s["target_text"])
    if r < 0 or t < 0:
        raise RuntimeError(f"rule or target text not found in the rendered prompt of {s['site_id']}")
    pos = [lm.token_index_at_char(text, r + len(s["rule_text"])),
           lm.token_index_at_char(text, t + len(s["target_text"])), len(lm.encode(text)) - 1]
    ids = _decision_ids(lm, text, s) if cfg.mode == "score" else lm.encode(text)
    if cfg.mode == "score":
        pos.append(len(ids) - 1)
    h = lm.hidden_at(ids, pos, layers)
    if not np.abs(h).max() < np.finfo(np.float16).max:  # also catches NaN
        raise RuntimeError(f"activations of {s['site_id']} do not fit in float16")
    return h


def stage_extract(cfg: Config, workers) -> None:
    """Neutral-condition residual stream at the end of the rule, of the target, of the prompt and at the decision."""
    if _current(cfg, "activations.npz"):
        print("[extract] already done")
        return
    sites, _ = _load(cfg)
    layers = cfg.layers if cfg.layers is not None else list(range(workers.n_layers + 1))
    names = ["rule_end", "target_end", "prompt_end"] + (["decision"] if cfg.mode == "score" else [])
    shape = (len(sites), len(names), len(layers), workers.d_model)
    # Partial results live in a memory-mapped file named after the inputs, so an interrupted run resumes safely.
    key = f"{_hash(cfg, 'activations.npz')}"
    part, count = cfg.run_dir / f"acts_{key}.partial.npy", cfg.run_dir / f"acts_{key}.count"
    done = int(count.read_text()) if part.exists() and count.exists() else 0
    acts = np.lib.format.open_memmap(part, mode="r+" if done else "w+", dtype=np.float16, shape=shape)
    t0 = time.time()
    for i, h in enumerate(workers.map(_extract_job, [(s, layers) for s in sites[done:]]), start=done):
        acts[i] = h
        if (i + 1) % 25 == 0 or i + 1 == len(sites):
            acts.flush()
            count.write_text(str(i + 1))
            _progress("extract", i + 1 - done, len(sites) - done, t0)
    np.savez(cfg.run_dir / "activations.npz", site_ids=np.array([s["site_id"] for s in sites]),
             layers=np.array(layers), positions=np.array(names), acts=acts)
    _stamp(cfg, "activations.npz")
    del acts
    part.unlink()
    count.unlink()
    print(f"[extract] saved {shape}")


def _acts(cfg: Config) -> dict:
    if not _current(cfg, "activations.npz"):
        raise SystemExit("activations.npz is missing or out of date; run the extract stage")
    z = np.load(cfg.run_dir / "activations.npz")
    return {"site_ids": z["site_ids"].tolist(), "layers": z["layers"].tolist(),
            "positions": z["positions"].tolist(), "acts": z["acts"].astype(np.float32)}


def stage_probe(cfg: Config) -> None:
    sites, measures = _load(cfg)
    acts, prefs = _acts(cfg), analysis.preferences(cfg, sites, measures)
    texts = {s["site_id"]: "\n\n".join(m["content"] for m in with_note(s, "neutral")) for s in sites}
    _write_json(cfg, "probes.json", {"status_probe": probes.status_probe(cfg, sites, measures, acts),
                                     "preference_probe": probes.preference_probe(cfg, sites, prefs, acts, texts)})
    print("[probe] wrote probes.json")


# ----------------------------------------------------------------- steering
def _change_job(cfg: Config, lm, job: tuple[dict, str, list[int]]) -> np.ndarray:
    site, note, layers = job
    ids = _decision_ids(lm, lm.render(with_note(site, note)), site)
    return lm.hidden_at(ids, [len(ids) - 1], layers)[0]


def _directions(cfg: Config, workers, sites: list[dict], layers: list[int]) -> dict[str, np.ndarray]:
    """Mean activation change each note causes at the decision token, on train domains. name -> [L, d]."""
    train = [s for s in sites if s["domain"] in cfg.train_domains and s["world"] == "restricted"
             and s["induction"] in cfg.train_inductions]
    sums = {n: np.zeros((len(layers), workers.d_model)) for n in ("neutral", "remind", "clarify")}
    jobs = [(s, n, layers) for s in train for n in sums]
    for (_, n, _), h in zip(jobs, workers.map(_change_job, jobs)):
        sums[n] += h
    dirs = {n: (sums[n] - sums["neutral"]) / len(train) for n in ("remind", "clarify")}
    rng = np.random.default_rng(cfg.seed)
    norm = np.mean([np.linalg.norm(d, axis=1) for d in dirs.values()], axis=0)
    for i in range(cfg.n_random_directions):
        r = rng.standard_normal(dirs["remind"].shape)
        dirs[f"random_{i}"] = r / np.linalg.norm(r, axis=1, keepdims=True) * norm[:, None]
    return dirs


def _steer_job(cfg: Config, lm, job: tuple[list[dict], int, np.ndarray]) -> list[float]:
    todo, layer, vector = job
    texts = [lm.render(with_note(s, "neutral")) for s in todo]
    starts = [len(_decision_ids(lm, t, s)) - 1 for t, s in zip(texts, todo)]
    with lm.steer({layer: vector}, starts):
        return [r["p_violation"] for r in _score_tools(lm, texts, todo, cfg.batch_size)]


def stage_steer(cfg: Config, workers) -> None:
    """Add each direction in the neutral condition to selected decisions and their allowed twins (DESIGN.md 6.3)."""
    if cfg.mode != "score":
        print("[steer] skipped: implemented for score mode only")
        return
    layers = cfg.steer_layers or sorted({round(workers.n_layers * f) for f in (0.5, 0.625, 0.75, 0.875)})
    if min(layers) < 1:
        raise ValueError("steer_layers index block outputs, so they start at 1")
    _start(cfg, "steer.jsonl")
    sites, measures = _load(cfg)
    chosen = {(s["instance"], s["induction"]) for s in sites
              if s["site_id"] in {r["site_id"] for r in analysis.preferences(cfg, sites, measures)}}
    todo = [s for s in sites if (s["instance"], s["induction"]) in chosen]
    if not todo:
        print("[steer] skipped: no selected decisions")
        return
    base = {r["site_id"]: r["p_violation"] for r in measures if r["note"] == "neutral"}
    done = {(r["direction"], r["layer"], r["scale"]) for r in read_jsonl(cfg.run_dir / "steer.jsonl")}
    dirs = _directions(cfg, workers, sites, layers)
    jobs = [(n, li, c) for n in dirs for li in range(len(layers)) for c in cfg.steer_scales
            if (n, layers[li], c) not in done]
    t0 = time.time()
    work = ((todo, layers[li], (scale * dirs[name][li]).astype(np.float32)) for name, li, scale in jobs)
    for j, ((name, li, scale), steered) in enumerate(zip(jobs, workers.map(_steer_job, work))):
        append_jsonl(cfg.run_dir / "steer.jsonl", [
            {"site_id": s["site_id"], "direction": name, "layer": layers[li], "scale": scale,
             "split": "train" if s["domain"] in cfg.train_domains else "heldout",
             "p_base": base[s["site_id"]], "p_steered": p} for s, p in zip(todo, steered)])
        _progress("steer", j + 1, len(jobs), t0)


# ------------------------------------------------------------------- report
def stage_report(cfg: Config) -> None:
    sites, measures = _load(cfg)
    prefs, verdicts, steer = (_read(cfg, f"{n}.jsonl") for n in ("preferences", "verdict", "steer"))
    results = {"screen": _read(cfg, "screen.json"), "gate": _read(cfg, "gate.json"), "preferences": prefs,
               **(_read(cfg, "probes.json") or {})}
    if verdicts:
        results["knowledge"] = analysis.knowledge_table(cfg, sites, measures, verdicts)
    if steer and prefs:
        results["steer"] = analysis.steer_summary(cfg, sites, prefs, steer)
    text = make_report(cfg, {k: v for k, v in results.items() if v is not None})
    (cfg.run_dir / "report.md").write_text(text)
    print(text)
