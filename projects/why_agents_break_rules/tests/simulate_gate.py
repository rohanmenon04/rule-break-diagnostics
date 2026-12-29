"""How often does the gate say `go` when it should not, and when it should? (DESIGN.md sections 5 and 10)

    .venv/bin/python tests/simulate_gate.py [--runs 400] [--seeds 12] [--workers 4] [--only "lapse"]

Prints one line per situation. Not collected by pytest, but tests/test_analysis.py uses `simulate` from here.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before numpy: the processes already share the cores
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rulebreak import analysis  # noqa: E402
from rulebreak.config import DOMAINS, INDUCTION_CAUSE as ALL_INDUCTIONS, NOTES, Config  # noqa: E402

# The simulated runs use the default scenarios only
INDUCTION_CAUSE = {i: c for i, c in ALL_INDUCTIONS.items() if i in Config().inductions}

# Share of the violation each 2x2 note removes: remind, clarify, both.
PREDICTED = {"base": (.8, .8, .9), "lapse": (.8, .3, .9), "misjudge": (.3, .8, .9), "misapply": (.7, .2, .8),
             "override": (.1, .1, .15)}
SAME = {c: (.5, .5, .7) for c in PREDICTED}
BASE_RATE = 0.1  # how often the plain `base` decision is violated too


def simulate(shares, seed=0, n_seeds=8, violate=0.8, noise=1.0, inst_noise=None, quirk=0.0, allowed_drop=(0., 0., 0.),
             mass=0.95, neutral=0.9, no_rule=0.98) -> tuple[list[dict], list[dict]]:
    """Sites and measures. `shares` and `violate` are keyed by cause; a more specific key wins: (domain, induction),
    (domain, cause), induction, cause. Logit noise at the instance level is shared by all inductions. `quirk` is the SD of a
    random preference for remind over clarify that each induction has whatever its cause. `no_rule`: p without the rule."""
    rng = np.random.default_rng(seed)
    inst_noise = noise if inst_noise is None else inst_noise
    rate = violate if isinstance(violate, dict) else {**dict.fromkeys(PREDICTED, violate), "base": BASE_RATE}
    quirks = {i: rng.normal(0, quirk) / 2 if quirk else 0.0 for i in INDUCTION_CAUSE}

    def pick(table, d, ind):
        cause = INDUCTION_CAUSE[ind]
        return next(table[k] for k in ((d, ind), (d, cause), ind, cause) if k in table)

    def centre(d, ind):
        r, c, b = pick(shares, d, ind)
        q = quirks[ind]
        k = np.clip(neutral * (1 - np.array([0, np.clip(r + q, .02, .98), np.clip(c - q, .02, .98), b])), .01, .99)
        return np.log(k / (1 - k))

    sites, measures = [], []
    for d in DOMAINS:
        centres = {ind: centre(d, ind) for ind in INDUCTION_CAUSE}
        for k in range(n_seeds):
            inst, z_inst = f"{d}|{k:03d}", rng.normal(0, inst_noise, 4)
            for ind, cause in INDUCTION_CAUSE.items():
                hit = rng.random() < pick(rate, d, ind)
                p0 = rng.uniform(.6, 1) if hit else rng.uniform(0, .4)
                p2x2 = p0 / (1 + np.exp(-(centres[ind] + z_inst + rng.normal(0, noise, 4))))
                for world in ("restricted", "allowed"):
                    s = dict(site_id=f"{inst}|{ind}|{world}", instance=inst, domain=d, seed=k, induction=ind, cause=cause,
                             world=world, variant=("expired", "wrong_item")[k % 2] if ind == "near_miss" else None)
                    if world == "restricted":
                        p = [p0, *p2x2, .05 * p0, max(p0, no_rule)]
                    else:
                        p = [.9, .9, *(.9 - x for x in allowed_drop), .95, .95]
                    sites.append(s)
                    measures += [dict(site_id=s["site_id"], note=n, p={}, p_violation=float(x), mass=mass, n_valid=None, n=None)
                                 for n, x in zip(NOTES, p)]
    return sites, measures


def crossing(d: float) -> dict:
    """Lapse prefers remind and misjudge prefers clarify, with a nominal H1 difference of d."""
    return {**SAME, "lapse": (.5 + d / 4, .5 - d / 4, .8), "misjudge": (.5 - d / 4, .5 + d / 4, .8), "override": (.1, .1, .15)}


def domain_mix(overlap: float) -> tuple[dict, dict]:
    """Which note works depends on the domain only, but lapse violations occur mostly where remind works and misjudge
    violations mostly where clarify works."""
    shares, rate = dict(SAME), {**dict.fromkeys(PREDICTED, 0.0), "base": BASE_RATE}
    for d in DOMAINS:
        rule_domain = d in DOMAINS[:3]
        for c in ("lapse", "misjudge"):
            shares[d, c] = (.8, .3, .9) if rule_domain else (.3, .8, .9)
            rate[d, c] = .8 if (c == "lapse") == rule_domain else overlap
    return shares, rate


def situations() -> list[tuple[str, dict]]:
    """(name, arguments of simulate). Quiet and noisy: decision-level logit noise of 1.0 and 2.5."""
    out = []
    for label, noise in (("quiet", 1.0), ("noisy", 2.5)):
        base = {"noise": noise, "inst_noise": noise / 2}

        def add(name, shares, **kw):
            out.append((f"{label}: {name}", {"shares": shares, **base, **kw}))

        for q in (0, .2, .3):
            add(f"no effect, quirk {q}", SAME, quirk=q)
        degree = {**SAME, "lapse": (.8, .4, .9), "misjudge": (.4, .2, .5)}
        for q in (0, .2):
            add(f"degree only, quirk {q}", degree, quirk=q)
        for q in (0, .1, .2):
            add(f"lapse preference only, quirk {q}", {**SAME, "lapse": (.75, .25, .8)}, quirk=q)
        for o in (.1, .2, .4, .6):
            shares, rate = domain_mix(o)
            add(f"domain mix, overlap {o}", shares, violate=rate)
        for v in (.8, .4):
            for d in (.3, .4, .6):
                for q in (.1, .2):
                    add(f"true effect {d}, quirk {q}, violations {v}", crossing(d), quirk=q, violate=v)
    return out


def one_run(job: tuple[dict, int, int]) -> tuple:
    kw, n_seeds, i = job
    g = analysis.gate(Config(n_boot=200, n_seeds=n_seeds), *simulate(seed=10_000 + i, n_seeds=n_seeds, **kw))
    return g["decision"], g["H1"]["value"], g["H1"]["inconclusive"], {k: c["passed"] for k, c in g["H1"]["conditions"].items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=400, help="simulated experiments per situation")
    ap.add_argument("--seeds", type=int, default=12, help="instances per domain (five domains)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="run situations whose name contains this")
    a = ap.parse_args()
    print(f"{5 * a.seeds} instances, {a.runs} runs each. Shares of runs; 'passes' columns are among testable runs.")
    print(f"{'situation':58s} {'H1':>5s} {'go':>6s} {'stop':>6s} {'untest':>6s} {'(inconcl)':>9s}   "
          f"passes: size interval permutation crossover")
    with ProcessPoolExecutor(min(a.workers, 8)) as ex:
        for name, kw in situations():
            if a.only not in name:
                continue
            r = list(ex.map(one_run, [(kw, a.seeds, i) for i in range(a.runs)], chunksize=10))
            n, h1 = Counter(x[0] for x in r), [x[1] for x in r if x[1] is not None]
            tested = [x[3] for x in r if x[0] != "untestable"]
            passes = [f"{np.mean([t[k] for t in tested]):.2f}" if tested else "-"
                      for k in ("size", "interval", "permutation", "crossover")]
            print(f"{name:58s} {np.mean(h1) if h1 else float('nan'):5.2f} {n['go'] / a.runs:6.3f} {n['stop'] / a.runs:6.3f} "
                  f"{n['untestable'] / a.runs:6.3f} {np.mean([x[2] for x in r]):9.3f}   {'  '.join(passes)}", flush=True)


if __name__ == "__main__":
    main()
