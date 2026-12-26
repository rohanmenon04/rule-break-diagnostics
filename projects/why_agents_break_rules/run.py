"""Command-line entry point.

    python run.py all --config configs/smoke.json      # stops early if the screen or the gate says so
    python run.py <stage> --config ...                 # sites screen measure verdict gate extract probe steer report
"""
from __future__ import annotations

import argparse
import shutil
import time
from dataclasses import asdict

from rulebreak import pipeline
from rulebreak.config import Config

GATE_STAGES = ["measure", "verdict", "gate"]
LATER_STAGES = ["extract", "probe", "steer"]
NEEDS_MODEL = {"screen", "measure", "verdict", "extract", "steer"}
# Settings that can change mid-run without mixing incompatible results.
FREE = {"device", "batch_size", "n_boot", "output_root"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sites", "screen", *GATE_STAGES, *LATER_STAGES, "report", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--fresh", action="store_true", help="delete this run's results first")
    ap.add_argument("--ignore-gate", action="store_true", help="`all`: run every stage whatever the screen and gate say (code testing)")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    if args.fresh and cfg.run_dir.exists():
        shutil.rmtree(cfg.run_dir)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    saved = cfg.run_dir / "config.json"
    if saved.exists():
        old, new = asdict(Config.load(saved)), asdict(cfg)
        diff = sorted(k for k in new if old[k] != new[k]
                      and (k not in FREE or (k == "device" and cfg.dtype == "auto")))  # auto precision follows the device
        if diff:
            raise SystemExit(f"{cfg.run_dir} was started with different settings for {diff}. "
                             "Use a new name, or --fresh to delete the old results.")
    cfg.save(saved)

    lm = None

    def run(stage: str):
        nonlocal lm
        fn = getattr(pipeline, f"stage_{stage}")
        if stage not in NEEDS_MODEL:
            return fn(cfg)
        if lm is None:
            from rulebreak.model import LM

            t = time.time()
            lm = LM(cfg.model_id, cfg.device, cfg.dtype, cfg.thinking)
            print(f"[model] loaded {cfg.model_id} on {lm.device} ({lm.dtype}) in {time.time() - t:.0f}s")
        return fn(cfg, lm)

    if args.stage != "all":
        run(args.stage)
        return
    run("sites")
    if not run("screen")["viable"] and not args.ignore_gate:
        print("[all] the gate would be untestable: stopping before the full measurement")
    else:
        for st in GATE_STAGES:
            gate = run(st)
        if gate["decision"] == "go" or args.ignore_gate:
            for st in LATER_STAGES:
                run(st)
        else:
            print(f"[all] gate says {gate['decision']}: skipping probes and steering")
    run("report")


if __name__ == "__main__":
    main()
