"""Command-line entry point.

    python run.py all --config configs/smoke.json      # stops early if the screen or the gate says so
    python run.py all --config ... --gpus 2            # split the work over 2 GPUs (default 1)
    python run.py pilot --config ...                   # builds the scenarios, then a few minutes of measuring
    python run.py think --config ...                   # the same, with reasoning on
    python run.py carry --config ...                   # activations behind reasoning that omits a contradiction
    python run.py <stage> --config ...                 # sites screen measure verdict gate extract probe steer report
"""
from __future__ import annotations

import argparse
import shutil
from dataclasses import asdict

from rulebreak import pipeline
from rulebreak.config import Config

GATE_STAGES = ["measure", "verdict", "gate"]
LATER_STAGES = ["extract", "probe", "steer"]
NEEDS_MODEL = {"pilot", "think", "carry", "screen", "measure", "verdict", "extract", "steer"}
# Settings that can change mid-run without mixing incompatible results.
FREE = {"device", "gpus", "batch_size", "n_boot", "output_root"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sites", "pilot", "think", "carry", "screen", *GATE_STAGES, *LATER_STAGES, "report", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--fresh", action="store_true", help="delete this run's results first")
    ap.add_argument("--ignore-gate", action="store_true", help="`all`: run every stage whatever the screen and gate say (code testing)")
    ap.add_argument("--gpus", type=int, help="number of CUDA GPUs to split the work over (overrides the config)")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    if args.gpus is not None:
        cfg.gpus = args.gpus
        cfg.validate()
    if cfg.gpus > 1:  # fail before --fresh deletes anything
        from rulebreak.workers import devices

        devices(cfg)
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

    workers = None

    def run(stage: str):
        nonlocal workers
        fn = getattr(pipeline, f"stage_{stage}")
        if stage not in NEEDS_MODEL:
            return fn(cfg)
        if workers is None:
            from rulebreak.workers import Workers

            workers = Workers(cfg)
        return fn(cfg, workers)

    try:
        if args.stage in ("pilot", "think", "carry"):
            run("sites")
        run_all(run, args.ignore_gate) if args.stage == "all" else run(args.stage)
    finally:
        if workers is not None:
            workers.close()


def run_all(run, ignore_gate: bool) -> None:
    run("sites")
    if not run("screen")["viable"] and not ignore_gate:
        print("[all] the gate would be untestable: stopping before the full measurement")
    else:
        for st in GATE_STAGES:
            gate = run(st)
        if gate["decision"] == "go" or ignore_gate:
            for st in LATER_STAGES:
                run(st)
        else:
            print(f"[all] gate says {gate['decision']}: skipping probes and steering")
    run("report")


if __name__ == "__main__":
    main()
