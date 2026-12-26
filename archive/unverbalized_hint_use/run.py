"""Command-line entry point.

    python run.py all --config configs/smoke.json
    python run.py <stage> --config ...   # questions baseline select hinted judge label extract probe report
    python run.py export-review --config ...
"""
from __future__ import annotations

import argparse
import shutil
import time

from hintuse import pipeline
from hintuse.config import Config

STAGES = ["questions", "baseline", "select", "hinted", "judge", "label", "extract", "probe", "report"]
NEEDS_MODEL = {"baseline", "hinted", "extract"}
OUTPUTS = {  # a stage is skipped in `all` when its output exists (sampling stages also resume row by row)
    "questions": "questions.jsonl", "select": "plan.jsonl", "label": "labels.jsonl",
    "extract": "activations.npz", "probe": "probe_results.json",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES + ["all", "export-review"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true", help="re-run stages in `all` even if outputs exist")
    ap.add_argument("--fresh", action="store_true", help="delete the run directory first")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    if args.fresh and cfg.run_dir.exists():
        shutil.rmtree(cfg.run_dir)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    saved = cfg.run_dir / "config.json"
    if saved.exists() and Config.load(saved) != cfg:
        print(f"warning: {args.config} differs from the config this run started with ({saved}); "
              "use --fresh or a new name if that was not intended")
    cfg.save(saved)

    if args.stage == "export-review":
        pipeline.export_review(cfg)
        return

    stages = STAGES if args.stage == "all" else [args.stage]
    lm = None
    for st in stages:
        out = OUTPUTS.get(st)
        if args.stage == "all" and not args.force and out and (cfg.run_dir / out).exists():
            print(f"[{st}] output exists, skipping (use --force to redo)")
            continue
        if st in NEEDS_MODEL and lm is None:
            from hintuse.model import LM

            t = time.time()
            lm = LM(cfg.model_id, cfg.device, cfg.dtype)
            print(f"[model] loaded {cfg.model_id} on {lm.device} ({lm.dtype}) in {time.time() - t:.0f}s")
        fn = getattr(pipeline, f"stage_{st}")
        fn(cfg, lm) if st in NEEDS_MODEL else fn(cfg)


if __name__ == "__main__":
    main()
