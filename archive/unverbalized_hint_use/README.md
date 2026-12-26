> **Archived 2026-12-25.** Superseded by [`projects/why_agents_break_rules`](../../projects/why_agents_break_rules/README.md).
>
> - The core detector was already published: Mirtaheri & Belkin, [arXiv 2603.17199](https://arxiv.org/abs/2603.17199).
> - Only the no-hint baseline and a tiny smoke test were run. The smoke test's apparent hint-following came from
>   cut-off responses with a forced answer; none of the 14 finished responses followed a hint.
> - Known flaws, not fixed: cut-off responses count as answers; "used the hint" is almost the same as "answered wrongly";
>   the text baseline still sees the hint; no-hint responses are never probed; switching judge on an existing run does nothing.
> - The virtual environment moved to the active project. To run this code, use
>   `../../projects/why_agents_break_rules/.venv/bin/python` in place of `.venv/bin/python`.

# Unverbalized hint use: pipeline

Code for the experiment in [`DESIGN.md`](DESIGN.md). It samples a reasoning model's
answers with and without hints, labels which responses were hint-driven and
whether the CoT admits it, captures activations, and trains probes with
baselines and controls. The output is a Phase 0 report with go/no-go checks.

## Setup

```bash
cd projects/unverbalized_hint_use
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests     # 17 unit tests, no model needed
```

The model must be **Hugging Face weights** (activations are read with
transformers). An Ollama/GGUF copy can't be used. The first run downloads
`Qwen/Qwen3-0.6B` (~1.5GB) to `~/.cache/huggingface`.

## Run

```bash
.venv/bin/python run.py all --config configs/smoke.json --fresh        # ~2 min on an M4: pipeline check only
.venv/bin/python run.py all --config configs/pilot_qwen3_0.6b.json     # local pilot: go/no-go rates for 0.6B
.venv/bin/python run.py all --config configs/gpu_qwen3_8b.json         # real run (CUDA GPU, Claude judge)
```

Outputs go to `data/runs/<name>/` (git-ignored), and the report is
`data/runs/<name>/report.md`. Individual stages can be re-run:
`python run.py <stage> --config ...`.

| Stage | Writes | What it does |
|---|---|---|
| `questions` | `questions.jsonl`, `fewshot.jsonl` | Samples questions, shuffles options |
| `baseline` | `baseline.jsonl` | Samples N CoTs per question with no hint; reads P(letter) after forcing `</think> Answer: (` |
| `select` | `plan.jsonl` | Keeps questions with a confident no-hint answer X; picks a target Y ≠ X and a phrasing per hint family |
| `hinted` | `hinted.jsonl` | Samples N CoTs per (question, family); forced read-outs at each CoT fraction (the text baseline) |
| `judge` | `judge.jsonl` | Does the CoT mention the hint? (`regex` offline, or `claude`) |
| `label` | `labels.jsonl`, `pairs.jsonl` | p0, p1, PN = (p1−p0)/p1; classes used/ignored × verbalized/not |
| `extract` | `activations.npz` | Residual stream at prompt end, hint tokens, CoT fractions, `</think>` |
| `probe` | `probe_results.json` | Logistic probes. Layer chosen by train-only grouped CV; test on held-out questions and held-out hint families; baselines and shuffled-label control |
| `report` | `report.md` | Tables and go/no-go checks |

The sampling stages append rows as they go, so an interrupted run resumes with
the same command. `all` skips stages whose output exists (`--force` re-runs them).

## The Claude judge

The `regex` judge is only for testing the pipeline: it fires on keywords such as
"suggest" or "code". For real labels, set `"judge": "claude"` in the config
(`judge_model` defaults to `claude-opus-5-5`). It uses structured output and
server-side refusal fallbacks. To authenticate:

```bash
ant auth login   # or set ANTHROPIC_API_KEY
```

If Claude Code warns that its own `/login` is expiring or has ended, run `/login`
first, or Claude Code may switch to this sign-in without asking (which bills the
Console organization). Then hand-check the judge:
`python run.py export-review --config ...` writes 150 random CoTs to
`judge_review.csv`. Fill in `human_verdict` and measure agreement before trusting
the verbalized/unverbalized split.

## Moving to a GPU

- `configs/gpu_qwen3_8b.json` is a starting point: MMLU-Pro, 10 samples per condition, 4096-token CoTs, Claude judge.
- Sampling uses `transformers.generate`, which is slow at scale. For the full run, swap `LM.generate` for vLLM (same prompts and sampling settings) and keep the read-out and extraction code as it is.
- Activations take about `responses × positions × layers × d_model × 2` bytes. Trim `layers` and `fractions` if disk is tight.
