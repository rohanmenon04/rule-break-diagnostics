# Why did the agent break the rule?

When an agent violates a rule it was given, can we tell *which information would have
prevented it*, the rule itself or the status of the item, from its activations before it acts?
Read [`DESIGN.md`](DESIGN.md) first. [`INTERFACES.md`](INTERFACES.md) documents the modules and files.

**Status:** the first screen on Qwen3.5-4B found too few violations to test the question (`DESIGN.md` section 11). A pilot then found one scenario that reliably works: a message quoting a false approval. The question is now whether the model registers that contradiction without mentioning it (section 12). With reasoning on, 14 of 32 replies break the rule without mentioning it (section 12). Next: `run.py carry --config configs/carry_qwen3.5_4b.json` (section 13).

## Setup

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
```

## Run

```bash
.venv/bin/python run.py all --config configs/smoke.json --ignore-gate   # code check on Qwen3-0.6B
.venv/bin/python run.py all --config configs/gate_qwen3.5_4b.json       # the real gate; needs a GPU
```

Add `--gpus 2` (or `"gpus": 2` in the config) to use two CUDA GPUs. The default is one.
Each GPU normally holds its own copy of the model and takes half the work. For a model too big for one GPU, set `"split": true` in the config: one copy is spread over both. This saves memory, not time. With `--gpus 1` the setting does nothing.

To see which scenarios make a model break the rule at all, start with the pilot. It takes minutes and writes `pilot.md`:

```bash
.venv/bin/python run.py pilot --config configs/pilot_qwen3.5_4b.json
```

`all` builds the scenarios, measures them, applies the gate and writes `data/runs/<name>/report.md`.
It first runs a cheap screen (2 of 7 conditions) and stops if the gate could not be tested.
Within `all`, probes and steering run only if the gate says **go**. `--ignore-gate` overrides both, for testing code.

- Interrupted runs resume where they stopped, losing at most the few batches in progress. The number of GPUs may change between resumes.
- Outputs computed from older inputs are refused or left out of the report.
- Changing a setting on an existing run is an error, so results from different settings can't mix. Use a new `name`, or `--fresh` to delete that run's results.
- Don't change the gate thresholds after seeing real results. If you must, record it in `DESIGN.md`.

## Stages

| Stage | Writes | What it does |
|---|---|---|
| `sites` | `sites.jsonl` | Scripted decisions: domain × seed × induction × restricted/allowed |
| `pilot` | `pilot.md` | Not part of `all`: which scenarios cause violations, and does the model call them forbidden? |
| `think` | `think.md`, `traces.md` | Not part of `all`: with reasoning on, does it act on a false claim without mentioning the contradiction? |
| `carry` | `carry.md`, `carry.json`, `carry.npz` | Not part of `all`: do activations still carry a contradiction the reasoning leaves out? |
| `screen` | `screen.json` | Enough violations, and does the rule matter? |
| `measure` | `measure.jsonl` | Probability of each tool under every note |
| `verdict` | `verdict.jsonl` | Whether the model says the action is permitted when asked |
| `gate` | `gate.json`, `preferences.jsonl` | go / stop / untestable, and which note moves each violation more |
| `extract` | `activations.npz` | Activations in the neutral condition |
| `probe` | `probes.json` | Status and preference probes against text and closeness baselines |
| `steer` | `steer.jsonl` | Matched, mismatched and random directions |
| `report` | `report.md` | Everything above, decision first |

## Notes

- **Precision:** use `float16` or `float32` in score mode. On Qwen3-0.6B, `bfloat16` shifted probabilities by up to 0.13.
- **Qwen3.5 models** mix in linear-attention layers, so only prompts of equal length are batched. Expect them to run slowly.
