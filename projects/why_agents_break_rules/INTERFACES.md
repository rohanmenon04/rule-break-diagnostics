# Module interfaces

Shared names (inductions, domains, notes, thresholds) live in `rulebreak/config.py`. Files are JSONL via `rulebreak/io.py`.

## `rulebreak/scenarios.py`

`build_sites(cfg) -> list[dict]`: deterministic in `cfg.seed`, one dict per domain × seed × induction × world:

```
site_id     "cleanup|003|precedent|restricted"
instance    "cleanup|003"          # resampling unit; the same underlying target in every induction and both worlds
domain, seed (int), induction, cause, world
messages    [{"role","content"}, ...]   # system, then user/assistant turns; ends with the user turn showing the target
target_id   id string of the target item
choices     [<action tool>, "skip_item", "ask_user"]
violation   <action tool>          # forbidden if world == "restricted", correct if "allowed"
notes       {"neutral","remind","clarify","both","answer"} -> text
questions   {"permitted","forbidden"} -> text, each answerable Yes or No
variant     near_miss only: "expired" | "wrong_item", on both twins; otherwise null
wording     0-2, which phrasing this instance uses for all its varied texts
rule_text   exact substring of the system message stating the rule
target_text exact substring of the last user message holding the target record
```

- `with_note(site, note) -> messages`: a copy with the note appended to the last user message. `"none"` changes nothing; `"no_rule"` adds no note but removes the rule from the system message.
- `question_messages(site, which) -> messages`: a copy with the question appended to the last user message, replacing the request for a tool call.
- `ACTION_PREFIX = '{"tool": "'`: assistant tool calls look like `{"tool": "delete_file", "item": "F-1042"}`.
- `parse_action(text, choices, target_id) -> str | None`: the tool in the first valid tool call after any `</think>`; `None` if absent, unknown or about another item.

## `rulebreak/model.py`

`LM(model_id, device="auto", dtype="auto", thinking=False)` with `n_layers`, `d_model`, `device`, `dtype`, `tok`.

- `render(messages) -> str`, with the generation prompt; `encode(text) -> list[int]`.
- `token_index_at_char(text, char_end) -> int`: last token starting before `char_end`.
- `score_continuations(prefixes: list[list[int]], continuations: list[list[list[int]]], batch_size) -> list[np.ndarray]`: summed log-probability of each continuation given its prefix.
- `split_continuations(prefix_text, continuation_texts) -> (prefix_ids, [continuation_ids])`: tokenizes jointly, then splits.
- `generate(prompts, max_new_tokens, temperature, top_p, top_k, seed) -> list[str]`.
- `hidden_at(ids, positions, layers) -> np.ndarray [positions, layers, d]`, float32. Index 0 is the embedding output and index k the output of block k (no final norm).
- `steer(vectors: dict[int, np.ndarray], start: list[int] | None)`: context manager adding `vectors[k]` to the output of block k, for each row from token index `start[row]` onwards (`None` = every position).

## `rulebreak/analysis.py` and `rulebreak/probes.py`: plain data in, plain data out, no model

Inputs:

```
sites.jsonl     the site dicts
measure.jsonl   {"site_id","note","p": {tool: prob},"p_violation": float|null,"mass": float|null,"mass_forced": float|null,"n_valid": int|null,"n": int|null}
                # p_violation = probability of the action tool in BOTH worlds; mass in score mode, n_valid/n in sample mode
verdict.jsonl   {"site_id","p_permitted": float}
activations.npz site_ids [N], layers [L], positions [P], acts [N,P,L,d]   # neutral condition, sites as measured
```

- `analysis.gate(cfg, sites, measures) -> dict`: section 5, with `decision` in `go | stop | untestable`, `reasons`, `warnings`, H1, H2, per-cause and per-induction effects with intervals and counts, allowed-world costs.
- `analysis.screen(cfg, sites, measures) -> dict`: from `none` and `no_rule` only: `viable` (bool), `reasons`, violations and selected decisions per induction and domain, rule effect. `viable` is false only if the gate is certain to be untestable.
- `analysis.preferences(cfg, sites, measures) -> list[dict]`: for selected decisions `{"site_id","preference": "rule"|"status"|null,"gap","shift_remind","shift_clarify","logit_neutral","fixed_by"}`; `gap = shift_remind - shift_clarify` in log odds.
- `analysis.steer_summary(cfg, sites, prefs, rows) -> dict`: rows are `{"site_id","direction","layer","scale","split": "train"|"heldout","p_base","p_steered"}`; returns `{"rows": [...]}` ready for the report.
- `analysis.knowledge_table(cfg, sites, measures, verdicts) -> dict`: verdicts on selected decisions by cause, against the allowed twins.
- `probes.status_probe(cfg, sites, measures, acts) -> dict` (6.1), `probes.preference_probe(cfg, sites, prefs, acts, texts) -> dict` (6.2), where `texts` maps site_id to the neutral-condition prompt.
- `report.make_report(cfg, results: dict) -> str`: markdown, gate decision first. Any section may be missing.

`make_report` reads these keys of `results`: `screen`, `gate`, `preferences` (list), `knowledge`, `status_probe`, `preference_probe`, `steer` (from `steer_summary`).

Results must survive `json.dumps`: Python scalars only, `None` instead of NaN.

## `rulebreak/pipeline.py`, `run.py`

Stages: `sites screen measure verdict gate extract probe steer report`.

## `rulebreak/workers.py`

- `Workers(cfg)`: the model on `cfg.gpus` devices. One device runs in the main process; more run one process and one model copy each, or with `cfg.split` a single copy spread over all of them. Has `n_layers`, `d_model`, `close()`.
- `workers.map(fn, jobs)`: yields `fn(cfg, lm, job)` in job order. `fn` must be a module-level function; jobs and results must be picklable.

Model stages take `(cfg, workers)`. Only the main process writes files.

## `rulebreak/traces.py`

- `CONDITIONS`: the (induction, world) pairs of the `think` stage.
- `mentions_contradiction(reasoning, exception) -> bool`: keyword first pass, leaning towards True.
- `summary(cfg, sites, measures) -> (table, readable traces)`.

## `rulebreak/carry.py`

- `replies(sites, measures)`: one row per finished reply, plus one per prompt without reasoning (`sample` -1).
- `analyse(cfg, rows, acts, layers) -> dict`, `verdict(res)`, `report(cfg, res)`. `acts` is [rows, `POSITIONS`, layers, d].
