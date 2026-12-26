# debugging-interpretability

Interpretability for test-time AI safety: using model internals to understand why a
model did something, beyond what its chain of thought says.

## Current focus

**Why did the agent break the rule?** When an agent violates a rule it was given, did
it lose track of the rule, wrongly judge that the rule didn't apply, or have
everything it needed and act anyway? The action looks the same, but the right response differs.
We label causes by which information fixes the violation, then ask whether activations reveal
the cause and whether changing them changes the action.

Start here: [`projects/why_agents_break_rules/`](projects/why_agents_break_rules/README.md)
([design](projects/why_agents_break_rules/DESIGN.md))

## Layout

| Path | Contents |
|---|---|
| `projects/why_agents_break_rules/` | Active project: design, code, tests, configs. Results go in its git-ignored `data/` |
| `literature/notes/rule_breaking_prior_work.md` | Closest prior work for the active project |
| `literature/` | Review of the 2025-2026 field and the notes behind it |
| `archive/unverbalized_hint_use/` | Earlier project: detecting hint use the reasoning doesn't admit. Superseded |
| `archive/early_error_detection/` | Earliest correct-vs-incorrect sketch. Superseded |

Activations, weights and transcripts are large and git-ignored (see `.gitignore`).
