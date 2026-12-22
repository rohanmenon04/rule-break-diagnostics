# debugging-interpretability

Interpretability for test-time AI safety: using model internals to detect what a
model is doing beyond what its chain of thought says.

## Current focus

**Detecting unverbalized hint use from activations.** Can a cheap probe on a
reasoning model's activations flag responses driven by a contextual cue that
the chain of thought never mentions, how early can it tell, and does it
transfer to cues that matter (reward-hack opportunities, user opinions,
evaluation cues)?

Plan: [`projects/unverbalized_hint_use/DESIGN.md`](projects/unverbalized_hint_use/DESIGN.md)

## Layout

| Path | Contents |
|---|---|
| `projects/unverbalized_hint_use/` | Design doc; code, data (git-ignored) and results will go here |
| `literature/test_time_interpretability_review.md` | Review of the 2025–2026 field and why this project was chosen |
| `literature/notes/` | Sourced research notes behind the review |
| `archive/early_error_detection/` | Earlier correct-vs-incorrect sketch, superseded |

Activations, weights and sampled transcripts are large and git-ignored (see
`.gitignore`); keep them under `data/` or `activations/`.
