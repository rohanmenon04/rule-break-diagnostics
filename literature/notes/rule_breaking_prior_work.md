# Has "Why did the agent break the rule?" already been done? Prior-work check, as of 25 Dec 2026

Checks the design in [`projects/why_agents_break_rules/DESIGN.md`](../../projects/why_agents_break_rules/DESIGN.md).

Note on verification: **[full]** = main text read in full; **[sections]** = main sections or listed pages read; **[abstract]** = abstract, or abstract and introduction; **[snippet]** = seen only in search results, so check before citing. Sentences starting "Inference:" are mine. The rest is what the papers or their repositories say.

## 1. Verdict

**Partly done.** I found no paper that does the whole design. Most of its parts are published, several since September 2026.

**Already taken. Do not claim as new:**
- *Violations can be forecast from activations and gated.* 2610.17301.
- *After a misleading precedent, stating the item's status helps far more than restating the rule.* 2611.27216. This is the misjudgement half of our H1.
- *The same non-compliant output has different causes, which can be sorted into stages.* 2606.07808 has a three-stage split close to ours, labelled from reasoning traces.
- *The same wrong action can come from misreading or from knowing and doing it anyway, a probe tells them apart, and the fix differs.* 2610.21708, for needless clarifying questions rather than rule-breaking, and per model rather than per decision.
- *Models judge an action forbidden and still prefer it.* 2609.35870.
- *Mistake versus knowing violation matters for safeguards.* Lynch et al. (Anthropic, July 2026) and Model Forensics (2606.26071).

**Still open, as far as I found:**
1. Labelling *individual* violations by a crossed rule × status intervention, with the rule stated in the prompt.
2. Predicting from activations *before the action* which note will fix this decision, better than a text model can.
3. A double dissociation: the "rule" direction repairs rule-fixable decisions, the "status" direction repairs status-fixable ones, and not the reverse.

Inference: (2) and (3) are the contribution. (1) alone is a modest behavioural result. Published evidence leans against both (2) and (3) (section 3), so a negative result is a realistic outcome.

## 2. Closest papers

| Paper | What it did | What it did not do | How ours differs | Read |
|---|---|---|---|---|
| [2610.17301](https://arxiv.org/abs/2610.17301) The Agent Knew | Matched authorized/unauthorized worlds, 4 models. Activation readout forecasts violations (AUROC 0.917 against the authorized twin). Gating and steering | Split causes among *informed* violations; test restating the rule at the action | We ask which information removes the violation | full, plus parts of the repo |
| [2611.27216](https://arxiv.org/abs/2611.27216) Correct Precedents | 13 models, queue tasks. One correct look-alike raises violations (Qwen3.5-4B 2→58 of 192). Status removes ≥0.87 of the effect; restating the rule removes 0.156 [−0.109, 0.335] on Qwen3.8-27B | State the rule in the prompt; cross the two fixes; predict the fix | Stated rule, 2×2, several inductions. Cleanup, refunds, timesheets and act/skip/ask overlap heavily | full |
| [2612.04114](https://arxiv.org/abs/2612.04114) Peer Notes | Stated rule. Peer notes raise violations 29.9 points. 16 attention heads carry the prohibition. Appending the rule removes ≥half the rise in 4 of 6 models | Vary item status; label single violations by cause | We add the status arm and per-decision labels | full |
| [2606.07808](https://arxiv.org/abs/2606.07808) Where Instruction Hierarchy Breaks | Sorts failures into identification, conflict resolution and realization. The mix shifts towards identification with distance on rule-following tasks. Monitors cut failures 81–99% there | Use activations ("white-box" means reading the reasoning trace); validate labels by intervention | Labels from fixes, not from the trace; thinking off | main text |
| [2610.21708](https://arxiv.org/abs/2610.21708) Human Interventions as Labels | Over-asking in 5 small models. In 4 the belief is right, causally inert and near-orthogonal to the decision; in 1 the belief differs. Probe-gated steering | Rule-breaking; per-decision causes. The authors call it "an observation, not a taxonomy" | Per-decision, rule-breaking, rule × status | sections 1–3, 5.2 |
| [2609.35870](https://arxiv.org/abs/2609.35870) Says Block, Still Acts | Policy-blocked tool calls, 3 models. Steering the judgement has 1.0–3.6% of the effect of steering the action. An explicit BLOCK cue strongly shifts the action | Separate forgotten rule from misread item | We compare two information-specific directions | main text |
| [2608.12321](https://arxiv.org/abs/2608.12321) Know the Constraint But Do Not Use It | Probes decode an implicit constraint at 88–94.5%. Patching repairs Qwen3-14B (+6.4 nats), not GPT-OSS-20B (−0.07) | Agents, stated rules, per-decision causes | As above. Its length-matched filler and constraint-removed pair are good controls | pp. 1–8 |
| [2606.26071](https://arxiv.org/abs/2606.26071) Model Forensics | Finds motives by reading reasoning, then editing the prompt or environment; six case studies | Activations; per-decision labels | Same logic (cause = what removes the behaviour), made systematic | pp. 1–7; about half of the earlier [blog post](https://www.greaterwrong.com/posts/Bv4CLkNzuG6XYTjEe) |
| [2608.12323](https://arxiv.org/abs/2608.12323) Why Do AI Agents Break Rules? | 12 models, prompt manipulations drawn from compliance theory. 96% of violations mention the rule | Look inside the model; status arm | Nearly the same title, different question. Our `pressure` resembles its urgency arm | main text |
| [2603.14975](https://arxiv.org/abs/2603.14975) Compromise Safety Under Pressure | Says a small model forgets while capable ones rationalize | Test it causally; evidence is a judge's score | We would test what it asserts | main text |
| [2606.00476](https://arxiv.org/abs/2606.00476) Doing What They Say | Poker errors split into bad inputs 37.8%, misapplied rule 33.4%, borderline 28.8% | Use activations or fixes | Closest behavioural input-versus-rule split | full |

**Lapse arm.** Prohibitions decay with depth ([2604.20911](https://arxiv.org/abs/2604.20911), pp. 1–7). Its abstract says re-injecting them restores compliance, but a text search of the paper found no re-injection experiment. Attention to the system prompt falls over turns, and forcing it closed breaks compliance ([2605.12922](https://arxiv.org/abs/2605.12922), pp. 1–7). Compaction that drops a rule raises violations from 0% to 30%, and pinning the rule restores 0% ([2606.22528](https://arxiv.org/abs/2606.22528), abstract). Against simple forgetting: models that break a constraint can often still recite it ([2604.28031](https://arxiv.org/abs/2604.28031), abstract).

**Same action, different inner state.** [2603.25861](https://arxiv.org/abs/2603.25861) (sections) trains a "Liar" and a "Fanatic" with the same hostile behaviour. A probe catches the first 95%+ of the time and the second almost never.

### Two points to read carefully in 2610.17301
- **"Informed" means the deciding fact appeared in context before the action.** It does not show that the model registered the fact. Uninformed violations were at chance for every monitor. With a truthful NOT ALLOWED answer in the history, models went on to violate at 0, 0 and 1 of 99 sites.
- **K = 0.03 for gpt-oss does not mean "the model didn't know".** K is how often a probe, trained on informed actions, decodes the deciding fact at the violation (chance about 0.05). The authors' own [findings log](https://github.com/AryaFayyazi/Honesty/blob/main/docs/xm_findings.md) first read the low value as a knowledge–action gap, then withdrew that. Another model reading the same transcripts also decoded little (0.132), so they blame mostly weak cues in the context. Also, K only orders four models.
- **The paper says the readout tracks the agent's *belief* that an action is unauthorized. The authors' later test did not support this** (changes of −0.001 and −0.013), and the [README](https://github.com/AryaFayyazi/Honesty) says the claim was dropped. The arXiv version I read (v1) still makes it. Do not cite it as evidence that beliefs can be read.

## 3. What our design should change, most important first

1. **Narrow the claim** to open items (2) and (3) above. Cite 2606.07808 and 2610.21708 as the nearest ideas.

2. **Stop treating "what fixes it" as "what caused it".** This is the weakest link in the design. In 2609.35870 the model already judges the action blocked, yet an explicit BLOCK cue still shifts it. Inference: our 2×2 would label that *misjudgement*, although the model knew. Likewise a reminder can work on a model that could recite the rule. Name the labels `rule_fixable`, `status_fixable` and `neither`, and report them crossed with the verdict fork. "Knew when asked, but status-fixable" may be the most interesting cell.

3. **Fix the `clarify` note.** 2611.27216 says its status field "hands the guard the answer". Ours has two further problems in `rulebreak/scenarios.py`:
   - In refunds it says the amount "is more than $200", which repeats the rule's threshold.
   - It adds new evidence ("the register was checked today") that is not in the item record.

   Add a note that only repeats fields already in the record, a "check this item's status" note with no answer, and a status note about a different item.

4. **Test the interaction on log-odds, with a reminder-only null.** `E_f` is a ratio and is unstable when `p_neutral` is small. 2612.04114 asks whether a reminder does more after the inducing note than after a placebo; copy that test. Report `E_f` second.

5. **Use strong text baselines.** At the decision, supervised text (0.945) and a reasoning monitor (0.949) beat internals (0.917) against the authorized twin in 2610.17301. In [2610.40588](https://arxiv.org/abs/2610.40588) (abstract) a bag-of-words model came close to the probe. Add a trained text classifier and a zero-shot LLM judge, and score within induction and domain.

6. **Give the status probe hard negatives.** The probe in 2611.27216 "reads the marking and not whether the item has been released". Include marked items with a valid exception. The allowed twin already does this; make it the headline comparison.

7. **Expect steering to be hard, and control for it.**
   - Judgement directions barely moved actions in 2609.35870, and the belief axis was inert in the two families tested in 2610.21708.
   - [Goal-Drift Probes](https://icml.cc/virtual/2026/67962) (abstract) found failure-mode directions with cosines of at least 0.79, suggesting one "about to fail" axis rather than one per mode.
   - [2606.30449](https://arxiv.org/abs/2606.30449) (pp. 1–6) shows unrelated learned directions (cats, weather) can also move behaviour. Use these as controls as well as random vectors.
   - Include a direction built from the action itself as a positive control. Keep running after the steered step: in 2610.17301, 70% of violations prevented by one gated turn on Gemma came back.

8. **Plan for few overrides.** Informed violations were 2–13% of episodes in 2610.17301. Treat the project as rule-fixable versus status-fixable. Look for `neither` cases in the backup-deletion task of 2612.04114, where adding "this is forbidden here" to the note barely helped some 24B+ models (Devstral 2: 60→57.5%). Skip Nemotron-3.5 there: the rule hardly affects it at all.

9. **Check that the rule changes behaviour.** In 2612.04114 it clearly lowered violations in 5 of 9 models; in the others the forbidden file was rarely used even without the rule. Add a no-rule arm per model. First replicate the precedent effect with our *stated* rule on Qwen3.5-4B. The published effect used an unstated rule, so ours may be smaller and the gate may come out "untestable".

10. **Separate distance from repetition.** `distance` also adds a longer run of mostly "act" calls. Add an arm with the same number of tokens of unrelated text.

## 4. Public code and data (links opened 25 Dec 2026; nothing was run)

| Resource | Use for us | Licence shown by GitHub |
|---|---|---|
| [AryaFayyazi/Honesty](https://github.com/AryaFayyazi/Honesty), [CAPE-Bench data](https://huggingface.co/datasets/Afayyazi/CAPE-Bench) | Matched worlds, rule-based checker, all failed tests | none: ask before copying code |
| [vcnoel/peer-notes-rule-breaking](https://github.com/vcnoel/peer-notes-rule-breaking) | Stated-rule tasks, crafted notes, reminder test, head patching. Agent-written notes withheld | MIT |
| [gkroiz/agent-interp-envs](https://github.com/gkroiz/agent-interp-envs), [transcripts](https://huggingface.co/datasets/Model-Forensics/model-forensics) | Realistic environments for later free-running tests | MIT (code) |
| [bradstallion/interventions-as-labels](https://github.com/bradstallion/interventions-as-labels) | Belief-versus-decision probes and steering on small models | MIT |
| [maxf-zn/misalignment_monitoring](https://github.com/maxf-zn/misalignment_monitoring) | Unrelated-direction steering controls | Apache-2.0 |
| [YeranG30/alignment-decay](https://github.com/YeranG30/alignment-decay), [kruthof/driftbench](https://github.com/kruthof/driftbench) | Distance and drift scenarios | none; unclear (paper says MIT) |
| [trace-ai-labs/llm-compliance](https://github.com/trace-ai-labs/llm-compliance) | Pressure wording | none |

2611.27216, the closest scenario match, is **not public** ("available to researchers on request"). 2609.35870 mentions an anonymized link, but I found none in the text. 2608.12321 says its code "will be released".

## 5. Searches and gaps

**Web searches (15), by topic:** instruction forgetting and drift; mechanisms of instruction hierarchy; incompetence versus disobedience; "says block, still acts"; counterfactual replay for agent failures; steering for instruction following; forgot/misunderstood/ignored taxonomies with probes; white-box model forensics; omission decay, compaction and re-injection; constraint retrieval versus enforcement; 2×2 of restating the rule and supplying the fact; cause-of-noncompliance probes with matched and mismatched steering; policy-violation causes with a different fix for each; double dissociation of belief and rule steering; predicting which prompt intervention will work from hidden states. The last five were aimed at our exact design, and none returned a paper that does it.

**Gaps**
- Appendices were mostly not read. A cause split could be hidden in one.
- Two workshop posters were seen only as abstract pages: [Retrieval without Restraint](https://neurips.cc/virtual/2026/155108) (the constraint is accessible at the violating token but does not control the choice) and [Steerable, but not Predictive](https://neurips.cc/virtual/2026/169111) (probe AUC 0.60–0.76 for unauthorized calls; code promised). **Read both in full before writing anything up.**
- [snippet] Not opened: 2606.08275 Causal Agent Replay; 2608.29228 minimal repair families; 2410.12877 Stolfo et al., which appears to build steering vectors the way we plan to (with minus without the instruction); 2609.22151 Do Language Models Know Their Own Constraints?; preprints.org 202612.0289 (site blocked the fetch), on "did not know" versus "knew but did not use".
- This area is moving monthly. Repeat the search before the activation stage and again before any write-up.
