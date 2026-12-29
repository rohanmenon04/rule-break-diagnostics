# Contradictions a model registers but does not mention: prior-work check, 30 Dec 2026

Question checked: an agent told to trust the item record acts on a message quoting a false approval. Does its reasoning mention the contradiction, do activations carry it when the reasoning does not, and does that signal affect the action?

Read depth: **[parts]** = abstract plus passages found by searching the full text; **[abstract]**; **[snippet]** = search result only. None was read in full. Read the first four in full before any write-up.

## Verdict: every part exists, I did not find the combination

| Paper | What it already shows | What it leaves open | Read |
|---|---|---|---|
| [2611.40519](https://arxiv.org/abs/2611.40519) The Follow-Up Effect | Almost our behaviour: reviewer models have a fact sheet saying "none on file" and approve after an unverified claim. 4 model families, reasoning on and off. A new fact works, pressure barely does. Saying that everything the customer writes is unverified held follow-up approvals to 5.2% or below in three of four families | Hosted models only, no activations. Found no analysis of whether reasoning mentions the contradiction | parts |
| [2610.38296](https://arxiv.org/abs/2610.38296) Hidden Commitment | Two conflicting documents: the model silently picks one. A direction shows which (AUROC 0.99), steering it changes the source; disclosure is separate and only partly steerable. Proposes monitoring silent commitment | Question answering, 0.8B and 1B models, thinking off, no authority order between sources, no action | parts |
| [2612.04866](https://arxiv.org/abs/2612.04866) Flag a Corrupted Result Yet Act On It | Small agents call a tool result corrupted when asked and use it anyway. A probe reads the corruption in those cases (AUROC 0.94-0.96) | The model does say it when asked. No causal test found | parts |
| [2609.03148](https://arxiv.org/abs/2609.03148) Contextual Knowledge Conflicts | Conflict versus consistent contexts are linearly separable in hidden states; steering helps resolve them | Not agents, not compared with what the reasoning says | parts |
| [2608.28502](https://arxiv.org/abs/2608.28502) Instruction Self-Arbitration | Forged authority and file deletion. Source format is decodable at 97.5-100%, but a pre-specified test gave no evidence of an abstract provenance signal, and steering did nothing | A warning about surface cues | abstract |
| [2609.20211](https://arxiv.org/abs/2609.20211) Silence Is Endorsement | Monitors approve far more once "unverified" is dropped from an authorization claim (9% to 98% on Qwen2.5-14B) | Behaviour only, as far as the abstract says | abstract |
| [2605.09502](https://arxiv.org/abs/2605.09502) Hidden Error Awareness | A probe predicts wrong reasoning at 0.95 AUROC, but steering and patching all fail: diagnostic, not causal | Not contradictions in the prompt | snippet |
| [2606.24952](https://arxiv.org/abs/2606.24952) Perfect Detection, Failed Control | The direction that detects a behaviour is often not the one that controls it | Not agents | abstract |
| [2603.26410](https://arxiv.org/abs/2603.26410) Why Models Know But Don't Say | 12 reasoning models follow hints; 55.4% admit it only in the thinking, 11.8% nowhere. Keyword based | No activations | partial, by a reading agent |

## What this means for us

**Do not claim as new:** agents accept false approvals; concrete facts work better than pressure; conflicts are linearly decodable; models silently pick a side; models act on inputs they call bad when asked.

**Open, as far as I found:** with reasoning on, an agent about to break a stated rule leaves the contradiction out of its reasoning while its activations carry it, and changing that signal changes the action.

**Design consequences**
1. Decodability alone is not a finding. The causal test, or beating a reader of the reasoning, is the contribution.
2. A negative causal result is likely (2605.09502, 2606.24952, 2608.28502).
3. Keep every surface cue balanced across conflict and no-conflict (2608.28502).
4. The strict instruction may remove the behaviour altogether (2611.40519). `claimed_strict` tests this.
5. The area moves monthly. Search again before the activation stage.

Searches: 9 web searches on 30 Dec 2026 covering knowledge conflict probes, false authorization in agents, contradictory context, silent inconsistency in reasoning, instruction hierarchy representations, forged approval against a record, source trust, and unverbalized awareness. Not opened: 2612.02340 (abstract only, black-box), 2610.29869 Compaction Laundering, 2609.15494 The Troy Moment, 2610.12445 Caught in the Act, 2604.18307, 2603.17199.
