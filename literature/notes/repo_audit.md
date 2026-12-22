# Audit of the `debugging-interpretability` repo: soundness, novelty, and fit to a test-time safety-monitoring goal

> **Path note (2026-12-22):** the files reviewed here were moved to `archive/early_error_detection/` with their layout unchanged. Read every repo path below (e.g. `research_notes/activation_analysis.md:L509`, `examples/README.md`, `reports/README.md`) as relative to that folder; line numbers are unchanged.

Scope: `research_notes/activation_analysis.md` (615 lines), `research_notes/circuit_analysis.md` (164 lines), `examples/README.md` (41), `examples/data_format.md` (114), `reports/README.md` (172). No executable `.py` files exist; all code is in Markdown blocks. Scripts named in `reports/README.md:118-136` (`generate_linear_probe_report.py`, `create_probe_viz.py`, `document_circuits.py`, `config/model_spec.yaml`) do not exist in the repo. Repo-file references below are written `file:Lstart-Lend`, and links point to the repo files using paths relative to this note.

Severity legend used below: **[BUG-FATAL]** = raises an exception or cannot run; **[BUG-SILENT]** = runs but gives wrong or meaningless results; **[METHOD]** = methodological or conceptual flaw; **[JUDGMENT]** = a design choice I would change, but one that is arguable.

---

## Q1. Technique-by-technique code audit: is it runnable, and what are the concrete bugs?

### Takeaway
None of the code blocks would run end to end. Nearly every block calls undefined helpers (`extract_activations`, `get_hidden_states`, `extract_all_layers`, `get_activations`, `get_single_neuron_activation`, `get_specific_neuron_activation`, `collect_error_case_activations`, `identify_error_neuron`, `model.get_attention_weights`). Beyond those stubs, there are many real logic bugs. The worst are: label conventions that flip between blocks, so the production alarm fires on *correct* outputs; `.flatten()` + `torch.cat` collapsing the sample axis everywhere; gradients computed under `torch.no_grad`; a percentile filter that keeps the top 95% instead of the top 5%; and `probe.coef_[1]` on a binary classifier. The code reads like LLM-generated scaffolding (plausible names, an undefined non-ASCII identifier `in正确`, consistent "layer X, head Y" mislabelling of neurons), not code that has ever been run.

### Cited Findings

**Technique 1: Linear probing ([activation_analysis.md:L15-117](../activation_analysis.md))**
- [BUG-FATAL] `ActivationCollector.__init__` ignores `model`, `target_layer` and `target_head` and stores none of them. `hook` has the wrong signature: PyTorch forward hooks are `(module, input, output)`, not `(layer_input, layer_output)`. The hook is never registered. `collect_batch` refers to a global `model`, an undefined `extract_activations`, and an unqualified `target_layer`. `collector` is never instantiated (L42) — [activation_analysis.md:L23-42](../activation_analysis.md); [PyTorch register_forward_hook docs](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook)
- [BUG-FATAL] `model(batch_texts)` passes raw strings. Hugging Face causal LMs take token IDs, and hidden states are returned only with `output_hidden_states=True` — [activation_analysis.md:L32](../activation_analysis.md); [HF model outputs docs](https://huggingface.co/docs/transformers/main_classes/output)
- [METHOD] The collector has a `target_head=3` argument, but the residual stream / hidden state at "blocks.7" has no head axis. This is the first of many head/neuron confusions — [activation_analysis.md:L24](../activation_analysis.md)
- [BUG-FATAL/METHOD] `torch.stack(correct_activations)` needs every activation to have the same shape. Variable-length prompts give `[seq, d]` tensors of different lengths. The code never chooses a token position (last prompt token, answer token, mean-pool) — [activation_analysis.md:L52-55](../activation_analysis.md)
- [METHOD] The probe is fit on all data (L60), then the data is split and the probe refit on the train split (L64-67). The second fit overwrites the first, so the final `classification_report` is on held-out data. But the first fit is useless, and the order invites reporting training accuracy. The loop that gathers "training data" iterates over `test_dataset` (L39) — [activation_analysis.md:L39, L57-70](../activation_analysis.md)
- [METHOD] The split is a random sample-level split with no grouping by prompt template or source, and the only metric is accuracy/F1 via `classification_report`. There is no AUROC, no TPR at a fixed FPR, no tuning of regularization `C` (default `C=1.0` with d≈4096 and small n), and no feature standardization — [activation_analysis.md:L57-70](../activation_analysis.md); [sklearn LogisticRegression docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [BUG-SILENT] **Labels flip between blocks**: correct=1/incorrect=0 here (L53, L55) and in `data_format.md:L81`, but correct=0/incorrect=1 in `probe_for_failure` (L92-93) and `identify_error_signatures` (L509) — [activation_analysis.md:L53-55, L92-93, L509](../activation_analysis.md); [data_format.md:L81](../../examples/data_format.md)
- [BUG-FATAL] `probe_for_failure`: `torch.cat([a.flatten() for a in activations_dict.values()])` builds one 1-D vector, not an `[n_samples, n_features]` matrix (L89). The docstring says the keys are layer names (L85), but the code reads `activations_dict['correct']` and `['incorrect']` (L92-93). `torch.topk(probe.coef_, 50)` fails because `coef_` is a NumPy array, and it would rank signed rather than absolute weights anyway (L100). `probe.score(...)` is on training data (L103). `labels` is undefined (L107) — [activation_analysis.md:L83-108](../activation_analysis.md)
- [BUG-FATAL] `train_layer_probes` fits a global, undefined `probe` on **one sample** ("Only fit on first sample for demo"). `LogisticRegression` raises a ValueError when the data has only one class. The function returns an empty list — [activation_analysis.md:L110-117](../activation_analysis.md); [sklearn LogisticRegression docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

**Technique 2: Activation maximization ([activation_analysis.md:L129-167](../activation_analysis.md))**
- [BUG-FATAL] The forward pass runs inside `with torch.no_grad()` (L147-149), and `x` is created without `requires_grad=True` (L141). `loss.backward()` therefore raises "element 0 of tensors does not require grad" — [activation_analysis.md:L141-153](../activation_analysis.md); [torch.no_grad docs](https://pytorch.org/docs/stable/generated/torch.no_grad.html)
- [BUG-SILENT] `output[neuron_index]` indexes the batch dimension of the model output, not a hidden neuron. The model's final output (logits) is not an internal neuron at all — [activation_analysis.md:L149](../activation_analysis.md)
- [METHOD] `x = torch.randn(1, 512)` feeds a continuous vector to an LLM whose input is discrete token IDs. The docstring promises an "image/text representation" (L138), but nothing maps the optimized vector back to tokens. Optimizing in embedding space without a fluency or nearest-token constraint gives off-manifold inputs — [activation_analysis.md:L135-142](../activation_analysis.md)
- [METHOD] The comment says "e.g., layer 7, head 12" for an "error neuron" (L160), and the interpretation claims this "reveals THE MODEL'S INTERNAL CATEGORIZATION of failure modes" (L166-167). Both are unsupported — [activation_analysis.md:L158-167](../activation_analysis.md)

**Technique 3: SAEs ([activation_analysis.md:L171-298](../activation_analysis.md))**
- [BUG-SILENT/METHOD] L1 is applied to `z` (L215) with no constraint on decoder column norms. The model can shrink `z` and inflate decoder weights, which defeats the sparsity penalty. Standard SAE training fixes decoder columns to unit norm (or, equivalently, weights the L1 term by decoder norm) — [activation_analysis.md:L207-220](../activation_analysis.md); [Towards Monosemanticity (Anthropic, 2023)](https://transformer-circuits.pub/2023/monosemantic-features)
- [JUDGMENT] `sparsity_target` is stored but never used (L193). The 0.9/0.1 loss weighting is arbitrary (L216). Training is full-batch for 1000 epochs on the whole dataset (L207-208). The loss recomputes the reconstruction by hand (L211) when `recon` is already available — [activation_analysis.md:L189-221](../activation_analysis.md)
- [METHOD] `dim_latent = int(d * 1.2)` (L244) is far too small. Public SAE suites use dictionaries many times wider than the residual stream: Gemma Scope ships widths from 16k up to about 1M latents for models with d_model in the low thousands. `train_error_sae` defaults to 4096 (L530), which is inconsistent with the 1.2x rule — [activation_analysis.md:L244, L530](../activation_analysis.md); [Gemma Scope paper](https://arxiv.org/abs/2408.05147)
- [METHOD] The SAE is trained only on the small labelled error dataset (L234-249). Public SAEs are trained on very large generic token corpora. See Gaps for exact token counts — [Gemma Scope paper](https://arxiv.org/abs/2408.05147)
- [BUG-FATAL] In `train_sae_for_debugging`, `act.flatten()` followed by `torch.cat` gives a 1-D tensor, so `len(X_train[0])` calls `len()` on a 0-d tensor (TypeError) (L237-246). `torch.tensor(labels)` on the strings 'correct'/'incorrect' fails (L238, L241). `error_samples` is unused — [activation_analysis.md:L225-251](../activation_analysis.md)
- [BUG-FATAL] `detect_error_signatures` declares `nonlocal current_latents`, but no enclosing scope binds that name, so Python raises a SyntaxError when the code is compiled (L264) — [activation_analysis.md:L263-266](../activation_analysis.md); [Python reference: nonlocal](https://docs.python.org/3/reference/simple_stmts.html#the-nonlocal-statement)
- [BUG-SILENT] `model.register_forward_hook(...)` is registered on the **whole model**, so `output` is the final `ModelOutput`/logits, not a layer's activations. The hook handle is never removed, so hooks pile up on repeated calls. `test_input`, `get_activations`, `error_training_data`, `extract_patterns_from_latents` and `correlate_with_output_errors` are undefined (L268-282) — [activation_analysis.md:L268-282](../activation_analysis.md)
- [BUG-SILENT] `identify_correlated_units`: `torch.abs(error_latents - correct_latents).mean(dim=0)` subtracts arbitrarily paired samples elementwise, which only works when the two sets have equal size. What is wanted is `|mean_err - mean_corr|`, ideally divided by a pooled standard deviation (the comment says "t-statistic like" but there is no variance term). Its arguments `latents` and `error_data` are ignored, and it uses undefined globals — [activation_analysis.md:L284-297](../activation_analysis.md)

**Technique 4: Single-neuron semantic probing ([activation_analysis.md:L313-389](../activation_analysis.md))**
- [BUG-FATAL] The call passes `labels=[...]` (L383), but the parameter is named `conceptual_labels` (L337), so Python raises TypeError (unexpected keyword). `model.num_neurons` is not a standard attribute (L379) — [activation_analysis.md:L337, L379-384](../activation_analysis.md)
- [BUG-FATAL] `y[probe.predict(features)[0]]` indexes the label array by a predicted *label string* such as 'incorrect' (IndexError). The intended object was `probe.classes_` (L367, L369) — [activation_analysis.md:L367-369](../activation_analysis.md)
- [METHOD] Accuracy is computed on the training data (L364), and the cutoff for "reliably detects" is 0.7 accuracy (L366). If 70% or more of samples belong to one class, *every* neuron passes by predicting the majority class. Scanning every 5th neuron (L379) against a fixed cutoff, with no multiple-comparison correction, gives many false "error neurons" — [activation_analysis.md:L364-389](../activation_analysis.md)
- [BUG-SILENT] `get_activation_distribution` builds a nonsensical `layers_activations` dict (`np.stack` on a scalar mean, `range(len(act.shape)-2)`), throws it away, and returns the raw list (L330-335). `if feature is not None` after `.item()` can never be false (L352) — [activation_analysis.md:L321-353](../activation_analysis.md)
- [JUDGMENT] Each neuron triggers a full pass over the dataset, so cost is O(N_neurons × N_samples) forward passes. Caching activations once would make this one pass — [activation_analysis.md:L345-347, L379](../activation_analysis.md)

**Technique 5: PCA / heatmaps ([activation_analysis.md:L397-458](../activation_analysis.md))**
- [BUG-FATAL] `np.concatenate([a.flatten() ...])` gives a 1-D array, and `PCA.fit_transform` needs 2-D input (L406, L411) — [activation_analysis.md:L406-411](../activation_analysis.md)
- [BUG-SILENT] The function is called once with only correct examples and once with only incorrect examples (L425-428), so no plot ever shows both classes, which defeats the purpose — [activation_analysis.md:L425-428](../activation_analysis.md)
- [BUG-FATAL] `in正确.activations` (L427-428) is a valid Python identifier (non-ASCII; "正确" is Chinese for "correct") but is never defined, so it raises NameError. It looks like an LLM-generation artifact — [activation_analysis.md:L427-428](../activation_analysis.md)
- [BUG-SILENT] The heatmap docstring says "which input tokens activate this neuron", but the x-axis is one tick per input *text*, not per token. It again takes `layer=..., head=...` for a "neuron" (L434-456) — [activation_analysis.md:L434-458](../activation_analysis.md)

**`AIErrorDetectionSystem` pipeline ([activation_analysis.md:L468-576](../activation_analysis.md))**
- [BUG-FATAL] `collect_baseline_data` returns local lists (L497) but never sets `self.correct_activations`, which `identify_error_signatures` and `train_error_sae` read (L506-507, L533). `identify_error_signatures` returns a dict but never sets `self.error_predictive_layers`, which `real_time_error_detection` reads (L552) — [activation_analysis.md:L478-552](../activation_analysis.md)
- [BUG-SILENT] `self.correct_activations[i]` (L506) indexes **sample i**, not layer i, given how the list was built (one entry per sample, L493). `self.model.layers` (L505) is `model.model.layers` on HF Llama — [activation_analysis.md:L493, L505-507](../activation_analysis.md)
- [BUG-FATAL] `torch.cat` of flattened tensors gives 1-D vectors, so `np.vstack` of two 1-D arrays has shape `(2, n·d)` while `y` has length `len(X_correct)+len(X_error)`, a shape mismatch (L506-510) — [activation_analysis.md:L506-510](../activation_analysis.md)
- [BUG-FATAL] `probe.coef_[1]`: for binary classification sklearn's `coef_` has shape `(1, n_features)`, so index 1 raises IndexError (L516) — [activation_analysis.md:L516](../activation_analysis.md); [sklearn LogisticRegression docs (coef_ shape)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [METHOD] Layers are kept if *training* accuracy exceeds 0.75 (L518-520). With d ≫ n, logistic regression can almost always separate the training set, so every layer would pass — [activation_analysis.md:L518-526](../activation_analysis.md)
- [BUG-FATAL] `probe.predict(activations[layer_idx].flatten().numpy())` passes a 1-D array, and sklearn needs a 2-D array (`.reshape(1, -1)`) (L554) — [activation_analysis.md:L554](../activation_analysis.md)
- [BUG-SILENT, safety-critical] It uses `predict` (hard 0/1 labels) instead of `predict_proba`, so the "probability" is 0 or 1. Training labels are error=1 (L509), yet `1 - prob.mean()` (L555) treats 1 as "correct". **The alarm is inverted: it fires CRITICAL on outputs the probe thinks are correct** — [activation_analysis.md:L509, L554-555](../activation_analysis.md)
- [BUG-FATAL/SILENT] `max(error_probabilities.values())` raises on an empty dict (L557). The 0.8 alarm threshold is uncalibrated (L559). `failure_reason` reports the probability of the *highest-index* layer, `error_probabilities[max(keys)]`, not the layer with the highest probability, and labels it "layers xx%" (L568). The SAE trained in Phase 3 is never used in Phase 4 — [activation_analysis.md:L530-575](../activation_analysis.md)

**Circuit analysis ([circuit_analysis.md](../circuit_analysis.md))**
- [BUG-SILENT] The hook is registered on the whole model (L49), so it fires once, with the final output. `hasattr(module, 'in_features')` is False for the top-level model (L44). `list(self.model.children()).index(module)` is meaningless (L45). `layer_idx not in ['input_layer']` compares an int to a list of strings and is always True (L46). The hook is never removed, so each call adds another — [circuit_analysis.md:L43-49](../circuit_analysis.md)
- [BUG-FATAL] `self.model.layers[i](output)` feeds the model's **final output (logits)** into transformer block i (L58). Blocks expect hidden states plus position and attention-mask inputs. `len(self.model.layers)` is evaluated before the `hasattr(self.model,'layers')` guard (L56-57). Each batch overwrites `activations_dict`, so only the last batch survives. `labels`/`target` are unused — [circuit_analysis.md:L51-61](../circuit_analysis.md)
- [BUG-SILENT] `find_error_detecting_neurons` loops `range(min(len(correct_all), len(error_all)))` and treats the leading axis as "layers" (L76). With the usage at L150-151, that axis is samples or logit rows. The raw mean difference is not normalized by variance (L81) — [circuit_analysis.md:L63-88, L150-151](../circuit_analysis.md)
- [BUG-SILENT] **Percentile logic is inverted**: `sorted_indices[:int(len * threshold_percentile/100)]` with 95 keeps the **top 95%** of neurons, not the top 5% (L99). With 99 (L159) it keeps 99% — [circuit_analysis.md:L90-112, L159](../circuit_analysis.md)
- [BUG-SILENT] A neuron index is stored under the key `'head'` (L104) and printed as "Layer X, Head Y" (L163). `self.model.layers[i].in_features[neuron]` would index an int, since `nn.Linear.in_features` is an int (L106) — [circuit_analysis.md:L101-107, L162-164](../circuit_analysis.md)
- [BUG-FATAL/METHOD] `analyze_attention_circuits` calls a non-existent `get_attention_weights(layer, head)` with **no input**, but attention patterns depend on the input. It hard-codes 16 heads (L124). `attn_weights[0]` on a `[q, k]` pattern is a matrix, so `argsort(...)[-3:]` picks rows, not key positions. Softmax rows already sum to 1, so dividing by the sum does nothing (L134). There is no correct-vs-error comparison at all — [circuit_analysis.md:L114-144](../circuit_analysis.md)
- [BUG-SILENT] `model(input)[:512]` slices the model output (logits / ModelOutput) along its first axis. It is not an activation. There is no `no_grad` (L150-151) — [circuit_analysis.md:L150-151](../circuit_analysis.md)

**Data formats ([examples/README.md](../../examples/README.md), [examples/data_format.md](../../examples/data_format.md))**
- [BUG-FATAL] The JSONL schema has doubled commas (`",,`) on L9-13 and `<int>`/`<float>` placeholders, so it is not valid JSON. The `math_002` sample omits the "required" `category` field (L27) — [data_format.md:L9-20, L27](../../examples/data_format.md)
- [BUG-FATAL] `json.dump` of `ndarray` values raises TypeError (not JSON-serializable). `open(path)` has no `"w"` mode, so it opens for reading. The path `examples/incorrect/` does not match the README's `incorrect_responses/`. `math_002` is "38 * 26" on L27 but "15 * 27" on L59 — [data_format.md:L57-70](../../examples/data_format.md); [examples/README.md:L13](../../examples/README.md)
- [BUG-SILENT] Comment errors: `activations.flatten()` is said to give `(num_samples, num_features)`, but it gives a 1-D array (L80). `(512, 8192).reshape(512, -1)` is said to give `(512, 32768)`, but it gives `(512, 8192)` (L84-85). `i`/`j` in the f-string are undefined (L112) — [data_format.md:L80-85, L112](../../examples/data_format.md)
- [METHOD] A single head's activation is listed as `hidden_dim=4096` (data_format.md:L49), but per-head outputs are d_head-sized (for example 128), not d_model. The activation format `(batch, num_layers, hidden_dim)` has **no token-position axis** and does not say which token is stored — [data_format.md:L49](../../examples/data_format.md); [examples/README.md:L40-41](../../examples/README.md)
- [METHOD] Label noise in the sample data: "When was the internet invented?" → "1983 (ARPANET)" is labelled `correct` (L28), a contestable label for a ground-truth dataset — [data_format.md:L28](../../examples/data_format.md)
- [METHOD] The JSON schema has no field for the model ID, generation seed, or whether the output was **generated by the probed model itself**. The `label` enum includes `unsafe`, but every probe is binary correct/incorrect — [data_format.md:L5-21](../../examples/data_format.md)

**Reports template ([reports/README.md](../../reports/README.md))**
- [METHOD] The "expected content" includes specific accuracies (layer_7 0.89, layer_8 0.76, layer_12 0.52), an undefined "probe_confidence 0.91", and a circuit with "confidence 0.87". None comes from an experiment. The circuit JSON says the model's "output_layer: Predicts 'incorrect' when hidden neurons disagree", which mixes up the *probe* with the *model*. Feature IDs such as `layer_7.head_12.001` mix heads, neurons and SAE features together — [reports/README.md:L21-35, L68-88, L103-107](../../reports/README.md)

### Inferences
- Counting definite fatal bugs, every code block has at least one, and most have several. The repo is best treated as a list of topics, not as code.
- Three bugs would cause harm if someone fixed only the obvious crashes: the inverted alarm (L509 vs L555), the inverted percentile filter (circuit_analysis.md:L99), and selecting layers and neurons by training accuracy. These produce confident but wrong outputs, not crashes.
- The recurring "layer X, head Y" naming for neurons, MLP units and SAE features suggests the author has not yet worked with a concrete activation API. TransformerLens hook names such as `blocks.7.hook_resid_post`, `blocks.7.attn.hook_z` and `blocks.7.mlp.hook_post` make these distinctions explicit.

### Gaps
- I did not execute any code. The bug list comes from static reading against PyTorch, sklearn and Python semantics, so it is high-confidence but not exhaustive.
- Exact token counts used to train the Gemma Scope / Llama Scope SAEs were not confirmed in this session. I only confirmed that they are trained on large generic corpora, which is orders of magnitude more data than a labelled error set.

---

## Q2. Conceptual and methodological errors (beyond bugs)

### Takeaway
The repo's central conceptual moves are mostly mistaken or unsupported: SAEs presented as a "non-linear" upgrade over probes, activation maximization on text, mean-difference neurons and concentrated attention heads called "circuits", and single-neuron semantics. The methodology lacks the controls that make probe results meaningful: held-out and OOD evaluation, baselines, controls for confounds, low-FPR metrics, causal validation, and adversarial testing.

### Cited Findings
- **The "SAEs learn non-linear feature combinations" claim is wrong** ([activation_analysis.md:L176-179](../activation_analysis.md)). An SAE is a linear encoder plus ReLU, followed by a linear decoder. Its features are linear directions in activation space, and it is unsupervised: it does not learn the correct/incorrect label at all. The SAE described in the repo is itself `Linear → ReLU → Linear` (L191-197) — [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features)
- Empirically, SAE-based probes do not consistently beat dense linear-probe baselines on activations. Across 113 datasets and difficult regimes (data scarcity, class imbalance, label noise, covariate shift), ensembles that added SAEs did not consistently outperform baseline-only ensembles — [Kantamneni et al., ICML 2025](https://arxiv.org/abs/2502.16681)
- Google DeepMind's interpretability team found that for harmful-intent detection on OOD jailbreaks, dense linear probes on the residual stream stayed near-perfect, while SAE-latent probes did worse. The team deprioritized SAE research as a result — [GDM, "Negative Results for SAEs on Downstream Tasks" (Mar 2025)](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/sae-negative-results)
- **Individual neurons are often polysemantic because of superposition**: models represent more features than they have neurons. That makes "neuron N detects math errors" ([activation_analysis.md:L305, L366-369, L589-590](../activation_analysis.md)) a poor default unit of analysis — [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html); [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features)
- **"Circuits" need causal evidence.** The standard tools are activation patching and ablation, path patching, ACDC, and attribution graphs. The repo has none of these: its "circuit discovery" is a per-neuron mean difference ([circuit_analysis.md:L63-88](../circuit_analysis.md)) and an attention-concentration filter ([circuit_analysis.md:L114-144](../circuit_analysis.md)) — [Heimersheim & Nanda, How to use and interpret activation patching](https://arxiv.org/abs/2404.15255); [Wang et al., IOI circuit](https://arxiv.org/abs/2211.00593); [Conmy et al., ACDC](https://arxiv.org/abs/2304.14997); [Anthropic, attribution graphs methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- **The attention-concentration heuristic is confounded by attention sinks.** Many heads put large attention mass on the first token, so "top-3 mass > 0.5" ([circuit_analysis.md:L131-136](../circuit_analysis.md)) would flag a large share of heads on most inputs, and it is nearly always true for short sequences — [Xiao et al., attention sinks / StreamingLLM](https://arxiv.org/abs/2309.17453)
- **Raw mean-difference neuron ranking is dominated by high-magnitude dimensions.** LLMs have a few "massive activation" dimensions that are orders of magnitude larger than the rest. Without standardization ([circuit_analysis.md:L81](../circuit_analysis.md); [activation_analysis.md:L292](../activation_analysis.md)), those dimensions top the list whatever the label — [Sun et al., Massive Activations in LLMs](https://arxiv.org/abs/2402.17762)
- **Probe accuracy alone does not show the model "represents" the concept.** Probing results need controls such as control tasks/selectivity and baselines, because expressive probes can learn the task themselves — [Hewitt & Liang, control tasks](https://arxiv.org/abs/1909.03368); [Belinkov, Probing Classifiers survey](https://arxiv.org/abs/2102.12452)
- **Error detectors trained on one dataset often fail to generalize to others.** Orgad et al. report that truthfulness signals are not universal and are encoded in multiple, distinct ways. The repo has no OOD split — [Orgad et al., LLMs Know More Than They Show, ICLR 2025](https://arxiv.org/abs/2410.02707)
- Probes predicting semantic entropy (a measure of model uncertainty) generalized OOD better than probes trained directly on accuracy labels. This suggests directly probing "correct vs incorrect", as the repo does, is not the most robust target — [Kossen et al., Semantic Entropy Probes](https://arxiv.org/abs/2406.15927)
- **Probes can track topic or surface features instead of the target property.** Deception probes sometimes fire on the *topic* of deception rather than deceptive intent, and follow-ups report false positives on fiction and role-play — [Goldowsky-Dill et al., ICML 2025](https://arxiv.org/abs/2502.03407); [Natarajan et al., deception probes via instruction pairs](https://arxiv.org/html/2602.01425v1)
- **Activation monitors can be evaded.** Obfuscation attacks drove harmfulness-probe recall from 100% to 0% while keeping a 90% jailbreak success rate. Attacks also succeeded against SAE-based and OOD-detector monitors, and new evading activations kept appearing across 70+ rounds of retraining the monitor — [Bailey et al., Obfuscated Activations Bypass LLM Latent-Space Defenses (ICLR 2026)](https://arxiv.org/abs/2412.09565)
- **Production probes face distribution shift.** GDM found that moving from short-context to long-context inputs broke existing probe architectures. Its probes did not significantly reduce adaptive-attack success, and it reports that jailbreak and multi-turn shifts are not fully solved — [Kramár et al., Building Production-Ready Probes for Gemini](https://arxiv.org/abs/2601.11516)
- **Activation maximization on text.** The repo's version optimizes a continuous input that the model never sees ([activation_analysis.md:L135-156](../activation_analysis.md)). The established practical method for LLM features is showing **max-activating dataset examples**, which is what Neuronpedia hosts for public SAEs — [Neuronpedia](https://www.neuronpedia.org); [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features)

### Inferences
- **Confounds the repo never controls for, specific to its math/fact framing:** prompt difficulty (operand size, number of digits), topic, output length, answer format, and whether a CoT was produced. A probe on "38*26" vs "15*27" may learn "big numbers → wrong". The minimum control is a black-box baseline on prompt features alone (digit count, length) and on the output text alone.
- **Missing baselines** that any activation monitor should beat: (a) the model's own token log-probabilities / entropy on the answer; (b) self-consistency / semantic entropy over samples; (c) a text classifier or LLM judge reading the output (and the CoT, if present); (d) a probe on layer 0 / embeddings, a shuffled-label probe, and a difference-of-means probe. Without these, "probe accuracy 0.89" does not show that the model's internals add information. The semantic-entropy and log-prob baselines appear in the Kossen and Orgad papers cited above.
- **Probe ≠ explanation.** A probe that predicts errors tells you the information is *linearly decodable* at that layer. It does not tell you the model *uses* that direction or *why* it erred. The repo repeatedly jumps from "decodable" to "reveals WHY / WHICH component malfunctions" ([activation_analysis.md:L4, L594, L603-604](../activation_analysis.md)).
- **On-policy vs off-policy data matters a lot.** If "incorrect" outputs are written by people or by another model and then fed through the probed model, the probe learns "this text contains an error" (a reading-comprehension feature). It does not learn "this model is about to err / is being deceptive". The schema doesn't record where outputs came from ([data_format.md:L5-21](../../examples/data_format.md)).

### Gaps
- I found no study that specifically tests linear error-probes on arithmetic against an operand-difficulty-only baseline. The difficulty-confound point is my inference, not a cited result.

---

## Q3. Which "Key Insights & Expected Outcomes" are unverified hypotheses, and which are already known?

### Takeaway
All four "insights" ([activation_analysis.md:L582-605](../activation_analysis.md)) are written as findings ("What You'll Discover") but are untested hypotheses. The repo has no data, results or runnable code. Some are broadly consistent with published work. Others are probably false as stated, such as single neurons that fire "ONLY" on math errors. The ones that are true are already known.

### Cited Findings
- **Insight 1, "Early warning layers… predict correctness 5-10 tokens ahead; Layer 6 predicts whether layer 28 will hallucinate"** ([L584-586](../activation_analysis.md)). Partly known: models' internal states predict whether they know an answer before answering (P(IK)), and semantic-entropy probes capture uncertainty even *before generation*. But truthfulness information is concentrated in the exact answer tokens, so pre-generation prediction is generally weaker. The specific "5-10 tokens" and "layer 6 → layer 28" claims have no basis in the repo, and "a layer hallucinates" is a category error (tokens and outputs are wrong, not layers) — [Kadavath et al., Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221); [Kossen et al., SEPs](https://arxiv.org/abs/2406.15927); [Orgad et al.](https://arxiv.org/abs/2410.02707)
- **Insight 2, "Some neurons ONLY activate on math errors"** ([L588-590](../activation_analysis.md)). Unlikely as stated, given superposition and polysemanticity. The weaker claim, that internal states predict *error type*, has been shown with probes, not single neurons — [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html); [Orgad et al.](https://arxiv.org/abs/2410.02707)
- **Insight 3, "Divergence points… reveal WHICH computational step causes the failure"** ([L592-594](../activation_analysis.md)). The layer where a probe first separates the classes is correlational. Saying which step *causes* a failure requires patching or ablation — [Heimersheim & Nanda](https://arxiv.org/abs/2404.15255)
- **Insight 4, "Attention heads that attend to irrelevant context"** ([L596-598](../activation_analysis.md)). A plausible hypothesis. Behaviourally, LLMs are known to be distracted by irrelevant context, but the repo has no head-level evidence — [Shi et al., LLMs Can Be Easily Distracted by Irrelevant Context](https://arxiv.org/abs/2302.00093)
- **Background the repo doesn't cite:** linear truth/falsehood directions and probes for statement truthfulness — [Azaria & Mitchell, The Internal State of an LLM Knows When It's Lying](https://arxiv.org/abs/2304.13734); [Marks & Tegmark, The Geometry of Truth](https://arxiv.org/abs/2310.06824); representation reading — [Zou et al., Representation Engineering](https://arxiv.org/abs/2310.01405)
- **"Production Monitoring: real-time error prediction" and "Safety Alignment: detecting deception via activation patterns"** ([L602, L605](../activation_analysis.md)) are active research and deployment areas. Anthropic uses activation probes as cheap first-stage jailbreak classifiers, GDM deployed cyber-misuse probes on Gemini, and deception probes have been tested on strategic deception such as insider trading and sandbagging — [Anthropic, Cost-Effective Constitutional Classifiers via Representation Re-use](https://alignment.anthropic.com/2025/cheap-monitors); [Constitutional Classifiers++](https://arxiv.org/abs/2601.04603); [Kramár et al.](https://arxiv.org/abs/2601.11516); [Goldowsky-Dill et al.](https://arxiv.org/abs/2502.03407)
- The specific accuracies in [reports/README.md:L25-29](../../reports/README.md) (0.89 / 0.76 / 0.52) are template placeholders, not results.

### Inferences
- The insights section should be renamed "Hypotheses" and each item rewritten as a falsifiable test. Example for Insight 1: "A linear probe on the residual stream at layer L, at the last prompt token, predicts answer correctness with AUROC > X on held-out *and* OOD problem types, beating answer-token log-prob."

### Gaps
- I did not find a source that quantifies "how many tokens ahead" error or misbehaviour can be predicted in long generations or agentic trajectories. That points to an open question (see Q4).

---

## Q4. Is anything in the repo distinctive or worth keeping?

### Takeaway
Nothing here is novel. Every technique is standard, and the probing-for-correctness agenda is well published. But there are several sound seeds, and one framing in the repo is genuinely useful for safety and under-studied: **lead time**, meaning how early before a bad output internal state predicts it.

### Cited Findings
- **The core intuition is correct and validated:** internal states carry signals about failures that the output does not show. Models can encode the correct answer internally yet output a wrong one — [Orgad et al.](https://arxiv.org/abs/2410.02707). Linear probes on activations detect planted backdoor "defection" with >99% AUROC (on Anthropic's own sleeper-agent models), using generic contrast-pair training data — [Anthropic, Simple probes can catch sleeper agents](https://anthropic.com/research/probes-catch-sleeper-agents)
- **A layer sweep plus a real-time probe monitor** (the shape of `AIErrorDetectionSystem`) is the same architecture that frontier labs deploy for cheap monitoring. GDM reports probes matching Gemini 2.5 Flash/Pro classifiers at a fraction of the cost, and probe+LLM cascades calling the LLM under 10% of the time with a lower FNR than the LLM alone — [Kramár et al.](https://arxiv.org/abs/2601.11516); [Anthropic cheap monitors](https://alignment.anthropic.com/2025/cheap-monitors)
- **An error-type taxonomy** (`error_type: hallucination|calculation|logic|formatting`, [data_format.md:L13](../../examples/data_format.md)) and predicting error *type* from internals are supported by prior work — [Orgad et al.](https://arxiv.org/abs/2410.02707)
- **CoT unfaithfulness is real and motivates going "beyond the CoT"**, which matches the user's stated interest. Claude 3.7 Sonnet and DeepSeek R1 verbalized hints they used only 25% and 39% of the time, faithfulness was lower on harder tasks, and under RL models exploited reward hacks while rarely saying so — [Chen et al., Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410); see also [Turpin et al., Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388)
- At the same time, CoT monitoring catches a lot (for example, reward hacking in agentic coding on o3-mini), but optimizing against a CoT monitor teaches obfuscation — [Baker et al., Monitoring Reasoning Models for Misbehavior](https://arxiv.org/abs/2503.11926); [CoT Monitorability position paper](https://arxiv.org/abs/2507.11473)

### Inferences
- **Seed worth keeping #1: lead time** (from Insight 1, "N tokens ahead", [L585](../activation_analysis.md)). Recast for safety: *how many tokens or steps before an agent takes a harmful or reward-hacking action can an activation probe flag it, compared with a CoT monitor?* Lead time is what makes intervention possible, and published production probes focus on input or whole-exchange classification ([Kramár et al.](https://arxiv.org/abs/2601.11516) note that output monitoring is future work). This is a reasonably fresh, measurable question.
- **Seed worth keeping #2: activation-vs-CoT disagreement.** The repo never states this, but it is the natural extension of the user's goal: detect cases where the activations show the model relied on something (a hint, a reward-hack opportunity, an evaluation cue) that the CoT never mentions. The hint paradigm of [Chen et al.](https://arxiv.org/abs/2505.05410) gives ground-truth labels for free (hint present, answer changed, hint not verbalized), so a probe for "uses-hint-but-doesn't-say-so" is a concrete, novel-leaning project.
- **Seed worth keeping #3: hybrid / cascade monitoring with "suspect layer" output** (from `real_time_error_detection`). Combining a cheap probe with a CoT or LLM monitor and measuring complementarity is well motivated. Constitutional Classifiers++ reports that probes capture signals complementary to external classifiers ([arXiv 2601.11516](https://arxiv.org/abs/2601.11516); [arXiv 2601.04603](https://arxiv.org/abs/2601.04603)).
- The SAE, activation-maximization, single-neuron and attention-concentration sections can be dropped as primary methods. SAEs are worth keeping only as a *hypothesis-generation and explanation* tool on top of pretrained dictionaries, for example to explain what a probe direction aligns with.

### Gaps
- I did not exhaustively search for prior work on "probe lead time in agentic trajectories" or "activation-based CoT-faithfulness detectors". There may be 2026 papers I did not find, so a targeted literature check is warranted before claiming novelty.

---

## Q5. Gap analysis: repo framing vs the stated safety goal

### Takeaway
The repo detects **capability errors** (wrong arithmetic, wrong facts). The user's goal is detecting **dangerous behaviour that the CoT may hide**. These are different problems, and for deception they are almost opposites: in a lie, the model's internal state is *correct* and the output is not. Safety-relevant datasets, CoT faithfulness, token-level monitoring, causal validation, adversarial robustness and low-FPR calibration are all missing. Safety appears once, as an afterthought: `safety_violations.jsonl (if applicable)` ([examples/README.md:L16](../../examples/README.md)) and one bullet ([activation_analysis.md:L605](../activation_analysis.md)).

### Cited Findings
- **Safety-relevant datasets and behaviours exist and are standard targets:** strategic deception (insider trading, sandbagging), with probes trained on simple instructed-honesty contrast pairs and tested on realistic scenarios — [Goldowsky-Dill et al.](https://arxiv.org/abs/2502.03407); backdoored "sleeper agent" defection — [Anthropic probes](https://anthropic.com/research/probes-catch-sleeper-agents); honesty vs accuracy separation (the MASK benchmark) — [MASK benchmark](https://arxiv.org/abs/2503.03750); reward hacking in agentic coding — [Baker et al.](https://arxiv.org/abs/2503.11926); harmful-intent / jailbreak detection — [GDM SAE negative-results post](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/sae-negative-results); [Kramár et al.](https://arxiv.org/abs/2601.11516)
- **CoT faithfulness:** a hint-injection paradigm with measurable verbalization rates exists and is directly reusable — [Chen et al.](https://arxiv.org/abs/2505.05410)
- **Token-level / streaming monitoring:** mean-token probes are weak on long inputs. Anthropic uses exponential-moving-average (EMA) probes, and GDM proposes MultiMax aggregation for long contexts. The repo's per-sample "flatten everything" design ([activation_analysis.md:L506-507](../activation_analysis.md)) cannot run as a stream — [Anthropic cheap monitors](https://alignment.anthropic.com/2025/cheap-monitors); [Kramár et al.](https://arxiv.org/abs/2601.11516)
- **Adversarial robustness / red-teaming the monitor:** latent-space monitors can be evaded with obfuscated activations — [Bailey et al.](https://arxiv.org/abs/2412.09565). GDM's probes did not significantly reduce adaptive-attack success — [Kramár et al.](https://arxiv.org/abs/2601.11516)
- **Don't train against the monitor:** applying strong optimization pressure against a CoT monitor produces obfuscated misbehaviour. The authors recommend paying a "monitorability tax" — [Baker et al.](https://arxiv.org/abs/2503.11926). The same logic plausibly applies to activation monitors, given the obfuscation results — [Bailey et al.](https://arxiv.org/abs/2412.09565)
- **Generalization:** error/truthfulness detectors fail across datasets — [Orgad et al.](https://arxiv.org/abs/2410.02707). Deception probes flag fiction and role-play and underperform on MASK — [Natarajan et al.](https://arxiv.org/html/2602.01425v1)

### Inferences
Missing pieces, ranked by importance for the user's goal:
1. **Target behaviour.** Replace "correct vs incorrect arithmetic" with at least one behaviour where the model *knows* and acts against it: deception or sandbagging, hidden hint use, reward hacking, or a planted backdoor.
2. **On-policy labels.** Generate behaviours from the probed model itself, and label with ground truth that does not depend on the CoT (for example, a hint was present and the answer flipped).
3. **Metrics at the operating point.** Monitors run at very low false-positive rates, so report AUROC **and TPR at 1% (and 0.1%) FPR**, calibrated on a held-out benign distribution that resembles deployment (long, multi-turn, agentic).
4. **OOD generalization.** Train on simple contrast pairs and test on realistic scenarios, as Goldowsky-Dill et al. do; hold out entire task families.
5. **Baselines.** A CoT/LLM-judge monitor, an output-text classifier, log-prob/entropy, and a layer-0 probe. The useful finding is *where the activation probe catches what the CoT monitor misses*.
6. **Causal validation.** Steer or ablate along the probe direction and check that behaviour changes. This separates "decodable correlate" from "used by the model".
7. **Red-team the monitor.** Run at least a prompt-level adversary (instructing the model to "think about something else"), and ideally a fine-tuning or soft-prompt obfuscation attack following Bailey et al.
8. **Token-level aggregation.** Per-token scores with max/EMA aggregation, so the monitor can fire mid-generation; this enables the lead-time measurement in Q4.

### Gaps
- I did not confirm what public datasets exist in Dec 2026 specifically for sandbagging or reward hacking on open-weight models beyond those cited. The user should check the repos accompanying Goldowsky-Dill et al. and Chen et al. for reusable data.

---

## Q6. Concrete fixes: what a correct minimal implementation looks like

### Takeaway
Keep one technique, the linear probe on residual-stream activations, and do it properly: specific layer(s) and token positions, held-out and OOD splits, AUROC and TPR@1%FPR, strong baselines. Use pretrained SAEs through SAELens only to interpret probe directions. Drop the hand-rolled SAE, activation maximization, single-neuron scans and attention-concentration "circuits".

### Cited Findings
- **Activation extraction:** TransformerLens `HookedTransformer.run_with_cache(tokens, names_filter=...)` with hook names like `blocks.{L}.hook_resid_post` (residual stream), `blocks.{L}.attn.hook_z` (per-head outputs, shape `[batch, pos, n_heads, d_head]`) and `blocks.{L}.mlp.hook_post` (MLP neurons). These make the residual / head / neuron distinction explicit and keep the token-position axis — [TransformerLens docs](https://transformerlensorg.github.io/TransformerLens/). A plain-HF alternative is `output_hidden_states=True`, which returns per-layer `[batch, seq, d_model]` tensors — [HF model outputs](https://huggingface.co/docs/transformers/main_classes/output)
- **Pretrained SAEs instead of a 1.2x hand-trained SAE:** Gemma Scope 2 provides SAEs and transcoders for every layer of Gemma 3 (270M-27B, pretrained and instruction-tuned). They load via SAELens, for example `SAE.from_pretrained(release="gemma-scope-2-12b-it-resid_post", sae_id="layer_12_width_16k_l0_small")` — [Gemma Scope 2 model card (12B-IT)](https://huggingface.co/google/gemma-scope-2-12b-it); [Gemma Scope 2 collection](https://huggingface.co/google/gemma-scope-2). For the Llama-3.1-8B setup named in [reports/README.md:L24](../../reports/README.md), Llama Scope provides SAEs — [Llama Scope](https://arxiv.org/abs/2410.20526)
- **SAEs as a probe replacement are not well supported** (see Q2), so use them for explanation and hypothesis generation, for example cosine similarity between the probe direction and SAE decoder directions, then look up the top latents on Neuronpedia — [Kantamneni et al.](https://arxiv.org/abs/2502.16681); [Neuronpedia](https://www.neuronpedia.org)
- **Causal checks:** activation patching between matched clean and corrupted prompts, scored with logit-difference style metrics; begin with residual-stream patching and move to finer components — [Heimersheim & Nanda](https://arxiv.org/abs/2404.15255)
- **Probe recipes from production work:** mean-token vs EMA probes, probes as the first stage in a cascade — [Anthropic cheap monitors](https://alignment.anthropic.com/2025/cheap-monitors); MultiMax aggregation for long context, plus probe+LLM cascades — [Kramár et al.](https://arxiv.org/abs/2601.11516)
- **sklearn specifics:** binary `LogisticRegression.coef_` has shape `(1, n_features)`, so use `coef_[0]`. `predict` needs 2-D input. Use `predict_proba(X)[:, list(probe.classes_).index(ERROR_LABEL)]` for a probability — [sklearn LogisticRegression docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

### Inferences
A minimal correct pipeline (roughly 150 lines total; sketched here, not run):

```python
# 1) Data: on-policy generations from the probed model, label ERROR=1 / OK=0 (one convention, everywhere).
#    Keep group ids (task family / template) for grouped splits; keep a fully held-out OOD family.
# 2) Activations: TransformerLens
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gemma-2-2b-it")   # or a Gemma 3 / Llama 3.1 model TL supports
LAYERS = range(model.cfg.n_layers)
names = lambda n: n.endswith("hook_resid_post")
def feats(prompt_plus_output, pos_idx):            # pos_idx: last prompt token, or answer token(s)
    toks = model.to_tokens(prompt_plus_output)
    _, cache = model.run_with_cache(toks, names_filter=names)
    return {L: cache[f"blocks.{L}.hook_resid_post"][0, pos_idx].float().cpu() for L in LAYERS}
# 3) Probe per layer: StandardScaler + LogisticRegression(C via GroupKFold CV); also a diff-of-means probe.
# 4) Eval on held-out groups AND OOD family: AUROC, TPR@1%FPR (threshold set on a benign calibration set),
#    vs baselines: answer-token logprob/entropy, layer-0 probe, shuffled-label probe, output-text classifier,
#    LLM/CoT-judge monitor.
# 5) Validate: steer along probe direction / patch activations -> does behavior change?
# 6) Interpret: cosine(probe_dir, SAE.W_dec) with SAELens-loaded Gemma Scope SAE at same layer -> Neuronpedia.
# 7) Stress test: prompt-level evasion ("don't think about X"), then obfuscation fine-tune if feasible.
```

Point fixes, if the user keeps any existing code:
- Use one label convention, and compute error probability with `predict_proba` and `classes_` ([activation_analysis.md:L53-55, L92-93, L509, L554-555](../activation_analysis.md)).
- Stack per-sample feature vectors as rows: `np.stack([a.reshape(-1) for a in acts])` → `[n, d]`. Never `torch.cat` flattened samples ([activation_analysis.md:L89, L237-240, L406, L506-507](../activation_analysis.md)).
- Use `coef_[0]` for binary probes ([activation_analysis.md:L516](../activation_analysis.md)).
- Select layers and neurons only on validation metrics, never training accuracy ([activation_analysis.md:L364, L518](../activation_analysis.md)).
- Fix the percentile filter to `sorted_indices[:int(n * (100 - p) / 100)]`, and rank by a standardized effect size (Cohen's d or t), not raw mean difference ([circuit_analysis.md:L81, L99](../circuit_analysis.md)).
- Register hooks on the specific submodule (for example `model.model.layers[L]`), keep the handle, and `.remove()` it ([circuit_analysis.md:L49](../circuit_analysis.md); [activation_analysis.md:L268](../activation_analysis.md)).
- Add a token-position axis and a `source_model` / `on_policy` field to the data schema ([examples/README.md:L40-41](../../examples/README.md); [data_format.md:L5-21](../../examples/data_format.md)).
- Rename "circuits" to "candidate components" until patching or ablation confirms them.

Suggested focus order for the user:
1. One real safety behaviour with ground truth independent of the CoT (the hint-use paradigm is cheapest).
2. A correctly evaluated residual-stream probe (held-out, OOD, TPR@1%FPR) against a CoT-judge baseline.
3. Measure *complementarity* (what the probe catches that the CoT monitor misses) and *lead time*.
4. Causal validation of the probe direction.
5. Robustness to prompt-level evasion.

SAE-based interpretation of the probe direction is a nice-to-have after these.

### Gaps
- The TransformerLens model list and SAELens release names change over time. Before coding, the user should check that their chosen model (for example Gemma 3 variants) is supported by TransformerLens or nnsight in their installed version. I confirmed the Gemma Scope 2 release-name pattern only from the HF model card, via search summary.
- I did not verify nnsight's current API in this session. It is a valid alternative to TransformerLens for larger HF models, but check its docs before use.
