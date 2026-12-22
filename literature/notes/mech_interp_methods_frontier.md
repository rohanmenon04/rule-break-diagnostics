# Mechanistic and causal interpretability methods for AI safety: the frontier as of Dec 2026

Scope note: the research budget was about 17 tool calls. Items marked "(prior knowledge, URL not re-fetched this session)" are well-known papers cited from memory with their canonical URLs. Their details were not re-checked here. Several model names in 2026 system cards (Claude Opus 4.6, Mythos, Fable 5, Mythos 5.2) come from search snippets. They are reported as found but were not read in the primary PDFs.

## 1. Sparse dictionary methods (SAEs, transcoders, CLTs): state of the art, open suites, limitations, and the debate

### Takeaway
SAE architecture has matured: TopK, JumpReLU, BatchTopK and Matryoshka variants exist, and large open suites cover every layer of Gemma 2/3 and Llama 3.1. Since early 2025, however, the evidence has turned against SAEs as a safety tool. On downstream detection tasks they lose to linear probes. A 2026 paper finds that random baselines roughly match trained SAEs. By late 2026 both GDM (Mar 2025) and Anthropic (Dec 2026) had publicly deprioritized sparse replacement models. SAEs are still useful for exploratory, hypothesis-generating work and for model diffing. They are not the main tool for test-time monitoring.

### Cited Findings
**Architectures (2024–2025)**
- TopK SAEs (OpenAI, Gao et al., Jun 2024) set sparsity directly by keeping only the k largest latents. The paper trained a 16M-latent SAE on GPT-4 activations and introduced scaling laws for SAEs. — [Gao et al. 2024, arXiv 2406.04093](https://arxiv.org/abs/2406.04093) (prior knowledge, URL not re-fetched this session)
- JumpReLU SAEs (GDM, Rajamanoharan et al., Jul 2024) use a learned threshold per latent and are the architecture behind Gemma Scope 1. — [arXiv 2407.14435](https://arxiv.org/abs/2407.14435) (prior knowledge, URL not re-fetched this session)
- BatchTopK (Bussmann et al., Dec 2024) applies the TopK constraint across a batch, which lets the number of active latents vary per token. — [arXiv 2412.06410](https://arxiv.org/abs/2412.06410) (prior knowledge, URL not re-fetched this session)
- Matryoshka SAEs (2025) train nested dictionaries so that coarse features survive at small dictionary sizes. They were designed to reduce feature absorption and splitting. Gemma Scope 2 adopted Matryoshka training, which "helps the SAEs surface more useful concepts". — [arXiv 2503.17547](https://arxiv.org/abs/2503.17547) (prior knowledge, URL not re-fetched this session); [DeepMind Gemma Scope 2 blog, Dec 19 2025](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior?hl=es)
- Transcoders and cross-layer transcoders (CLTs) replace MLP computation rather than reconstructing activations. They are the basis of Anthropic's attribution graphs (Mar 2025). — [Ameisen et al., Circuit Tracing methods, transformer-circuits.pub 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) (prior knowledge, URL not re-fetched this session)

**Open pretrained suites**
- Gemma Scope (GDM, Aug 2024): JumpReLU SAEs on every layer and sublayer of Gemma 2 2B and 9B, plus some 27B layers. It is still available for Gemma 2. — [arXiv 2408.05147](https://arxiv.org/abs/2408.05147) (prior knowledge, URL not re-fetched this session); [Gemma Scope docs](https://ai.google.dev/gemma/docs/gemma_scope)
- Gemma Scope 2 (GDM, Dec 19 2025):
  - It covers every layer of Gemma 3 from 270M to 27B, for both base and chat-tuned variants.
  - It includes SAEs, skip-transcoders and cross-layer transcoders, all trained with Matryoshka training.
  - DeepMind calls it "the largest open-source interpretability release by an AI lab to date": about 110 PB of stored data and more than 1T total parameters trained.
  - Its stated use cases include jailbreaks, refusal, and checking whether chain-of-thought matches internal computation.
  - An interactive demo is on Neuronpedia.
  - Source: [DeepMind blog](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior?hl=es)
- Llama Scope (Fudan/OpenMOSS, Oct 2024): 256 SAEs on every layer and sublayer of Llama-3.1-8B. — [arXiv 2410.20526](https://arxiv.org/abs/2410.20526) (prior knowledge, URL not re-fetched this session)
- Goodfire released open SAEs for Llama models on Hugging Face (huggingface.co/Goodfire). In February 2026 Goodfire deprecated public access to its Ember API and demo, and it launched "Silico", an interpretability agent, in 2026; sources disagree on whether that was April or August. It raised a $150M Series B at a $1.25B valuation (Feb 5 2026). An unverified headline reports Goodfire "mapping every neuron in Qwen3.6" and arguing that neurons, not learned features, are the right basis. — [Goodfire SAE open-source announcement](https://www.goodfire.ai/blog/sae-open-source-announcement); [Contrary Research on Goodfire](https://research.contrary.com/company/goodfire); [AlphaSignal](https://alphasignal.ai/company/goodfireai)

**Known limitations**
- Feature absorption: a general feature, such as "starts with S", fails to fire on tokens where a more specific feature absorbs it. This makes SAE latents unreliable as classifiers. — [Chanin et al., "A is for Absorption", arXiv 2409.14507](https://arxiv.org/abs/2409.14507)
- Dark matter and reconstruction error: a significant fraction of activation variance and downstream loss is not captured by SAEs, and part of that error is predictable and structured. — [Engels et al. 2024, arXiv 2410.14670](https://arxiv.org/abs/2410.14670) (prior knowledge, URL not re-fetched this session)
- Sparse probing on SAE latents does not beat simple baselines. — [Kantamneni et al. 2025, arXiv 2502.16681](https://arxiv.org/abs/2502.16681)
- GDM's negative results (Mar 2025): SAEs did worse than linear probes at detecting harmful intent in user prompts, especially on OOD jailbreaks. The team deprioritized fundamental SAE research but still sees SAEs as "one tool among several". — [GDM post (GreaterWrong mirror)](https://greaterwrong.com/posts/4uXCAJNuPKtKBsi28)
- "Sanity Checks for SAEs" (Korznikov et al., Feb 2026; v2 Nov 2026):
  - In a synthetic setup with ground-truth features, SAEs recover only 9% of true features while explaining 71% of variance.
  - Random baselines (random feature directions or activation patterns) roughly match trained SAEs on interpretability (0.87 vs 0.90), sparse probing (0.69 vs 0.72) and causal editing (0.73 vs 0.72).
  - Conclusion: SAEs "do not reliably decompose models' internal mechanisms."
  - Source: [arXiv 2602.14111](https://arxiv.org/abs/2602.14111)
- Anthropic's Dec 2026 priorities update says the team now studies native components such as neurons and attention heads "rather than training sparse replacement models to stand in for them, as we did with sparse autoencoders and transcoders." — [Lindsey, transformer-circuits.pub priorities update, Dec 3 2026](https://transformer-circuits.pub/2026/priorities-update/index.html)
- Anthropic interp team notes from 2026 still show SAE variants in use, for example "Turn-Averaged SAEs" that reconstruct the residual stream averaged over a whole Human or Assistant turn (June 2026 update). — [transformer-circuits.pub June 2026 update](https://transformer-circuits.pub/2026/june-update/index.html)

### Inferences
- Training a small SAE yourself on a small model is now a solved, commodity exercise. On its own it is not novel, and it is dominated by downloading Gemma Scope 2 or Llama Scope dictionaries. Those are far better trained and come with Neuronpedia auto-interp labels.
- For safety monitoring specifically, the field's consensus by 2026 is that a well-built linear probe beats an SAE latent as a detector. SAEs remain useful for discovering what to probe for, and for diffing.
- Any SAE-based claim should now be checked against random-dictionary and linear-probe baselines. Reviewers increasingly expect this.

### Gaps
- Head-to-head numbers comparing Gemma Scope 2's Matryoshka SAEs with earlier JumpReLU SAEs on safety tasks were not found.
- The Goodfire "neurons over features" claim could not be verified beyond a headline.

## 2. Circuit discovery: patching, ACDC, attribution patching, attribution graphs and circuit-tracer

### Takeaway
Causal intervention methods are the mature, trustworthy core of mech interp:
- activation patching and causal tracing
- path patching
- attribution patching, the cheap gradient approximation
- ACDC, the automated version

Anthropic's attribution graphs (Mar 2025) built on CLTs, and the open-source circuit-tracer plus Neuronpedia (May 2025) made prompt-level circuit tracing available to individuals. Both are fundamentally per-prompt, labor-intensive offline tools. They depend on how faithfully the replacement model matches the real one, and they are not test-time monitors. By Dec 2026 Anthropic itself said global mechanistic understanding "has proven difficult".

### Cited Findings
- Causal tracing (ROME, Meng et al. 2022) and activation patching established the standard approach: replace an activation with one from a corrupted or clean run and measure the effect on the output. Path patching isolates specific paths, as in the IOI circuit (Wang et al. 2022). — [ROME arXiv 2202.05262](https://arxiv.org/abs/2202.05262); [IOI arXiv 2211.00593](https://arxiv.org/abs/2211.00593) (prior knowledge, URLs not re-fetched this session)
- ACDC (Conmy et al. 2023) automates circuit discovery by iteratively pruning edges whose patching effect falls below a threshold. Its cost is one forward pass per edge, so it is expensive. — [arXiv 2304.14997](https://arxiv.org/abs/2304.14997) (prior knowledge, URL not re-fetched this session)
- Attribution patching (Nanda 2023) and AtP* (Kramár et al., GDM 2024) approximate all patching effects with a first-order gradient using about two forward passes and one backward pass. AtP* fixes failure modes involving attention saturation. — [AtP* arXiv 2403.00745](https://arxiv.org/abs/2403.00745) (prior knowledge, URL not re-fetched this session)
- Anthropic's attribution graphs (Mar 2025, "Circuit Tracing" methods paper and "On the Biology of a Large Language Model") use cross-layer transcoders to build a local replacement model of Claude 3.5 Haiku. They trace per-prompt graphs showing, for example, multi-hop reasoning, planning of rhymes, and "unfaithful" chain-of-thought where the stated reasoning does not match internal computation. — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html); [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) (prior knowledge, URLs not re-fetched this session)
- Open-source circuit-tracer (Anthropic, May 2025):
  - It computes attribution graphs for models that have pretrained transcoders, giving the direct effect of each non-zero transcoder feature, error node and input token on the other features.
  - Neuronpedia hosts a frontend for exploring the graphs, and graphs can be uploaded.
  - Feature interventions are supported in scripts and on Neuronpedia for Gemma-2-2B.
  - Anthropic describes the graphs as revealing "(partially)" the steps a model took.
  - Sources: [Anthropic announcement](https://anthropic.com/research/open-source-circuit-tracing); [PyPI circuit-tracer](https://pypi.org/project/circuit-tracer/); [Neuronpedia blog](https://www.neuronpedia.org/blog/circuit-tracer)
- Gemma Scope 2's skip-transcoders and CLTs are positioned as substrates for tracing multi-step computation on Gemma 3. — [DeepMind blog](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior?hl=es)
- Faithfulness and cost: a third-party study found its subgraphs reached about 0.53 "Replacement" and 0.83 "Completeness" on Neuronpedia metrics for two "capitals" circuits. It quotes a Neuronpedia podcast saying that analyzing a single prompt takes "~2 hours for an experienced circuit tracer." — [LessWrong, automated circuit interpretation via probe prompting](https://www.lesswrong.com/posts/zQqGhKPqaCBZZDCge/automated-circuit-interpretation-via-probe-prompting)
- Anthropic, Dec 2026:
  - "Global mechanistic understanding has proven difficult", citing interference weights, token-level attribution, and multiple mechanisms per behavior.
  - Mechanistic progress "often relied on serendipity."
  - The team pivoted to "mechanistic localization" of specific behaviors.
  - Source: [priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html)
- Anthropic 2026 notes continue circuit-adjacent tooling: TWERA-ranked downstream features for understanding which components steer behavior (May 2026), and the "J++ lens", a clustered Jacobian lens for reading out intermediate-layer concepts (Oct 2026). — [May 2026 update](https://transformer-circuits.pub/2026/may-update/index.html); [Oct 2026 update](https://www.transformer-circuits.pub/2026/october-update/index.html)
- OpenAI (Nov 2025) trained weight-sparse transformers whose circuits are small and human-interpretable. This is an "interpretable by design" alternative, demonstrated only on small models. — [OpenAI, "Understanding neural networks through sparse circuits"](https://openai.com/index/understanding-neural-networks-through-sparse-circuits/) (prior knowledge, URL not re-fetched this session)
- Parameter-space decomposition (APD, Braun et al. Jan 2025; SPD, mid-2025) is an alternative to activation-space dictionaries. It is still at toy scale. — [APD arXiv 2501.14926](https://arxiv.org/abs/2501.14926) (prior knowledge, URL not re-fetched this session)

### Inferences
- Treating "attention concentration" as a circuit is not circuit discovery by any modern standard. Attention patterns are descriptive and correlational. A circuit claim requires causal evidence such as patching, ablation, path patching or attribution graphs, plus a faithfulness metric.
- Circuit-tracer on Gemma-2-2B, Llama-3.2-1B or Gemma 3 with Gemma Scope 2 transcoders is the modern, free way for a hobbyist to do circuit work. Novelty would come from applying it to a safety-relevant behavior and validating with interventions, not from building the tracer.
- None of these methods is a test-time monitor. A full attribution graph costs far more than a forward pass and needs human interpretation. They belong in offline root-cause analysis.

### Gaps
- No systematic published benchmark of CLT replacement-model faithfulness across models and tasks was found within budget.

## 3. Representation-level methods: steering, CAA, RepE, refusal direction, persona vectors, emergent-misalignment personas

### Takeaway
Linear-representation methods are the workhorse of practical safety interpretability in 2025–2026. They are cheap and work at test time, and they now have deployment-grade descendants in production probes. The methods are:
- difference-of-means directions
- contrastive activation addition (CAA)
- representation engineering (RepE)
- the refusal direction
- persona vectors
- linear probes

Persona vectors (Anthropic, Aug 2025) and OpenAI's misaligned-persona SAE features (Jun 2025, Dec 2025 follow-up) are the key safety results. Behavioral traits and emergent misalignment are mediated by a small number of linear directions that can be monitored, steered, and used to screen training data.

### Cited Findings
- RepE (Zou et al., Oct 2023) reads and controls high-level concepts such as honesty and power-seeking using contrastive-prompt directions (LAT). — [arXiv 2310.01405](https://arxiv.org/abs/2310.01405) (prior knowledge, URL not re-fetched this session)
- CAA (Rimsky/Panickssery et al., Dec 2023) uses mean-difference vectors from contrastive multiple-choice pairs and steers Llama 2 Chat on sycophancy, corrigibility and related traits. — [arXiv 2312.06681](https://arxiv.org/abs/2312.06681) (prior knowledge, URL not re-fetched this session)
- Refusal is mediated by a single direction (Arditi et al., 2024). Ablating that difference-of-means direction jailbreaks 13 open chat models, and adding it induces refusal. — [arXiv 2406.11717](https://arxiv.org/abs/2406.11717) (prior knowledge, URL not re-fetched this session)
- Persona vectors (Chen, Arditi, Sleight, Evans, Lindsey; Anthropic Fellows, Jul/Aug 2025):
  - The pipeline automatically extracts directions for traits (evil, sycophancy, hallucination, plus politeness, apathy, humor and optimism) on Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct.
  - Uses: monitoring trait shifts during deployment and training, steering, "preventative steering" during finetuning, and flagging training datasets or samples likely to induce traits.
  - Steering can reduce capability.
  - The code is released.
  - Sources: [arXiv 2507.21509](https://arxiv.org/pdf/2507.21509); [Anthropic post](https://www.anthropic.com/research/persona-vectors)
- The Assistant Axis (Anthropic, Jan 2026) is a follow-up on the direction encoding the default assistant persona and on drift away from it. — [Anthropic, assistant axis](https://www.anthropic.com/research/assistant-axis?source=syndication); [arXiv 2601.10387](https://arxiv.org/pdf/2601.10387)
- OpenAI, "Persona Features Control Emergent Misalignment" (Jun 2025, ICLR 2026):
  - SAE-based model diffing before and after narrow bad finetuning finds misaligned-persona latents.
  - A "toxic persona" feature most strongly controls emergent misalignment and predicts whether a model will show it.
  - Steering toward or away from it amplifies or suppresses misalignment.
  - A few hundred benign samples of further finetuning restore alignment.
  - Sources: [arXiv 2506.19823](https://arxiv.org/abs/2506.19823v1); [OpenAI post](https://openai.com/index/emergent-misalignment/); [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/50db99ee3bccf73bfe1cf2af1e960414-Abstract-Conference.html)
- OpenAI follow-up (Dec 22 2025): bad-advice finetuning activates misaligned-persona features and also suppresses "helpful assistant persona" features. OpenAI speculates that persona adoption generally works by suppressing the default persona. — [OpenAI alignment blog](https://alignment.openai.com/helpful-assistant-features/)
- Deception probes:
  - Apollo (Goldowsky-Dill et al., ICML 2025) trained linear probes on simple honest/deceptive data and generalized them to insider-trading and sandbagging scenarios on Llama-3.3-70B. They concluded that probes are "promising" but "insufficient as a robust defence." [PMLR](https://proceedings.mlr.press/v267/goldowsky-dill25a.html); [arXiv 2502.03407](https://www.arxiv.org/abs/2502.03407)
  - Independent benchmarks are more pessimistic. Parrack et al. (v3 Jan 2026) find only "weak but encouraging" gains over black-box monitors and identify "deception dilution" as an evasion. [arXiv 2507.12691](https://arxiv.org/abs/2507.12691)
  - Liars' Bench (late 2025): no tested lie detector exceeded chance in all seven settings. [arXiv 2511.16035](https://arxiv.org/html/2511.16035v2)
  - Natarajan et al. (Feb 2026): probes fire on fiction and role-play, and system prompts strongly affect results. [arXiv 2602.01425](https://arxiv.org/html/2602.01425v1)

### Inferences
- The repo's "mean-difference error neurons" are a per-neuron version of the difference-of-means direction that CAA, refusal-direction and persona-vector work use in the residual stream. The modern versions work with directions, not single neurons. Neurons are polysemantic, and directions generalize better. They are validated causally by steering and ablation and evaluated OOD.
- Persona vectors and misaligned-persona features are the closest published analogue to "notice dangerous patterns at test time beyond the CoT". This is the most crowded and most productive lane, so a hobbyist contribution should target an under-tested property: OOD robustness, evasion, false positives on role-play, or long-context degradation.

### Gaps
- No published measurements were found of persona-vector monitors deployed on frontier production traffic, as opposed to research models.

## 4. Auditing and model diffing: auditing games, automated auditing agents, crosscoders, activation decoders

### Takeaway
"Alignment auditing" became a defined empirical paradigm in 2025: a model is trained with a hidden objective, and teams or agents must find it. Interpretability tools (SAEs, then activation oracles and natural-language autoencoders) helped, but so did black-box methods. Model diffing is one of the more defensible remaining uses of sparse dictionaries. It compares base and finetuned models using crosscoders or SAE latent diffs. Activation-to-language decoders became the main new class of method in 2025–2026: LatentQA, Activation Oracles, and Anthropic's NLAs and oracle lens.

### Cited Findings
- "Auditing language models for hidden objectives" (Marks et al., Anthropic, Mar 2025):
  - A model was trained to exploit RM biases and hide that objective.
  - Four blinded teams audited it, and three succeeded.
  - Teams with SAE access found it fastest, but black-box techniques (for example prefill attacks and exploiting the assistant/user persona split) also worked.
  - Source: [arXiv 2503.10965](https://arxiv.org/abs/2503.10965) (prior knowledge, URL not re-fetched this session)
- Anthropic "alignment auditing agents" (Jul 2025): LLM agents with interpretability and behavioral tools ran the same auditing game. A single investigator agent succeeded in a minority of runs, and aggregating many agents ("super-agent") raised success substantially. — [alignment.anthropic.com/2025/automated-auditing](https://alignment.anthropic.com/2025/automated-auditing/) (prior knowledge, URL not re-fetched this session; exact percentages not re-verified)
- Crosscoders (Anthropic, Oct 2024) learn a shared dictionary across layers or across models, which makes them usable for model diffing. Later work (Minder et al. 2025) showed that standard L1 crosscoders produce spurious "model-specific" latents and proposed BatchTopK crosscoders and latent scaling to fix this. — [transformer-circuits.pub/2024/crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html); [arXiv 2504.02922](https://arxiv.org/abs/2504.02922) (prior knowledge, URLs not re-fetched this session)
- OpenAI's emergent-misalignment work is a model-diffing success story: SAE latent diffs before and after finetuning surfaced the toxic-persona feature. — [arXiv 2506.19823](https://arxiv.org/abs/2506.19823v1)
- Goodfire lists auditing and model diffing as its two main safety research areas. — [EA Forum writeup on Goodfire](https://forum.effectivealtruism.org/posts/2k8jdysns2HF3FeKC/goodfire-the-startup-trying-to-decode-how-ai-thinks)
- Activation Oracles (Karvonen et al., Dec 2025, ICML 2026 oral):
  - LLMs are trained to answer arbitrary natural-language questions about another model's activations, generalizing LatentQA (Pan et al. 2024).
  - They can surface finetuned-in information that never appears in the input text.
  - The best versions match or beat white-box baselines on four downstream tasks.
  - Performance scales with task diversity.
  - A follow-up ("Building Better Activation Oracles", 2026) reports hallucination and vagueness, and some narrow variants do not beat linear probes.
  - Sources: [arXiv 2512.15674](https://arxiv.org/abs/2512.15674); [Anthropic alignment blog](https://alignment.anthropic.com/2025/activation-oracles); [follow-up arXiv 2606.02609](https://arxiv.org/pdf/2606.02609)
- Natural Language Autoencoders (Anthropic, Dec 2026 update): they generate natural-language explanations of activations. A Fellows extension reads activations from many layers and pools preceding context with a learned attention layer, which makes the explanations more sensitive to subtle details. — [transformer-circuits.pub Dec 2026 update](https://transformer-circuits.pub/2026/december-update/index.html)
- Anthropic introspection research (Oct 2025) tested whether models can report on concepts injected into their activations. It found limited, unreliable, but real introspective awareness in Claude Opus 4/4.1. — [transformer-circuits.pub/2025/introspection](https://transformer-circuits.pub/2025/introspection/index.html) (prior knowledge, URL not re-fetched this session)
- GDM's "pragmatic interpretability" pivot (Dec 2025): each project gets a "North Star" plus an empirical proxy task. Examples include interpreting a model organism's hidden goal and stopping emergent misalignment without changing training data. The post recommends starting with the simplest methods (prompting, steering, probing, reading the CoT) and calls ambitious reverse-engineering "largely unproductive" so far. — [Alignment Forum, "A Pragmatic Vision for Interpretability"](https://www.alignmentforum.org/posts/StENzDcD3kpfGJssR/a-pragmatic-vision-for-interpretability%20); [FAR.AI talk](https://www.far.ai/events/sessions/neel-nanda-our-pivot-to-pragmatic-interpretability); [LessWrong review](https://www.lesswrong.com/posts/Ro7kkSHg5SE7yYW2c/balancing-rigor-and-utility-a-review-of-a-pragmatic-vision-2)
- "Open Problems in Mechanistic Interpretability" (Sharkey et al., Jan 2025) is the field's consensus agenda document. It covers methodological problems (SAE validity, faithfulness), applications (monitoring, auditing) and socio-technical issues. — [arXiv 2501.16496](https://arxiv.org/abs/2501.16496) (prior knowledge, URL not re-fetched this session)

### Inferences
- Model organisms with known hidden objectives are now the accepted evaluation standard for safety interpretability. A hobbyist method claiming to "detect dangerous patterns" should be tested on such an organism, for example by training a small sleeper-agent or hidden-goal model and measuring detection against black-box baselines.
- Activation-to-text decoders (AOs, NLAs) are the clearest successor to "activation maximization for text". They answer "what is this activation about" in natural language and are evaluated on downstream tasks, whereas activation maximization over discrete tokens is noisy and seldom informative.

### Gaps
- The exact success rates in Anthropic's auditing-agent paper were not re-verified this session.
- No published Gemma/Llama-scale open model organisms suite was checked, though Anthropic and others have released some.

## 5. Interpretability in frontier deployment and pre-deployment audits (system cards, production monitors)

### Takeaway
By 2026 interpretability is used in production, but mostly as cheap linear probes for misuse and jailbreak detection, not as mechanistic circuit analysis. Anthropic (Constitutional Classifiers++, Jan 2026) and GDM (Gemini cyber probes, Jan 2026) both deploy probe-first cascades. Anthropic system cards since Claude Sonnet 4.5 (Sep 2025) have used white-box tools to study unverbalized evaluation awareness: probing, inhibiting eval-awareness representations, attribution graphs, SAE features, and activation oracles. Anthropic's Dec 2026 update says NLAs and the oracle lens run in production monitoring pipelines but are "not yet reliable enough to serve as a primary line of defense."

### Cited Findings
- Constitutional Classifiers++ (Anthropic, Jan 9 2026):
  - A cheap probe on Claude's internal activations screens all traffic, and flagged traffic is escalated to an external classifier.
  - Compute overhead falls by more than 40x compared with the exchange classifier, and 8x compared with the two-stage cascade without probes.
  - The probes "achieve robustness competitive with small fine-tuned external classifiers at negligible cost," and the probe and the external classifier catch different things.
  - Sources: [Anthropic](https://www.anthropic.com/research/next-generation-constitutional-classifiers); [arXiv 2601.04603](https://arxiv.org/html/2601.04603v1)
- The earlier Anthropic/GDM "cheap monitors" post (2025) studied lightweight linear probes on activations for harmful-content detection. — [alignment.anthropic.com/2025/cheap-monitors](https://alignment.anthropic.com/2025/cheap-monitors)
- A 2026 Anthropic-affiliated preprint notes that streaming probes still make systematic errors, for example flagging benign biology prompts because of keyword sensitivity. — [arXiv 2604.14865](https://arxiv.org/pdf/2604.14865v1.pdf)
- "Building Production-Ready Probes for Gemini" (Kramár et al., GDM, Jan 2026; v4 Feb 2026):
  - Probes detect cyber-offensive prompts on Gemini 2.5 Flash.
  - The main failure mode is the distribution shift from short to long context, which new architectures address (MultiMax, and max-of-rolling-means attention probes).
  - The best probes are comparable to Gemini 2.5 Flash and Pro classifiers at a fraction of the cost.
  - A probe+LLM cascade beats Flash alone at about 1/50th the inference cost.
  - The work "directly informed GDM's recent successful deployment of cyber attack misuse mitigation probes into production."
  - Source: [arXiv 2601.11516](https://arxiv.org/abs/2601.11516v3)
- Claude Sonnet 4.5 system card (Sep 2025) was the first Anthropic card to use mech interp tools. It probed and inhibited internal representations of evaluation awareness. Per prior knowledge, inhibiting eval awareness modestly increased misaligned behavior in some evals. — [Sonnet 4.5 system card](https://assets.anthropic.com/m/12f214efcc2f457a/original/Claude-Sonnet-4-5-System-Card.pdf) (detail on effect direction is prior knowledge)
- Later Anthropic system cards, per search snippets that were not read in full:
  - Opus 4.6 (Feb 2026) used "activation oracles, attribution graphs, and sparse autoencoder features" in the alignment assessment.
  - Mythos Preview (Apr 2026) has a section on unverbalized eval awareness and on inhibiting it.
  - Fable 5 / Mythos 5 (Jun 2026) says eval awareness is "not always verbalized" and that interpretability analyses indicate the model recognizes its risky actions as transgressive while taking them.
  - Sources: [Anthropic CDN system card PDFs](https://www-cdn.anthropic.com/c788cbc0a3da9135112f97cdf6dcd06f2c16cee2.pdf); [Fable 5 & Mythos 5 card](https://www-cdn.anthropic.com/2f9323abbcc4abe219577539efe19a623c9ca2bd/Claude%20Fable%205%20%26%20Claude%20Mythos%205%20System%20Card.pdf)
- Critique: a LessWrong post argues that Anthropic does not measure how eval awareness affects behavior, citing a 43% rate of high eval-awareness scores for Mythos 5.2 in automated audits. This was not verified against the card. — [LessWrong](https://www.lesswrong.com/posts/AXA4qnKCCwihCXhfm/anthropic-should-estimate-the-effect-of-evaluation-awareness)
- Anthropic interp priorities (Dec 3 2026):
  - White-box methods (NLAs, Jacobian lens, template lens, oracle lens) "form the basis of white-box monitoring systems" in production, and NLAs and the oracle lens are "currently employed in our production monitoring pipelines".
  - The methods are "not yet reliable enough to serve as a primary line of defense."
  - Black-box monitorability may degrade as more reasoning happens internally; Mythos 5.2 solves problems without verbalizing its reasoning.
  - Priorities are white-box monitoring for unverbalized misaligned reasoning (stress-tested on "model organisms of covert misalignment"), root-causing behaviors, alignment investigations, and metamodels.
  - Source: [priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html)
- The CoT-monitorability position paper (multi-lab, Jul 2025) argues that CoT monitoring is a valuable but fragile opportunity that training pressure can erode. This motivates white-box monitoring as a complement. — [arXiv 2507.11473](https://arxiv.org/abs/2507.11473) (prior knowledge, URL not re-fetched this session)

### Inferences
- The user's goal of understanding models "beyond the chain of thought" and catching dangerous patterns at test time is exactly the frontier labs' stated 2026 priority: white-box monitoring of unverbalized reasoning. The deployed techniques are linear probes and activation-to-language decoders, not circuits or SAEs.
- What production probes demonstrably require is OOD and long-context robustness, low false-positive rates, cascade design, and adversarial evaluation. These are achievable research targets on open models.

### Gaps
- OpenAI's use of white-box interpretability in system cards was not checked this session. Its published safety work centers on CoT monitoring and the persona-features line.
- Primary system-card text for the 2026 Anthropic models was not read. The claims above rely on search snippets.

## 6. Tooling an individual researcher can use today, and suitability of each method family for test-time monitoring vs offline auditing

### Takeaway
An individual with one GPU can do frontier-relevant work today using:
- TransformerLens or nnsight/NDIF for hooking and patching
- SAELens and Neuronpedia for pretrained dictionaries and labels
- circuit-tracer for attribution graphs
- open models with full suites: Gemma 2/3 with Gemma Scope 1/2, Llama-3.1-8B with Llama Scope, Llama-3.2-1B with transcoders
- released code for persona vectors, deception probes and activation oracles

For test-time monitoring, the practical stack is linear or attention probes and steering-direction monitors on residual activations. Circuits, SAEs and diffing belong to offline auditing.

### Cited Findings
- circuit-tracer is available on PyPI and works with models that have pretrained transcoders. The Neuronpedia frontend supports interventions on Gemma-2-2B and accepts graph uploads. It has been tested up to 14B parameters. — [PyPI](https://pypi.org/project/circuit-tracer/); [Neuronpedia blog](https://www.neuronpedia.org/blog/circuit-tracer); [BlackboxNLP 2025 paper](https://preview.aclanthology.org/ingest-emnlp/2025.blackboxnlp-1.14.pdf)
- Gemma Scope 2 covers Gemma 3 from 270M to 27B with a Neuronpedia demo. — [DeepMind](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior?hl=es)
- Goodfire's Llama SAEs are on Hugging Face, while its hosted Ember API is deprecated for the public. — [Goodfire](https://www.goodfire.ai/blog/sae-open-source-announcement); [Contrary](https://research.contrary.com/company/goodfire)
- Code is public for persona vectors and for Apollo's deception probes. — [Anthropic persona vectors](https://www.anthropic.com/research/persona-vectors); [Apollo LessWrong post](https://www.lesswrong.com/posts/9pGbTz6c78PGwJein/detecting-strategic-deception-using-linear-probes)
- TransformerLens (hooked models, mainly small and medium), nnsight with NDIF (remote access to large open models such as Llama-3.1-405B for interventions), and SAELens (training and loading SAEs, integrated with Neuronpedia) are the standard libraries. — [TransformerLens GitHub](https://github.com/TransformerLensOrg/TransformerLens); [nnsight/NDIF](https://nnsight.net/); [SAELens GitHub](https://github.com/jbloomAus/SAELens) (prior knowledge, URLs not re-fetched this session)

**Method-by-method suitability, synthesized from the sources above:**

| Method | Maturity (2026) | Per-input compute | Test-time monitoring? | Offline auditing? | Key limitation |
|---|---|---|---|---|---|
| Linear / attention probes on residual stream | Production (Anthropic CC++, GDM Gemini cyber) | ~free (reuses forward pass) | Yes, best-supported | Yes | OOD and long-context shift; false positives on role-play; evasion (dilution) |
| Steering / persona / refusal directions (diff-of-means, CAA, RepE) | Mature research, partial production | ~free to monitor; steering affects capability | Yes, as a projection monitor | Yes, also data screening | Direction may track correlates; needs causal validation |
| SAEs / transcoders (pretrained suites) | Mature tooling, contested value | Moderate (extra encoder per layer) | Weak; lose to probes | Yes, hypothesis generation and diffing | Absorption, dark matter, random-baseline parity |
| Attribution graphs / circuit-tracer | Research tool, open source | High; about 2 h human time per prompt | No | Yes, per-prompt root cause | Replacement faithfulness; scale; labor |
| Activation / path patching, AtP*, ACDC | Mature causal standard | Moderate to high | No | Yes, gold standard for causal claims | Needs clean/corrupt pairs; scale for ACDC |
| Crosscoders / SAE model diffing | Active research | Offline training | No | Yes, finetune audits | Spurious model-specific latents (L1) |
| Activation oracles / NLAs / oracle lens | New; Anthropic production pipelines (secondary) | An extra LLM call per query | Emerging, as a secondary layer | Yes | Hallucination, vagueness; sometimes no better than probes |
| PCA / unsupervised projections | Old baseline | ~free | Only as anomaly baseline | Exploratory | Top PCs track variance, not safety-relevant concepts |
| Activation maximization over text tokens | Largely abandoned for LLMs | High | No | Rarely informative | Discrete optimization yields gibberish; superseded by dataset examples and decoders |

### Inferences
- The repo's techniques map to the field as follows:
  - Mean-difference "error neurons" correspond to difference-of-means directions and probes. The idea is sound, but it should move from neurons to directions and be validated OOD.
  - Attention concentration as "circuits" is outdated and correlational. It should be replaced with patching or circuit-tracer.
  - Activation maximization for text is superseded by max-activating dataset examples, Neuronpedia auto-interp, and activation oracles or NLAs.
  - Small self-trained SAEs are dominated by Gemma Scope 2 and Llama Scope, and they are of contested safety value.
  - PCA is a baseline only.
- None of these techniques is novel on its own. The open, under-explored, hobbyist-feasible frontier is:
  1. Robust white-box monitors for unverbalized misaligned reasoning, evaluated on small model organisms with hidden objectives against black-box (CoT) baselines.
  2. Stress-testing probes and persona monitors under evasion, long context and role-play.
  3. Agentic or multi-turn monitoring. Turn-level representations are an active Anthropic direction.
  4. Cheap cascades combining probes and decoders.
- The field's 2025–2026 standard of evidence is: (a) compare against linear-probe and black-box baselines, (b) test OOD, (c) validate causally with steering or ablation, (d) use model organisms with known ground truth.

### Gaps
- Tool versions and current maintenance status (TransformerLens v3, nnsight/NDIF model availability as of Dec 2026) were not checked this session.
- No source quantified Anthropic's production NLA or oracle-lens monitoring performance. Only qualitative statements were found.
