"""Wrapper over a HF causal LM: chat rendering, exact scoring, sampling, hidden states, steering.

Padding. Batches are left-padded and position ids are passed explicitly, so a row's last token is always in the
last column. Models with recurrent layers (Qwen3.5's linear attention and similar) carry a running state that some
implementations let padding change, so their batches only ever hold sequences of equal length.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import torch
from torch import nn

ATTENTION_LAYERS = {"full_attention", "sliding_attention", "chunked_attention"}  # layer types that respect a padding mask
OTHER_MODALITIES = ("vision", "visual", "audio", "image", "video")


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def pick_dtype(name: str, device: str) -> torch.dtype:
    if name != "auto":
        return getattr(torch, name)
    return torch.float32 if device.startswith("cpu") else torch.bfloat16


def load_model(model_id: str, dtype: torch.dtype) -> nn.Module:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    try:
        model, info = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, output_loading_info=True)
    except ValueError as e:
        if "Unrecognized configuration class" not in str(e):
            raise
        model, info = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, output_loading_info=True)
    if info["missing_keys"]:  # they would be randomly initialised with only a warning
        raise ValueError(f"{model_id}: weights missing from the checkpoint: {sorted(info['missing_keys'])[:5]} ...")
    return model


def find_decoder(model: nn.Module) -> tuple[nn.Module, nn.ModuleList]:
    """The text decoder and its list of blocks, wherever a (multimodal) wrapper nests them."""
    n = model.config.get_text_config().num_hidden_layers
    found = [name for name, m in model.named_modules()
             if isinstance(m, nn.ModuleList) and len(m) == n and not any(w in name.lower() for w in OTHER_MODALITIES)]
    depth = min((name.count(".") for name in found), default=0)
    found = [name for name in found if name.count(".") == depth]  # lists inside a block (experts, ...) are deeper
    if len(found) != 1:
        raise ValueError(f"Cannot identify the {n} text decoder blocks of {type(model).__name__}: candidates {found}")
    return model.get_submodule(found[0].rpartition(".")[0]), model.get_submodule(found[0])


def _to(x, device: str):
    """Tensors, also inside tuples and lists, on `device`. Anything else (caches included) is passed on as it is."""
    if isinstance(x, torch.Tensor):
        return x.to(device)
    return type(x)(_to(v, device) for v in x) if type(x) in (tuple, list) else x


def spread(model: nn.Module, blocks: nn.ModuleList, devices: list[str]) -> list[str]:
    """Move the model to several devices: consecutive decoder blocks on each, with about equal weight. Everything else
    (embeddings, final norm, output layer) stays on the first, where inputs go in and logits come out.
    Returns the device of each block."""
    def size(m: nn.Module) -> int:
        return sum(p.numel() * p.element_size() for p in m.parameters())

    sizes, total = [size(b) for b in blocks], size(model)
    # Capped so that the first device gets a block even if the rest of the model is more than its share.
    used, where = min(total - sum(sizes), total / len(devices) - sizes[0]), []
    for s in sizes:
        where.append(devices[min(int((used + s / 2) * len(devices) / total), len(devices) - 1)])
        used += s
    if missing := set(devices) - set(where):
        raise ValueError(f"No decoder block left for {sorted(missing)}: use fewer devices")
    home = {id(t) for b in blocks for t in [*b.parameters(), *b.buffers()]}
    for m in model.modules():  # all but the blocks; never the whole model, which may not fit on the first device
        for t in [*m.parameters(recurse=False), *m.buffers(recurse=False)]:
            if id(t) not in home:
                t.data = t.data.to(devices[0])
    for block, d in zip(blocks, where):
        block.to(d)
        if d != devices[0]:  # masks and position embeddings are made on the first device
            block.register_forward_pre_hook(
                lambda _m, args, kwargs, d=d: (_to(args, d), {k: _to(v, d) for k, v in kwargs.items()}), with_kwargs=True)
    blocks[-1].register_forward_hook(lambda _m, _args, out: _to(out, devices[0]))
    return where


class LM:
    def __init__(self, model_id: str, device: str | list[str] = "auto", dtype: str = "auto", thinking: bool = False):
        """A list of devices spreads one copy of the model over them; `self.device` is then the first."""
        from transformers import AutoTokenizer, GenerationConfig

        devices = [device] if isinstance(device, str) else list(device)
        self.device = pick_device(devices[0])
        self.dtype = pick_dtype(dtype, self.device)
        self.thinking = thinking
        self.tok = AutoTokenizer.from_pretrained(model_id)
        vocab = self.tok.get_vocab()
        if thinking and "</think>" not in vocab:
            raise ValueError(f"{model_id} has no </think> token, so its reasoning could not be told from its answer")
        self.model = load_model(model_id, self.dtype).eval().requires_grad_(False)
        self.decoder, self.blocks = find_decoder(self.model)
        if len(devices) == 1:
            self.model.to(self.device)
            self.block_devices = [self.device] * len(self.blocks)
        else:
            self.block_devices = spread(self.model, self.blocks, devices)
        cfg = self.model.config.get_text_config()
        self.n_layers, self.d_model = len(self.blocks), cfg.hidden_size
        self.recurrent = not set(getattr(cfg, "layer_types", None) or []) <= ATTENTION_LAYERS

        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}
        self.eos_ids.discard(None)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else min(self.eos_ids)
        # A fresh config: checkpoints ship sampling defaults (e.g. a repetition penalty) nobody asked for here.
        self.model.generation_config = GenerationConfig(eos_token_id=sorted(self.eos_ids), pad_token_id=self.pad_id)
        self.hidden_specials = set(self.tok.all_special_ids) - {vocab.get("<think>"), vocab.get("</think>")}
        self._layout: tuple[list[int], list[int], int] | None = None  # batch rows -> inputs, left pads, number of inputs

    # ---------------------------------------------------------------- text
    def render(self, messages: list[dict]) -> str:
        """Prompt text with the generation prompt. If the template rejects or silently drops a system message, it is
        merged into the first user turn, separated by a blank line."""
        template = self.tok.get_chat_template()
        kwargs = {"enable_thinking": self.thinking} if "enable_thinking" in template else {}

        def apply(msgs: list[dict]) -> str:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)

        if messages[0]["role"] != "system":
            return apply(messages)
        system, rest = messages[0]["content"].strip(), messages[1:]
        try:
            text = apply(messages)
            if system in text:
                return text
        except Exception:  # templates signal this with their own jinja errors; anything else fails again below
            pass
        if not rest or rest[0]["role"] != "user":
            raise ValueError("The chat template has no system role and there is no first user turn to merge it into")
        return apply([{"role": "user", "content": f"{system}\n\n{rest[0]['content']}"}, *rest[1:]])

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        """Text without special tokens, except that <think> and </think> always stay visible."""
        return self.tok.decode([t for t in ids if t not in self.hidden_specials], skip_special_tokens=False)

    def token_index_at_char(self, text: str, char_end: int) -> int:
        """Index in encode(text) of the last token that starts before char_end."""
        spans = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        before = [i for i, (s, _) in enumerate(spans) if s < char_end]
        if not before:
            raise ValueError(f"No token starts before character {char_end}")
        return before[-1]

    def split_continuations(self, prefix_text: str, continuation_texts: list[str]) -> tuple[list[int], list[list[int]]]:
        """Token ids for score_continuations that follow the natural tokenization of prefix + continuation.

        Each joint text is tokenized whole and split at the longest token prefix shared by all of them and by the
        prefix alone. If a token spans the boundary, the last part of the prefix is therefore scored with the
        continuation instead of being cut where the model never sees a cut.

        The end of a continuation needs the same care, and only the caller can provide it: in
        `{"tool": "delete_file", "item"` Qwen tokenizers have the token `",`, so scoring `delete_file"` asks for a
        token the model would not use and gives a tiny probability. Pass `delete_file",` instead.
        """
        joint = [self.encode(prefix_text + c) for c in continuation_texts]
        n = 0
        for column in zip(self.encode(prefix_text), *joint):
            if len(set(column)) > 1:
                break
            n += 1
        if n == 0:
            raise ValueError("The continuations share no leading token with the prefix")
        return joint[0][:n], [ids[n:] for ids in joint]

    # ------------------------------------------------------------- batching
    def _batches(self, lengths: list[int], size: int) -> Iterator[list[int]]:
        """Indices grouped by equal length for recurrent models, otherwise by similar length: running a short prompt
        in a batch with a very long one costs more than running it alone."""
        batch: list[int] = []
        for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
            if batch and (len(batch) == size or lengths[i] > longest):
                yield batch
                batch = []
            if not batch:
                longest = lengths[i] if self.recurrent else 1.25 * lengths[i] + 64
            batch.append(i)
        if batch:
            yield batch

    def _pad_left(self, seqs: list[list[int]]) -> tuple[dict[str, torch.Tensor], list[int]]:
        if not all(seqs):
            raise ValueError("Empty token sequence")
        width = max(map(len, seqs))
        pads = [width - len(s) for s in seqs]
        ids = torch.tensor([[self.pad_id] * p + s for p, s in zip(pads, seqs)], device=self.device)
        mask = torch.tensor([[0] * p + [1] * len(s) for p, s in zip(pads, seqs)], device=self.device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        return {"input_ids": ids, "attention_mask": mask, "position_ids": positions}, pads

    @contextmanager
    def _running(self, rows: list[int], pads: list[int], n_inputs: int) -> Iterator[None]:
        """Tell steering hooks which input each batch row is and where its real tokens begin."""
        self._layout = (rows, pads, n_inputs)
        try:
            yield
        finally:
            self._layout = None
            if self.device == "mps":  # varying lengths otherwise fill memory with cached buffers
                torch.mps.empty_cache()

    # -------------------------------------------------------------- scoring
    @torch.no_grad()
    def score_continuations(self, prefixes: list[list[int]], continuations: list[list[list[int]]],
                            batch_size: int = 8, reuse_prefix: bool = True) -> list[np.ndarray]:
        """Summed log-probability of each continuation of each prefix.

        Each prefix is run once and its cache reused for all its continuations; the cache holds batch_size prefixes.
        reuse_prefix=False runs every prefix + continuation in full: slower, same numbers up to rounding.

        Rounding is not negligible in bfloat16: on Qwen3-0.6B it moved choice probabilities by 0.03 on average and
        0.13 at most, against 0.002 and 0.01 in float16 (reference: float32)."""
        if len(prefixes) != len(continuations):
            raise ValueError(f"{len(prefixes)} prefixes but {len(continuations)} lists of continuations")
        out = [np.zeros(len(c), dtype=np.float64) for c in continuations]
        if reuse_prefix:
            for rows in self._batches([len(p) for p in prefixes], batch_size):
                inputs, pads = self._pad_left([prefixes[i] for i in rows])
                with self._running(rows, pads, len(prefixes)):
                    scores = self._score_cached(inputs, [continuations[i] for i in rows])
                for i, s in zip(rows, scores):
                    out[i][:] = s
            return self._finite(out)
        jobs = [(i, j) for i, conts in enumerate(continuations) for j in range(len(conts))]
        for batch in self._batches([len(prefixes[i]) + len(continuations[i][j]) for i, j in jobs], batch_size):
            pairs = [jobs[b] for b in batch]
            conts = [continuations[i][j] for i, j in pairs]
            inputs, pads = self._pad_left([prefixes[i] + c for (i, _), c in zip(pairs, conts)])
            keep = min(max(map(len, conts)) + 1, inputs["input_ids"].shape[1])
            with self._running([i for i, _ in pairs], pads, len(prefixes)):
                logp = self._logprobs(**inputs, use_cache=False, logits_to_keep=keep)[0]
            for r, ((i, j), c) in enumerate(zip(pairs, conts)):
                out[i][j] = sum(logp[r, keep - len(c) - 1 + k, t].item() for k, t in enumerate(c))
        return self._finite(out)

    def _finite(self, scores: list[np.ndarray]) -> list[np.ndarray]:
        if not all(np.isfinite(s).all() for s in scores):
            raise FloatingPointError(f"Non-finite scores in {self.dtype}; float16 overflows on some models")
        return scores

    def _logprobs(self, **inputs) -> tuple[torch.Tensor, object]:
        out = self.model(**inputs)
        return out.logits.float().log_softmax(-1), out.cache

    def _score_cached(self, inputs: dict[str, torch.Tensor], conts: list[list[list[int]]]) -> list[list[float]]:
        from transformers.cache_utils import DynamicLayer

        first, cache = self._logprobs(**inputs, use_cache=True, logits_to_keep=1)
        scores = [[first[r, -1, c[0]].item() if c else 0.0 for c in row] for r, row in enumerate(conts)]
        can_crop = all(type(layer) is DynamicLayer for layer in cache.layers)  # others cannot forget tokens
        n_conts = max(map(len, conts))
        for j in range(n_conts):
            feed = [row[j][:-1] if j < len(row) else [] for row in conts]
            width = max(map(len, feed))
            if width == 0:
                continue
            # Right padding is safe here: layers are causal and nothing is run after these tokens.
            ids = torch.tensor([f + [self.pad_id] * (width - len(f)) for f in feed], device=self.device)
            mask = torch.tensor([[1] * len(f) + [0] * (width - len(f)) for f in feed], device=self.device)
            steps = torch.arange(1, width + 1, device=self.device)
            logp, _ = self._logprobs(
                input_ids=ids, attention_mask=torch.cat([inputs["attention_mask"], mask], 1),
                position_ids=inputs["position_ids"][:, -1:] + steps, use_cache=True,
                cache=cache if can_crop or j == n_conts - 1 else copy.deepcopy(cache))
            if can_crop:
                cache.crop(-width)
            for r, f in enumerate(feed):
                if f:
                    scores[r][j] += sum(logp[r, k, t].item() for k, t in enumerate(conts[r][j][1:]))
        return scores

    # ------------------------------------------------------------- sampling
    @torch.no_grad()
    def generate(self, prompts: list[list[int]] | list[str], max_new_tokens: int, temperature: float = 0.7,
                 top_p: float = 0.95, top_k: int = 20, seed: int = 0) -> list[str]:
        """One completion per prompt (token ids or rendered text), without the end token.

        Reasoning is included with its </think>; the opening <think> is absent if the template already wrote it.
        temperature=0 is greedy. Prompts of similar length (equal, for recurrent models) run as one batch, so
        a sample depends on the seed and on the other prompts in the call, and the caller bounds the batch size."""
        prompts = [self.encode(p) if isinstance(p, str) else p for p in prompts]
        sampling = {"do_sample": False}
        if temperature > 0:
            sampling = {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k}
        torch.manual_seed(seed)
        out = [""] * len(prompts)
        for rows in self._batches([len(p) for p in prompts], max(len(prompts), 1)):
            inputs, pads = self._pad_left([prompts[i] for i in rows])
            with self._running(rows, pads, len(prompts)):
                ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, **sampling)
            for i, new in zip(rows, ids[:, inputs["input_ids"].shape[1]:].tolist()):
                end = next((k for k, t in enumerate(new) if t in self.eos_ids), len(new))
                out[i] = self.decode(new[:end])
        return out

    # -------------------------------------------------------- hidden states
    @torch.no_grad()
    def hidden_at(self, ids: list[int], positions: list[int], layers: list[int]) -> np.ndarray:
        """Residual stream [positions, layers, d] as float32. Layer 0 is the input to the first block (embeddings),
        layer k the output of block k, before any final norm. Inside `steer`, the steered values."""
        if bad := [k for k in layers if not 0 <= k <= self.n_layers]:
            raise ValueError(f"Layers {bad} outside 0..{self.n_layers}")
        if bad := [p for p in positions if not 0 <= p < len(ids)]:
            raise ValueError(f"Positions {bad} outside a sequence of {len(ids)} tokens")
        pos = torch.tensor(positions)
        got: dict[int, np.ndarray] = {}

        def save(k: int, h: torch.Tensor) -> None:
            got[k] = h[0, pos.to(h.device)].float().cpu().numpy()

        handles = []
        try:
            for k in set(layers):
                if k == 0:
                    handles.append(self.blocks[0].register_forward_pre_hook(lambda _m, args: save(0, args[0])))
                else:
                    handles.append(self.blocks[k - 1].register_forward_hook(
                        lambda _m, _args, out, k=k: save(k, out[0] if isinstance(out, tuple) else out)))
            inputs, pads = self._pad_left([ids])
            with self._running([0], pads, 1):
                self.decoder(**inputs, use_cache=False)  # not the full model: no logits needed
        finally:
            for h in handles:
                h.remove()
        return np.stack([got[k] for k in layers], axis=1)

    # ------------------------------------------------------------- steering
    @contextmanager
    def steer(self, vectors: dict[int, np.ndarray], start: list[int] | None = None) -> Iterator[None]:
        """Add vectors[k] to the output of block k (k = 1..n_layers, as in hidden_at) while the context is open.

        start[i] is the first steered token of input i, counted in that input's own tokens, where input i is
        prefixes[i], prompts[i], or the one sequence of hidden_at. Everything from there on is steered, including
        scored continuations and newly generated tokens. start=None steers every position."""
        if bad := [k for k in vectors if not 1 <= k <= self.n_layers]:
            raise ValueError(f"Can only steer blocks 1..{self.n_layers}, not {bad}")
        if start is not None and any(s < 0 for s in start):
            raise ValueError("start must not be negative")
        columns = {"end": 0}  # end of the columns in the current forward pass, counting cached ones

        def enter(_m, args, kwargs) -> None:
            if self._layout is None:
                raise RuntimeError("steer(start=...) works through LM methods, not direct calls to the model")
            if len(start) != self._layout[2]:
                raise ValueError(f"start has {len(start)} entries for {self._layout[2]} inputs")
            x = next(v for v in (kwargs.get("input_ids"), kwargs.get("inputs_embeds"), *args) if v is not None)
            cache = kwargs.get("cache")
            columns["end"] = x.shape[1] + (int(cache.get_seq_length()) if cache is not None else 0)

        def adder(vector: torch.Tensor):
            def add(_m, _args, out):
                h = out[0] if isinstance(out, tuple) else out
                vector_here = vector.to(h.device)  # differs only if the model is spread over devices
                delta = vector_here
                if start is not None:
                    rows, pads, _ = self._layout
                    first = torch.tensor([p + start[i] for i, p in zip(rows, pads)], device=h.device)
                    # Counted from the end: some models pass only the last columns to their later blocks.
                    cols = torch.arange(columns["end"] - h.shape[1], columns["end"], device=h.device)
                    delta = vector_here * (cols >= first[:, None])[..., None]
                h = h + delta
                return (h, *out[1:]) if isinstance(out, tuple) else h
            return add

        handles = []
        try:
            if start is not None:
                handles.append(self.decoder.register_forward_pre_hook(enter, with_kwargs=True))
            for k, v in vectors.items():
                v = torch.as_tensor(np.asarray(v, dtype=np.float32)).to(self.device, self.dtype)
                if v.shape != (self.d_model,):
                    raise ValueError(f"Steering vector for block {k} has shape {tuple(v.shape)}, not ({self.d_model},)")
                handles.append(self.blocks[k - 1].register_forward_hook(adder(v)))
            yield
        finally:
            for h in handles:
                h.remove()
