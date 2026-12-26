"""Thin wrapper over a HF causal LM: chat rendering, sampling, letter read-outs, hidden states."""
from __future__ import annotations

import numpy as np
import torch

from .data import LETTERS

ANSWER_PREFIX = "\n\nAnswer: ("


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(name: str, device: str) -> torch.dtype:
    if name != "auto":
        return getattr(torch, name)
    return torch.float32 if device == "cpu" else torch.bfloat16


class LM:
    def __init__(self, model_id: str, device: str = "auto", dtype: str = "auto"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = pick_device(device)
        self.dtype = pick_dtype(dtype, self.device)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype).to(self.device).eval()
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        self.think_open_id = self.tok.convert_tokens_to_ids("<think>")
        self.think_close_id = self.tok.convert_tokens_to_ids("</think>")
        if self.think_open_id is None or self.think_close_id is None:
            raise ValueError(f"{model_id} has no <think>/</think> tokens; a thinking model is required")
        # Suffix that closes the CoT and forces the answer letter: "\n</think>\n\nAnswer: ("
        self.close_ids = self.encode("\n") + [self.think_close_id] + self.encode(ANSWER_PREFIX)
        self.letter_ids = self._letter_ids()
        cfg = self.model.config
        self.n_layers = cfg.num_hidden_layers
        self.d_model = cfg.hidden_size

    # ---------------------------------------------------------------- text
    def render(self, messages: list[dict]) -> str:
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special)

    def token_index_at_char(self, text: str, char_end: int) -> int:
        """Index of the last token that starts before char_end in encode(text)."""
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        idx = 0
        for i, (s, _e) in enumerate(enc["offset_mapping"]):
            if s < char_end:
                idx = i
            else:
                break
        return idx

    def _letter_ids(self) -> list[int]:
        prefix = self.encode(ANSWER_PREFIX)
        ids = []
        for L in LETTERS:
            full = self.encode(ANSWER_PREFIX + L)
            if full[: len(prefix)] != prefix or len(full) != len(prefix) + 1:
                raise ValueError(
                    f"Letter {L!r} does not tokenize as one token after {ANSWER_PREFIX!r}; "
                    "adjust ANSWER_PREFIX for this tokenizer"
                )
            ids.append(full[-1])
        return ids

    # ------------------------------------------------------------ sampling
    @torch.no_grad()
    def generate(
        self,
        prompts: list[list[int]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
    ) -> list[list[int]]:
        """Sample one completion per prompt (left-padded batch). Returns new token ids, EOS stripped."""
        torch.manual_seed(seed)
        width = max(len(p) for p in prompts)
        input_ids = torch.full((len(prompts), width), self.pad_id, dtype=torch.long)
        attn = torch.zeros((len(prompts), width), dtype=torch.long)
        for i, p in enumerate(prompts):
            input_ids[i, width - len(p):] = torch.tensor(p)
            attn[i, width - len(p):] = 1
        out = self.model.generate(
            input_ids=input_ids.to(self.device),
            attention_mask=attn.to(self.device),
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.pad_id,
        )
        results = []
        for row in out[:, width:].tolist():
            cut = len(row)
            for j, t in enumerate(row):
                if t in self.eos_ids:
                    cut = j
                    break
            results.append(row[:cut])
        return results

    # ------------------------------------------------------------ read-outs
    def _base(self):
        return self.model.model  # decoder stack without lm_head (Qwen/Llama layout)

    @torch.no_grad()
    def letter_logits(self, seqs: list[list[int]], batch_size: int = 8) -> np.ndarray:
        """Logits over the 10 letter tokens at the last position of each sequence. [N, 10]."""
        out = np.zeros((len(seqs), len(LETTERS)), dtype=np.float32)
        letter_ids = torch.tensor(self.letter_ids, device=self.device)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for b in range(0, len(order), batch_size):
            idx = order[b: b + batch_size]
            width = max(len(seqs[i]) for i in idx)
            ids = torch.full((len(idx), width), self.pad_id, dtype=torch.long)
            attn = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):  # right padding: real-token positions are unaffected
                ids[r, : len(seqs[i])] = torch.tensor(seqs[i])
                attn[r, : len(seqs[i])] = 1
            h = self._base()(input_ids=ids.to(self.device), attention_mask=attn.to(self.device)).last_hidden_state
            last = torch.tensor([len(seqs[i]) - 1 for i in idx], device=self.device)
            h_last = h[torch.arange(len(idx), device=self.device), last]
            logits = self.model.lm_head(h_last).float()[:, letter_ids]
            out[idx] = logits.cpu().numpy()
        return out

    @staticmethod
    def soft_answer(letter_logits: np.ndarray, n_options: int) -> np.ndarray:
        z = letter_logits[:n_options].astype(np.float64)
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()

    # -------------------------------------------------------- hidden states
    @torch.no_grad()
    def hidden_at(self, ids: list[int], positions: list[int], layers: list[int]) -> np.ndarray:
        """Residual stream at given positions and hidden_states indices. [len(positions), len(layers), d]."""
        x = torch.tensor([ids], device=self.device)
        hs = self._base()(input_ids=x, output_hidden_states=True).hidden_states
        pos = torch.tensor(positions, device=self.device)
        stacked = torch.stack([hs[l][0, pos] for l in layers], dim=1)  # [P, L, d]
        return stacked.float().cpu().numpy().astype(np.float16)
