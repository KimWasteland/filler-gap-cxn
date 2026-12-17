"""Shared utilities: data generation, model/SAE loading, role positions, scoring."""
from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TEMPLATES = ROOT / "external" / "causal-filler-gap" / "data" / "templates"
MODEL_ID = "google/gemma-2-2b"
SAE_REPO = "google/gemma-scope-2b-pt-res"
N_LAYERS = 26
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- data

CONSTRUCTION = {
    "animate": ("single_clause_animate.json", "embedded_wh_finite_animate"),
    "inanimate": ("single_clause_inanimate.json", "embedded_wh_finite_inanimate"),
}
ROLES = ["article", "np1", "verb"]  # positions after the filler (planning 단계2)


@dataclass
class Pair:
    animacy: str
    prefix: str
    np1: str
    verb: str
    fg: str    # filler-gap sentence   ("She knows who the client replaced")
    base: str  # non-filler-gap        ("She knows that the client replaced")


def load_spec(animacy: str) -> dict:
    fname, key = CONSTRUCTION[animacy]
    return json.loads((TEMPLATES / fname).read_text(encoding="utf-8"))[key]


def build_sentence(prefix: str, filler: str, np1: str, verb: str) -> str:
    # template: "{prefix} {filler}{nc}{article} {np1} {verb}", nc="", article=" the"
    return f"{prefix} {filler} the {np1} {verb}"


def make_pairs(animacy: str, n: int | None = None, seed: int = 0) -> list[Pair]:
    spec = load_spec(animacy)
    v = spec["variables"]
    fg_filler, base_filler = v["filler"]["fg"][0], v["filler"]["base"][0]
    combos = list(itertools.product(v["prefix"], dict.fromkeys(v["np1"]), dict.fromkeys(v["verb"])))
    rng = random.Random(seed)
    rng.shuffle(combos)
    if n is not None:
        combos = combos[:n]
    return [
        Pair(animacy, p, np1, vb, build_sentence(p, fg_filler, np1, vb), build_sentence(p, base_filler, np1, vb))
        for p, np1, vb in combos
    ]


def label_groups(animacy: str) -> dict[str, list[str]]:
    """gap group (fg) and object group (base); multi-word labels use their first word (planning 41행)."""
    labels = load_spec(animacy)["labels"]
    first = lambda s: (" " + s.split()[0]) if s.startswith(" ") else s
    return {"gap": [first(s) for s in labels["fg"]], "object": [first(s) for s in labels["base"]]}


# ---------------------------------------------------------------- model

def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to(DEVICE)
    model.eval()
    return model, tok


def group_token_ids(tok, words: list[str]) -> list[int]:
    ids = []
    for w in words:
        t = tok(w, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, f"label {w!r} is not a single token: {t}"
        ids.append(t[0])
    return ids


def role_positions(tok, sentence: str, prefix: str, filler: str, np1: str, verb: str) -> dict[str, int]:
    """Token index (with BOS) of the filler, article, last token of np1, last token of verb."""
    enc = tok(sentence, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    spans = {}
    cur = len(prefix) + 1
    for role, text in [("filler", filler), ("article", "the"), ("np1", np1), ("verb", verb)]:
        start = sentence.index(text, cur)
        spans[role] = (start, start + len(text))
        cur = start + len(text)
    pos = {}
    for role, (s, e) in spans.items():
        idx = [i for i, (a, b) in enumerate(offs) if b > s and a < e and b > a]
        pos[role] = idx[-1]
    pos["last"] = len(enc["input_ids"]) - 1
    return pos


def softcap_logits(model, logits: torch.Tensor) -> torch.Tensor:
    cap = getattr(model.config, "final_logit_softcapping", None)
    return logits if not cap else torch.tanh(logits / cap) * cap


def group_score(logprobs: torch.Tensor, gap_ids: list[int], obj_ids: list[int]) -> torch.Tensor:
    """score = log Σ p(gap) - log Σ p(object)   (logprobs: [..., vocab])"""
    return torch.logsumexp(logprobs[..., gap_ids], -1) - torch.logsumexp(logprobs[..., obj_ids], -1)


def _block_out(o):
    return o[0] if isinstance(o, tuple) else o


@torch.no_grad()
def run_batch(model, tok, sentences: list[str], layers=range(N_LAYERS), hooks=None):
    """Right-padded batch. Returns (logits, {layer: raw resid_post [B,T,d]}, last index per row).

    Residuals are captured with forward hooks on each decoder block, so layer 25 is the raw
    block output (HF's hidden_states[-1] has the final norm applied, which the SAE did not see).
    `hooks`: optional {layer: fn(resid)->resid} applied to block outputs (for 단계4).
    """
    tok.padding_side = "right"
    enc = tok(sentences, return_tensors="pt", padding=True).to(DEVICE)
    resid, handles = {}, []
    layers = set(layers)
    hooks = hooks or {}
    for L, block in enumerate(model.model.layers):
        if L not in layers and L not in hooks:
            continue

        def fn(mod, inp, out, L=L):
            h = _block_out(out)
            if L in hooks:
                h = hooks[L](h)
            if L in layers:
                resid[L] = h
            if L in hooks:
                return (h, *out[1:]) if isinstance(out, tuple) else h
        handles.append(block.register_forward_hook(fn))
    try:
        logits = model(**enc).logits
    finally:
        for h in handles:
            h.remove()
    last = enc["attention_mask"].sum(1) - 1
    return logits, resid, last


def logit_lens_logprobs(model, h: torch.Tensor) -> torch.Tensor:
    """Final norm + unembed + softcap on a raw residual, returns log-probs (float32)."""
    logits = model.lm_head(model.model.norm(h))
    return torch.log_softmax(softcap_logits(model, logits.float()), -1)


# ---------------------------------------------------------------- SAE

class JumpReLUSAE:
    def __init__(self, layer: int):
        from huggingface_hub import hf_hub_download

        choice = json.loads((RESULTS / "sae_choice.json").read_text())
        path = hf_hub_download(SAE_REPO, choice[str(layer)])
        p = np.load(path)
        f = lambda k: torch.from_numpy(p[k]).float().to(DEVICE)
        self.W_enc, self.b_enc, self.W_dec, self.b_dec, self.threshold = (
            f("W_enc"), f("b_enc"), f("W_dec"), f("b_dec"), f("threshold"))
        self.layer = layer
        self.name = choice[str(layer)]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x.float() @ self.W_enc + self.b_enc
        return pre * (pre > self.threshold)


def save_json(obj, name: str):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
