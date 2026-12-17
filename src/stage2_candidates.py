"""단계2: 후보 노드 찾기.

각 쌍, 위치(the / np1 / verb), 층, SAE feature 마다 diff = act(fg) - act(base).
위치별 점수 = |쌍 평균 diff|, 노드 점수 = 위치별 점수의 평균 (planning 50-57행).
선택: 일반 텍스트 활성화 밀도 > DENSITY_MAX 인 feature 제외,
      유정/무정 양쪽에서 상위 BOTH_TOPK 안에 드는 feature 중 평균 점수 상위 TOP_PER_LAYER 개.
"""
import json

import numpy as np
import torch

from common import (N_LAYERS, RESULTS, ROLES, JumpReLUSAE, load_model, make_pairs, role_positions,
                    run_batch, save_json)

N_PAIRS = int(__import__("os").environ.get("N_PAIRS", 1000))        # 유무정 각각 (전체 4998 조합 중 무작위)
BATCH = 48
DENSITY_MAX = 0.10    # "일반 텍스트에서 항상 켜지는 feature" 기준: 토큰의 10% 이상에서 활성
BOTH_TOPK = 50
TOP_PER_LAYER = 10
REF_DOCS, REF_LEN = 200, 128


def collect_role_resid(model, tok, pairs):
    """[cond(fg,base), pair, role, layer, d] float16 on CPU."""
    out = np.zeros((2, len(pairs), len(ROLES), N_LAYERS, model.config.hidden_size), np.float16)
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        for c, cond in enumerate(["fg", "base"]):
            sents = [getattr(p, cond) for p in chunk]
            filler = ("who" if chunk[0].animacy == "animate" else "what") if cond == "fg" else "that"
            pos = torch.tensor([[role_positions(tok, s, p.prefix, filler, p.np1, p.verb)[r] for r in ROLES]
                                for s, p in zip(sents, chunk)])
            _, resid, _ = run_batch(model, tok, sents)
            stack = torch.stack([resid[L] for L in range(N_LAYERS)], 2)  # B,T,L,d
            ar = torch.arange(len(sents), device=stack.device)[:, None]
            out[c, i:i + len(chunk)] = stack[ar, pos.to(stack.device)].float().cpu().numpy()
    return out


@torch.no_grad()
def reference_density(model, tok, sae, docs):
    fired, total = torch.zeros(sae.W_enc.shape[1], device=sae.W_enc.device), 0
    for i in range(0, len(docs), 16):
        tok.padding_side = "right"
        enc = tok(docs[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=REF_LEN).to(model.device)
        _, resid, _ = run_batch_ids(model, enc, sae.layer)
        mask = enc["attention_mask"].bool()
        mask[:, 0] = False  # BOS 제외
        acts = sae.encode(resid[mask])
        fired += (acts > 0).sum(0)
        total += acts.shape[0]
    return (fired / total).cpu().numpy()


def run_batch_ids(model, enc, layer):
    store = {}
    h = model.model.layers[layer].register_forward_hook(
        lambda m, i, o: store.__setitem__("r", o[0] if isinstance(o, tuple) else o))
    try:
        model(**enc)
    finally:
        h.remove()
    return None, store["r"], None


@torch.no_grad()
def main():
    model, tok = load_model()
    docs = json.loads((RESULTS / "reference_text.json").read_text())[:REF_DOCS]
    pairs = {a: make_pairs(a, N_PAIRS, seed=1) for a in ["animate", "inanimate"]}
    resid = {a: collect_role_resid(model, tok, p) for a, p in pairs.items()}
    print("collected residuals", flush=True)

    n_feat = 16384
    pos_score = {a: np.zeros((N_LAYERS, len(ROLES), n_feat), np.float32) for a in pairs}  # |mean diff|
    mean_act = {a: np.zeros((2, N_LAYERS, len(ROLES), n_feat), np.float32) for a in pairs}
    density = np.zeros((N_LAYERS, n_feat), np.float32)
    candidates = {}
    for L in range(N_LAYERS):
        sae = JumpReLUSAE(L)
        density[L] = reference_density(model, tok, sae, docs)
        for a in pairs:
            x = torch.from_numpy(resid[a][:, :, :, L]).to(sae.W_enc.device)  # 2,P,R,d
            acts = sae.encode(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:3], -1)
            mean_act[a][:, L] = acts.mean(1).cpu().numpy()
            pos_score[a][L] = (acts[0] - acts[1]).mean(0).abs().cpu().numpy()
        node = {a: pos_score[a][L].mean(0) for a in pairs}
        ok = density[L] <= DENSITY_MAX
        top = {a: set(np.argsort(-np.where(ok, node[a], -1))[:BOTH_TOPK]) for a in pairs}
        both = sorted(top["animate"] & top["inanimate"],
                      key=lambda f: -(node["animate"][f] + node["inanimate"][f]))[:TOP_PER_LAYER]
        candidates[L] = [dict(feature=int(f), score_animate=float(node["animate"][f]),
                              score_inanimate=float(node["inanimate"][f]),
                              pos_score_animate=pos_score["animate"][L][:, f].round(3).tolist(),
                              pos_score_inanimate=pos_score["inanimate"][L][:, f].round(3).tolist(),
                              density=float(density[L, f]),
                              neuronpedia=f"https://www.neuronpedia.org/gemma-2-2b/{L}-gemmascope-res-16k/{f}")
                         for f in both]
        print(f"L{L:2d} {sae.name}: excluded dense={int((~ok).sum())}, both-top={len(both)} "
              f"-> {[c['feature'] for c in candidates[L]]}", flush=True)
        del sae
        torch.cuda.empty_cache()

    save_json({str(k): v for k, v in candidates.items()}, "stage2_candidates.json")
    np.savez_compressed(RESULTS / "stage2_arrays.npz", density=density,
                        **{f"pos_score_{a}": pos_score[a] for a in pairs},
                        **{f"mean_act_{a}": mean_act[a] for a in pairs})
    plot(candidates)


def plot(candidates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4))
    for L, cs in candidates.items():
        for c in cs:
            ax.scatter(L, (c["score_animate"] + c["score_inanimate"]) / 2, c="C0", s=12)
    ax.set(xlabel="layer", ylabel="node score (mean of animate/inanimate)",
           title="Stage 2 candidates per layer")
    fig.tight_layout()
    fig.savefig(RESULTS / "stage2_candidates.png", dpi=130)


if __name__ == "__main__":
    main()
