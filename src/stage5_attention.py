"""단계5 (추가): attention head 가 filler-gap 정보를 잡는가.

1) 패턴: 각 층, head 에서 query 위치(the/np1/verb)가 filler 위치에 주는 attention 을 fg/base 로 비교.
   차이 = attn_fg(verb, who/what) - attn_base(verb, that)
2) gap 이후: 확장 문장 "...replaced yesterday ." 에서 attn(yesterday, filler)가
   attn(verb, filler) 대비 얼마나 줄어드는지 (fg 문장).
3) 인과: activation patching. fg 문장의 마지막 위치에서 head h 의 출력(o_proj 입력 slice)을
   짝 base 문장의 값으로 바꿨을 때 score 변화 (음수일수록 그 head 가 gap 예측에 기여).
"""
import json

import numpy as np
import torch

from common import (N_LAYERS, RESULTS, group_score, group_token_ids, label_groups, load_model, make_pairs,
                    role_positions, save_json)

N_PAIRS = 200
BATCH = 25
FILLER = {"animate": "who", "inanimate": "what"}
OBJ = {"animate": "him", "inanimate": "it"}


def tokens(tok, sents):
    tok.padding_side = "right"
    return tok(sents, return_tensors="pt", padding=True).to("cuda")


@torch.no_grad()
def attention_patterns(model, tok, pairs, a):
    """returns attn[cond, query_role(3), layer, head] to the filler, and post-gap ratio [layer, head]."""
    H = model.config.num_attention_heads
    roles = ["article", "np1", "verb"]
    acc = np.zeros((2, 3, N_LAYERS, H))
    post = np.zeros((2, N_LAYERS, H))  # fg: [attn(verb, filler), attn(yesterday, filler)] on extended sentences
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        for c, (cond, filler) in enumerate([("fg", FILLER[a]), ("base", "that")]):
            sents = [getattr(p, cond) for p in chunk]
            pos = [role_positions(tok, s, p.prefix, filler, p.np1, p.verb) for s, p in zip(sents, chunk)]
            out = model(**tokens(tok, sents), output_attentions=True)
            for L, att in enumerate(out.attentions):  # [B,H,T,T]
                for b, ps in enumerate(pos):
                    for r, role in enumerate(roles):
                        acc[c, r, L] += att[b, :, ps[role], ps["filler"]].float().cpu().numpy()
        # 확장 fg 문장
        ext = [f"{p.fg} yesterday ." for p in chunk]
        pos = [role_positions(tok, s, p.prefix, FILLER[a], p.np1, p.verb) for s, p in zip(ext, chunk)]
        ypos = [len(tok(p.fg)["input_ids"]) for p in chunk]  # first token after the verb = " yesterday"
        out = model(**tokens(tok, ext), output_attentions=True)
        for L, att in enumerate(out.attentions):
            for b, ps in enumerate(pos):
                post[0, L] += att[b, :, ps["verb"], ps["filler"]].float().cpu().numpy()
                post[1, L] += att[b, :, ypos[b], ps["filler"]].float().cpu().numpy()
    return acc / len(pairs), post / len(pairs)


@torch.no_grad()
def head_patching(model, tok, pairs, a):
    """Δscore when head (L,h) output at the last position of fg is replaced by the base run's value."""
    H, dh = model.config.num_attention_heads, model.config.head_dim
    g = label_groups(a)
    gap_ids, obj_ids = group_token_ids(tok, g["gap"]), group_token_ids(tok, g["object"])
    effect = np.zeros((N_LAYERS, H))
    clean_total = 0.0
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        fg = [p.fg for p in chunk]
        base = [p.base for p in chunk]
        assert all(len(tok(x)["input_ids"]) == len(tok(y)["input_ids"]) for x, y in zip(fg, base))
        enc_fg, enc_base = tokens(tok, fg), tokens(tok, base)
        last = enc_fg["attention_mask"].sum(1) - 1
        ar = torch.arange(len(fg), device=last.device)
        # base run: cache o_proj inputs at the last position
        cache, hs = {}, []
        for L, layer in enumerate(model.model.layers):
            hs.append(layer.self_attn.o_proj.register_forward_pre_hook(
                lambda m, inp, L=L: cache.__setitem__(L, inp[0][ar, last].clone())))
        model(**enc_base)
        for h in hs:
            h.remove()

        def score(logits):
            lp = torch.log_softmax(logits[ar, last].float(), -1)
            return group_score(lp, gap_ids, obj_ids)
        clean = score(model(**enc_fg).logits)
        clean_total += float(clean.sum())
        for L, layer in enumerate(model.model.layers):
            for head in range(H):
                sl = slice(head * dh, (head + 1) * dh)

                def pre(m, inp, L=L, sl=sl):
                    x = inp[0].clone()
                    x[ar, last, sl] = cache[L][:, sl]
                    return (x,)
                hk = layer.self_attn.o_proj.register_forward_pre_hook(pre)
                try:
                    effect[L, head] += float((score(model(**enc_fg).logits) - clean).sum())
                finally:
                    hk.remove()
        print(f"  {a} patching batch {i // BATCH + 1}/{(len(pairs) + BATCH - 1) // BATCH}", flush=True)
    return effect / len(pairs), clean_total / len(pairs)


@torch.no_grad()
def main():
    model, tok = load_model()
    res, arrays = {}, {}
    for a in ["animate", "inanimate"]:
        pairs = make_pairs(a, N_PAIRS, seed=4)
        att, post = attention_patterns(model, tok, pairs, a)
        eff, clean = head_patching(model, tok, pairs, a)
        arrays[a] = dict(att=att, post=post, eff=eff)
        res[a] = dict(clean_score_fg=clean)
        print(a, "done", flush=True)

    # 유무정 평균
    att = (arrays["animate"]["att"] + arrays["inanimate"]["att"]) / 2
    post = (arrays["animate"]["post"] + arrays["inanimate"]["post"]) / 2
    eff = (arrays["animate"]["eff"] + arrays["inanimate"]["eff"]) / 2
    diff_verb = att[0, 2] - att[1, 2]  # [L,H]
    heads = []
    for L in range(N_LAYERS):
        for h in range(att.shape[-1]):
            heads.append(dict(
                head=f"L{L}H{h}", layer=L, h=h,
                attn_fg=att[0, :, L, h].round(3).tolist(), attn_base=att[1, :, L, h].round(3).tolist(),
                diff_verb=float(diff_verb[L, h]),
                post_gap_ratio=float(post[1, L, h] / post[0, L, h]) if post[0, L, h] > 1e-4 else None,
                patch_effect=float(eff[L, h]),
                patch_effect_animate=float(arrays["animate"]["eff"][L, h]),
                patch_effect_inanimate=float(arrays["inanimate"]["eff"][L, h])))
    res["heads_by_attention_diff"] = sorted(heads, key=lambda d: -d["diff_verb"])[:15]
    res["heads_by_patch_effect"] = sorted(heads, key=lambda d: d["patch_effect"])[:15]
    flat_d, flat_e = diff_verb.ravel(), eff.ravel()
    res["corr_attention_diff_vs_patch_effect"] = float(np.corrcoef(flat_d, flat_e)[0, 1])
    save_json(res, "stage5_attention.json")
    np.savez_compressed(RESULTS / "stage5_attention.npz",
                        **{f"{k}_{a}": v for a, d in arrays.items() for k, v in d.items()})
    plot(diff_verb, eff, post, att)
    show_examples(model, tok, [(d["layer"], d["h"]) for d in res["heads_by_patch_effect"][:4]])

    print("top heads by attn(verb, filler) difference:")
    for d in res["heads_by_attention_diff"][:10]:
        print(f"  {d['head']}: diff={d['diff_verb']:+.3f} fg={d['attn_fg']} base={d['attn_base']} "
              f"post/verb={d['post_gap_ratio']} patch={d['patch_effect']:+.3f}")
    print("top heads by patching effect:")
    for d in res["heads_by_patch_effect"][:10]:
        print(f"  {d['head']}: patch={d['patch_effect']:+.3f} (anim {d['patch_effect_animate']:+.2f} / "
              f"inanim {d['patch_effect_inanimate']:+.2f}) diff={d['diff_verb']:+.3f} post/verb={d['post_gap_ratio']}")
    print("corr(attention diff, patch effect) =", res["corr_attention_diff_vs_patch_effect"])


def plot(diff_verb, eff, post, att):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, m, title, cmap in [
        (axes[0], diff_verb.T, "attn(verb, filler): fg - base", "RdBu_r"),
        (axes[1], eff.T, "Patching effect (fg with base head output)\nΔscore at verb", "RdBu_r"),
        (axes[2], np.where(post[0] > 0.02, post[1] / np.maximum(post[0], 1e-6), np.nan).T,
         "fg: attn(yesterday, filler) / attn(verb, filler)\n(heads with attn(verb, filler) > 0.02)", "viridis")]:
        v = np.nanmax(np.abs(m))
        im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=-v if cmap == "RdBu_r" else 0,
                       vmax=v if cmap == "RdBu_r" else min(v, 1.5))
        ax.set(title=title, xlabel="layer", ylabel="head")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(RESULTS / "stage5_attention_heads.png", dpi=130)


@torch.no_grad()
def show_examples(model, tok, heads):
    """Attention heatmaps of the top heads for one fg / base / extended sentence."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sents = ["She knows who the client replaced", "She knows that the client replaced",
             "She knows who the client replaced yesterday ."]
    fig, axes = plt.subplots(len(heads), len(sents), figsize=(5 * len(sents), 4.2 * len(heads)))
    for c, s in enumerate(sents):
        enc = tok(s, return_tensors="pt").to("cuda")
        att = model(**enc, output_attentions=True).attentions
        labels = [tok.decode([t]) for t in enc["input_ids"][0]]
        for r, (L, h) in enumerate(heads):
            ax = axes[r, c]
            ax.imshow(att[L][0, h].float().cpu().numpy()[1:, 1:], cmap="Blues")  # BOS 제외, 색 범위 자동
            ax.set_xticks(range(len(labels) - 1), labels[1:], rotation=90, fontsize=8)
            ax.set_yticks(range(len(labels) - 1), labels[1:], fontsize=8)
            ax.set_title(f"L{L}H{h} | {s}", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "stage5_attention_examples.png", dpi=110)


if __name__ == "__main__":
    main()
