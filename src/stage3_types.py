"""단계3: 노드 유형 판정.

gap 뒤 성분을 붙인 문장으로 위치별 활성화 프로파일을 구한다.
  fg   : "She knows who the client replaced yesterday ."
  base : "She knows that the client replaced him yesterday ."
pre-gap 위치 = the / np1 / verb, post-gap 위치 = yesterday / .

판정 (diff = act(fg) - act(base), 부호는 가장 큰 pre-gap diff 기준으로 맞춤, m = pre-gap 최대 diff):
  tracer : pre-gap 세 위치 모두 diff ≥ ON * m
  output : verb 위치만 diff ≥ ON * m
  other  : 나머지 (패턴 문자열로 기록, 예: "the+np1")
의존상태(꺼짐): fg 활성화가 gap 뒤(yesterday)에서 verb 위치 대비 OFF 이하로 떨어지면 True.
유무정 양쪽 프로파일을 평균해서 판정한다.
"""
import json

import numpy as np
import torch

from common import RESULTS, JumpReLUSAE, load_model, make_pairs, run_batch, save_json

N_PAIRS = 300
BATCH = 48
ON, OFF = 0.3, 0.5
PRE, POST = ["article", "np1", "verb"], ["post1", "post2"]
OBJ = {"animate": "him", "inanimate": "it"}
FILLER = {"animate": "who", "inanimate": "what"}
POST_WORDS = "yesterday ."


def positions(tok, sent, start_char, words):
    """Token index of the last token of each word in `words`, searching from start_char."""
    offs = tok(sent, return_offsets_mapping=True)["offset_mapping"]
    out, cur = [], start_char
    for w in words:
        s = sent.index(w, cur)
        e = s + len(w)
        out.append([i for i, (a, b) in enumerate(offs) if b > s and a < e and b > a][-1])
        cur = e
    return out


def build(p, cond):
    filler = FILLER[p.animacy] if cond == "fg" else "that"
    obj = "" if cond == "fg" else f" {OBJ[p.animacy]}"
    s = f"{p.prefix} {filler} the {p.np1} {p.verb}{obj} {POST_WORDS}"
    start = len(p.prefix) + 1 + len(filler)  # search after the filler
    return s, (start, ["the", p.np1, p.verb, "yesterday", "."])


@torch.no_grad()
def profiles(model, tok, sae, feats, pairs):
    """mean activation [cond, position(5), feat] over pairs."""
    acc = torch.zeros(2, 5, len(feats), device=sae.W_enc.device)
    W, b, thr = sae.W_enc[:, feats], sae.b_enc[feats], sae.threshold[feats]
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        for c, cond in enumerate(["fg", "base"]):
            built = [build(p, cond) for p in chunk]
            sents = [s for s, _ in built]
            pos = torch.tensor([positions(tok, s, st, ws) for s, (st, ws) in built])
            _, resid, _ = run_batch(model, tok, sents, layers=[sae.layer])
            h = resid[sae.layer][torch.arange(len(sents))[:, None], pos.to(model.device)].float()
            pre = h @ W + b
            acc[c] += (pre * (pre > thr)).sum(0)
    return (acc / len(pairs)).cpu().numpy()


def classify(prof):
    """prof: [cond, 5] mean activation for one feature (averaged over animacy)."""
    diff = prof[0] - prof[1]
    pre = diff[:3]
    sign = np.sign(pre[np.argmax(np.abs(pre))]) or 1.0
    pre_s = sign * pre
    m = pre_s.max()
    on = pre_s >= ON * m
    if on.all():
        kind = "tracer"
    elif on[2] and not on[:2].any():
        kind = "output"
    else:
        kind = "other:" + "+".join(n for n, o in zip(["the", "np1", "verb"], on) if o)
    fg_verb, fg_post = prof[0][2], prof[0][3]
    ratio = float(fg_post / fg_verb) if fg_verb > 1e-6 else float("nan")
    return dict(type=kind, sign="fg>base" if sign > 0 else "base>fg",
                post_gap_ratio=ratio,
                dependency_off=bool(sign > 0 and fg_verb > 1e-6 and ratio <= OFF))


@torch.no_grad()
def main():
    model, tok = load_model()
    cands = json.loads((RESULTS / "stage2_candidates.json").read_text(encoding="utf-8"))
    pairs = {a: make_pairs(a, N_PAIRS, seed=2) for a in ["animate", "inanimate"]}
    results = {}
    for L, cs in cands.items():
        if not cs:
            continue
        feats = [c["feature"] for c in cs]
        sae = JumpReLUSAE(int(L))
        prof = {a: profiles(model, tok, sae, feats, p) for a, p in pairs.items()}
        both = (prof["animate"] + prof["inanimate"]) / 2
        results[L] = []
        for k, c in enumerate(cs):
            r = dict(feature=c["feature"], **classify(both[:, :, k]),
                     profile_fg=both[0, :, k].round(3).tolist(), profile_base=both[1, :, k].round(3).tolist(),
                     profile_by_animacy={a: {"fg": prof[a][0, :, k].round(3).tolist(),
                                             "base": prof[a][1, :, k].round(3).tolist()} for a in prof},
                     neuronpedia=c["neuronpedia"])
            results[L].append(r)
        print(f"L{L}: " + ", ".join(f"{r['feature']}={r['type']}{'*' if r['dependency_off'] else ''}"
                                    for r in results[L]), flush=True)
        del sae
        torch.cuda.empty_cache()
    save_json(results, "stage3_types.json")
    plot(results)


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = sorted(results, key=int)
    kinds = ["tracer", "output", "other"]
    cnt = {k: [sum(r["type"].split(":")[0] == k for r in results[L]) for L in layers] for k in kinds}
    dep = [sum(r["dependency_off"] for r in results[L]) for L in layers]
    fig, ax = plt.subplots(figsize=(12, 4))
    bottom = np.zeros(len(layers))
    for k in kinds:
        ax.bar(layers, cnt[k], bottom=bottom, label=k)
        bottom += cnt[k]
    ax.plot(layers, dep, "k^", label="dependency_off (off after gap)")
    ax.set(xlabel="layer", ylabel="# candidates", title="Stage 3 node types")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "stage3_types.png", dpi=130)


if __name__ == "__main__":
    main()
