"""단계4: 증폭하기 / 꺼보기 (확인용).

각 후보 feature f (층 L) 에 대해 filler 뒤 모든 위치에서 residual 을 SAE 방향으로 편집한다.
SAE 복원 오차는 건드리지 않는다: h' = h + (a_target - a_f(h)) * W_dec[f]
  꺼보기 (fg 문장)  : a_target = 0, score(fg) 변화 측정
  증폭   (base 문장): a_target = a_f(h) + k * (fg 평균 활성화), score(base) 변화 측정
비교 기준선: 같은 층의 무작위 feature (활성 밀도 조건만 맞춤) 에 같은 개입.
출력: 각 feature 의 Δscore (개입 후 - 개입 전) 평균.
"""
import json

import numpy as np
import torch

from common import (RESULTS, JumpReLUSAE, group_score, group_token_ids, label_groups, load_model,
                    make_pairs, role_positions, run_batch, save_json, softcap_logits)

N_PAIRS = 200
BATCH = 50
AMP_K = [1.0, 4.0]
N_RANDOM = 3


def score_last(model, logits, last, gap_ids, obj_ids):
    ar = torch.arange(len(last), device=last.device)
    lp = torch.log_softmax(logits[ar, last].float(), -1)  # HF logits already softcapped
    return group_score(lp, gap_ids, obj_ids)


def edit_hook(sae, f, mask, mode, amount):
    w, b, thr, d = sae.W_enc[:, f], sae.b_enc[f], sae.threshold[f], sae.W_dec[f]

    def fn(h):
        pre = h.float() @ w + b
        a = pre * (pre > thr)
        target = torch.zeros_like(a) if mode == "ablate" else a + amount
        delta = ((target - a) * mask)[..., None] * d
        return (h.float() + delta).to(h.dtype)
    return fn


@torch.no_grad()
def evaluate(model, tok, sae, f, data, fg_mean_act):
    out = {}
    for mode, cond, amounts in [("ablate", "fg", [0.0]), ("amplify", "base", [k * fg_mean_act for k in AMP_K])]:
        for amt in amounts:
            deltas = []
            for a, d in data.items():
                for sents, mask, gap_ids, obj_ids, clean in d[cond]:
                    logits, _, last = run_batch(model, tok, sents, layers=[],
                                                hooks={sae.layer: edit_hook(sae, f, mask, mode, amt)})
                    deltas.append((score_last(model, logits, last, gap_ids, obj_ids) - clean).cpu())
            key = mode if mode == "ablate" else f"amplify_x{amt / fg_mean_act:g}" if fg_mean_act > 0 else "amplify"
            out[key] = float(torch.cat(deltas).mean())
    return out


def prepare(model, tok):
    data = {}
    for a in ["animate", "inanimate"]:
        pairs = make_pairs(a, N_PAIRS, seed=3)
        g = label_groups(a)
        gap_ids, obj_ids = group_token_ids(tok, g["gap"]), group_token_ids(tok, g["object"])
        data[a] = {}
        for cond, filler in [("fg", "who" if a == "animate" else "what"), ("base", "that")]:
            batches = []
            for i in range(0, len(pairs), BATCH):
                chunk = pairs[i:i + BATCH]
                sents = [getattr(p, cond) for p in chunk]
                fpos = [role_positions(tok, s, p.prefix, filler, p.np1, p.verb)["filler"] for s, p in zip(sents, chunk)]
                T = max(len(tok(s)["input_ids"]) for s in sents)
                mask = (torch.arange(T)[None] > torch.tensor(fpos)[:, None]).float().to(model.device)
                logits, _, last = run_batch(model, tok, sents, layers=[])
                clean = score_last(model, logits, last, gap_ids, obj_ids)
                batches.append((sents, mask, gap_ids, obj_ids, clean))
            data[a][cond] = batches
    return data


@torch.no_grad()
def main():
    model, tok = load_model()
    cands = json.loads((RESULTS / "stage2_candidates.json").read_text(encoding="utf-8"))
    types = json.loads((RESULTS / "stage3_types.json").read_text(encoding="utf-8"))
    arrays = np.load(RESULTS / "stage2_arrays.npz")
    data = prepare(model, tok)
    rng = np.random.default_rng(0)
    results = {}
    for L, cs in cands.items():
        if not cs:
            continue
        sae = JumpReLUSAE(int(L))
        L_ = int(L)
        # fg 평균 활성화 (단계2, filler 뒤 3위치, 유무정 평균): 증폭 크기 기준
        fg_act = (arrays["mean_act_animate"][0, L_] + arrays["mean_act_inanimate"][0, L_]).mean(0) / 2
        tmap = {t["feature"]: t for t in types.get(L, [])}
        results[L] = []
        for c in cs:
            f = c["feature"]
            r = dict(feature=f, type=tmap.get(f, {}).get("type"),
                     dependency_off=tmap.get(f, {}).get("dependency_off"),
                     sign=tmap.get(f, {}).get("sign"), fg_mean_act=float(fg_act[f]),
                     **evaluate(model, tok, sae, f, data, float(fg_act[f])))
            results[L].append(r)
        # 무작위 기준선: 밀도 조건 통과 & fg 에서 활성인 feature
        pool = np.where((arrays["density"][L_] <= 0.10) & (fg_act > 0))[0]
        pool = np.setdiff1d(pool, [c["feature"] for c in cs])
        rand = []
        for f in rng.choice(pool, size=min(N_RANDOM, len(pool)), replace=False):
            rand.append(dict(feature=int(f), fg_mean_act=float(fg_act[f]),
                             **evaluate(model, tok, sae, int(f), data, float(fg_act[f]))))
        results[L + "_random"] = rand
        print(f"L{L}: " + " | ".join(f"{r['feature']} abl={r['ablate']:+.2f} amp1={r.get('amplify_x1', 0):+.2f}"
                                     for r in results[L]), flush=True)
        print(f"   random: " + " | ".join(f"abl={r['ablate']:+.2f} amp1={r.get('amplify_x1', 0):+.2f}" for r in rand),
              flush=True)
        del sae
        torch.cuda.empty_cache()
    save_json(results, "stage4_interventions.json")
    plot(results)


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = sorted([k for k in results if not k.endswith("_random")], key=int)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharex=True)
    for ax, key, title in [(axes[0], "ablate", "Ablate in filler-gap sentences: Δscore(fg)"),
                           (axes[1], "amplify_x1", "Amplify (+1× fg act) in that-sentences: Δscore(base)")]:
        for L in layers:
            ys = [r.get(key, np.nan) for r in results[L]]
            ax.scatter([int(L)] * len(ys), ys, c="C0", s=14, label="candidate" if L == layers[0] else None)
            yr = [r.get(key, np.nan) for r in results[L + "_random"]]
            ax.scatter([int(L) + 0.3] * len(yr), yr, c="gray", s=10, marker="x",
                       label="random feature" if L == layers[0] else None)
        ax.axhline(0, color="k", lw=0.5)
        ax.set(title=title, xlabel="layer")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "stage4_interventions.png", dpi=130)


if __name__ == "__main__":
    main()
