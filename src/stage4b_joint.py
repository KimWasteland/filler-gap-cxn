"""단계4 보충: feature 묶음을 동시에 꺼보기/증폭하기.

묶음
  dep_tracers : 단계3 tracer & fg>base & gap 뒤 꺼짐
  output      : 단계3 output & fg>base
  all_fg      : fg>base 인 후보 전체
  random      : 같은 층들에서 같은 개수의 무작위 feature (밀도, fg 활성 조건)
"""
import json

import numpy as np
import torch

from common import RESULTS, JumpReLUSAE, load_model, run_batch, save_json
from stage4_steer import prepare, score_last


class SlicedSAE:
    """Only the encoder/decoder columns of the needed features (full 26-layer SAEs don't fit in 12GB)."""

    def __init__(self, layer, feats):
        sae = JumpReLUSAE(layer)
        self.idx = {f: i for i, f in enumerate(feats)}
        t = torch.tensor(feats, device=sae.W_enc.device)
        self.W_enc, self.b_enc = sae.W_enc[:, t].clone(), sae.b_enc[t].clone()
        self.threshold, self.W_dec = sae.threshold[t].clone(), sae.W_dec[t].clone()
        del sae
        torch.cuda.empty_cache()


def multi_hook(sae, feats, mask, mode, amounts):
    ix = [sae.idx[f] for f in feats]
    W, b, thr, D = sae.W_enc[:, ix], sae.b_enc[ix], sae.threshold[ix], sae.W_dec[ix]
    amt = torch.tensor(amounts, device=W.device)

    def fn(h):
        pre = h.float() @ W + b
        a = pre * (pre > thr)
        target = torch.zeros_like(a) if mode == "ablate" else a + amt
        return (h.float() + ((target - a) * mask[..., None]) @ D).to(h.dtype)
    return fn


@torch.no_grad()
def evaluate_set(model, tok, saes, groups, data, fg_act, k=1.0):
    out = {}
    for mode, cond in [("ablate", "fg"), ("amplify", "base")]:
        deltas = []
        for a, d in data.items():
            for sents, mask, gap_ids, obj_ids, clean in d[cond]:
                hooks = {L: multi_hook(saes[L], fs, mask, mode, [k * fg_act[L][f] for f in fs])
                         for L, fs in groups.items()}
                logits, _, last = run_batch(model, tok, sents, layers=[], hooks=hooks)
                deltas.append((score_last(model, logits, last, gap_ids, obj_ids) - clean).cpu())
        out[mode if mode == "ablate" else f"amplify_x{k:g}"] = float(torch.cat(deltas).mean())
    return out


@torch.no_grad()
def main():
    model, tok = load_model()
    types = json.loads((RESULTS / "stage3_types.json").read_text(encoding="utf-8"))
    arrays = np.load(RESULTS / "stage2_arrays.npz")
    data = prepare(model, tok)
    fg_act = {int(L): (arrays["mean_act_animate"][0, int(L)] + arrays["mean_act_inanimate"][0, int(L)]).mean(0) / 2
              for L in types}

    def pick(pred):
        g = {}
        for L, rs in types.items():
            fs = [r["feature"] for r in rs if pred(r)]
            if fs:
                g[int(L)] = fs
        return g

    sets = {
        "dep_tracers": pick(lambda r: r["type"] == "tracer" and r["dependency_off"] and r["sign"] == "fg>base"),
        "output": pick(lambda r: r["type"] == "output" and r["sign"] == "fg>base"),
        "all_fg": pick(lambda r: r["sign"] == "fg>base"),
    }
    rng = np.random.default_rng(0)
    for name in list(sets):
        rand = {}
        for L, fs in sets[name].items():
            pool = np.where((arrays["density"][L] <= 0.10) & (fg_act[L] > 0))[0]
            pool = np.setdiff1d(pool, [r["feature"] for r in types[str(L)]])
            rand[L] = [int(f) for f in rng.choice(pool, size=len(fs), replace=False)]
        sets[f"random_like_{name}"] = rand

    layers = sorted({L for g in sets.values() for L in g})
    saes = {L: SlicedSAE(L, sorted({f for g in sets.values() for f in g.get(L, [])})) for L in layers}
    results = {}
    for name, g in sets.items():
        sub = {L: saes[L] for L in g}
        r = dict(n_features=sum(len(v) for v in g.values()), layers=sorted(g),
                 **evaluate_set(model, tok, sub, g, data, fg_act, 1.0),
                 **{k: v for k, v in evaluate_set(model, tok, sub, g, data, fg_act, 4.0).items() if k != "ablate"})
        results[name] = r
        print(name, r, flush=True)
    save_json(results, "stage4b_joint.json")


if __name__ == "__main__":
    main()
