"""단계4 보충: 증폭/꺼보기로 다음 단어 1순위 예측이 실제로 바뀌는가.

that 문장 + 증폭, filler 문장 + 꺼보기 에 대해
  - 1순위 토큰이 갭그룹/목적어그룹/기타 중 무엇인지 비율 (개입 전 / 후)
  - 1순위 토큰이 바뀐 비율
  - 예시 문장의 top-5 (개입 전/후)
"""
import json

import numpy as np
import torch

from common import RESULTS, group_token_ids, label_groups, load_model, make_pairs, role_positions, run_batch, save_json
from stage4b_joint import SlicedSAE, multi_hook

N_PAIRS = 200
BATCH = 50
KS = [1.0, 4.0]


def category(t, gap, obj):
    return "gap" if t in gap else "object" if t in obj else "other"


@torch.no_grad()
def main():
    model, tok = load_model()
    types = json.loads((RESULTS / "stage3_types.json").read_text(encoding="utf-8"))
    arrays = np.load(RESULTS / "stage2_arrays.npz")
    fg_act = {int(L): (arrays["mean_act_animate"][0, int(L)] + arrays["mean_act_inanimate"][0, int(L)]).mean(0) / 2
              for L in types}

    def pick(pred):
        return {int(L): [r["feature"] for r in rs if pred(r)] for L, rs in types.items()
                if any(pred(r) for r in rs)}
    sets = {
        "dep_tracers": pick(lambda r: r["type"] == "tracer" and r["dependency_off"] and r["sign"] == "fg>base"),
        "output": pick(lambda r: r["type"] == "output" and r["sign"] == "fg>base"),
    }
    saes = {L: SlicedSAE(L, sorted({f for g in sets.values() for f in g.get(L, [])}))
            for L in sorted({L for g in sets.values() for L in g})}

    results, examples = {}, {}
    for a in ["animate", "inanimate"]:
        g = label_groups(a)
        gap, obj = set(group_token_ids(tok, g["gap"])), set(group_token_ids(tok, g["object"]))
        pairs = make_pairs(a, N_PAIRS, seed=3)
        for cond, filler, mode in [("base", "that", "amplify"), ("fg", "who" if a == "animate" else "what", "ablate")]:
            for name, grp in sets.items():
                for k in (KS if mode == "amplify" else [None]):
                    cnt = {"before": {"gap": 0, "object": 0, "other": 0}, "after": {"gap": 0, "object": 0, "other": 0}}
                    changed = 0
                    for i in range(0, len(pairs), BATCH):
                        chunk = pairs[i:i + BATCH]
                        sents = [getattr(p, cond) for p in chunk]
                        fpos = [role_positions(tok, s, p.prefix, filler, p.np1, p.verb)["filler"]
                                for s, p in zip(sents, chunk)]
                        T = max(len(tok(s)["input_ids"]) for s in sents)
                        mask = (torch.arange(T)[None] > torch.tensor(fpos)[:, None]).float().to(model.device)
                        lg0, _, last = run_batch(model, tok, sents, layers=[])
                        hooks = {L: multi_hook(saes[L], fs, mask, mode, [(k or 0) * fg_act[L][f] for f in fs])
                                 for L, fs in grp.items()}
                        lg1, _, _ = run_batch(model, tok, sents, layers=[], hooks=hooks)
                        ar = torch.arange(len(sents), device=last.device)
                        p0, p1 = lg0[ar, last].float().softmax(-1), lg1[ar, last].float().softmax(-1)
                        t0, t1 = p0.argmax(-1).tolist(), p1.argmax(-1).tolist()
                        for x, y in zip(t0, t1):
                            cnt["before"][category(x, gap, obj)] += 1
                            cnt["after"][category(y, gap, obj)] += 1
                            changed += x != y
                        if i == 0:
                            key = f"{a}|{cond}|{mode}|{name}|x{k}"
                            examples[key] = []
                            for j in range(3):
                                fmt = lambda p: [(tok.decode([t]), round(float(p[j, t]), 3)) for t in p[j].topk(5).indices.tolist()]
                                examples[key].append(dict(sentence=sents[j], before=fmt(p0), after=fmt(p1)))
                    n = len(pairs)
                    key = f"{a}|{cond}|{mode}|{name}|x{k}" if k else f"{a}|{cond}|{mode}|{name}"
                    results[key] = dict(top1_changed=changed / n,
                                        before={c: v / n for c, v in cnt["before"].items()},
                                        after={c: v / n for c, v in cnt["after"].items()})
                    r = results[key]
                    print(f"{key:45s} changed={r['top1_changed']:.2f} | before gap/obj/other="
                          f"{r['before']['gap']:.2f}/{r['before']['object']:.2f}/{r['before']['other']:.2f}"
                          f" -> after {r['after']['gap']:.2f}/{r['after']['object']:.2f}/{r['after']['other']:.2f}",
                          flush=True)
    save_json(dict(summary=results, examples=examples), "stage4c_top_token.json")


if __name__ == "__main__":
    main()
