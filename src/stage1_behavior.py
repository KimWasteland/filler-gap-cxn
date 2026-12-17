"""단계1: 행동 확인.

score(문장) = log Σp(갭그룹) - log Σp(목적어그룹) at the last token (verb).
변화량 = score(fg) - score(base). 정확도 = 변화량 > 0 비율.
층별 결과는 logit lens (final norm + unembed) 로 계산; 25층 = 실제 출력.
"""
import numpy as np
import pandas as pd
import torch

from common import (N_LAYERS, RESULTS, group_score, group_token_ids, label_groups, load_model,
                    logit_lens_logprobs, make_pairs, run_batch, save_json, softcap_logits)

BATCH = 48


@torch.no_grad()
def main():
    model, tok = load_model()
    rows, summary = [], {}
    for animacy in ["animate", "inanimate"]:
        pairs = make_pairs(animacy)  # 전체 조합
        g = label_groups(animacy)
        gap_ids, obj_ids = group_token_ids(tok, g["gap"]), group_token_ids(tok, g["object"])
        print(animacy, len(pairs), "pairs | gap", g["gap"], "| object", g["object"], flush=True)
        for i in range(0, len(pairs), BATCH):
            chunk = pairs[i:i + BATCH]
            scores = {}
            for cond in ["fg", "base"]:
                sents = [getattr(p, cond) for p in chunk]
                logits, resid, last = run_batch(model, tok, sents)
                ar = torch.arange(len(sents), device=last.device)
                per_layer = []
                for L in range(N_LAYERS):
                    lp = logit_lens_logprobs(model, resid[L][ar, last])
                    per_layer.append(group_score(lp, gap_ids, obj_ids))
                out_lp = torch.log_softmax(logits[ar, last].float(), -1)  # HF logits already softcapped
                per_layer.append(group_score(out_lp, gap_ids, obj_ids))  # index 26 = model output
                scores[cond] = torch.stack(per_layer, 1).cpu().numpy()
            for j, p in enumerate(chunk):
                for L in range(N_LAYERS + 1):
                    rows.append(dict(animacy=animacy, prefix=p.prefix, np1=p.np1, verb=p.verb,
                                     layer=L if L < N_LAYERS else "output",
                                     score_fg=scores["fg"][j, L], score_base=scores["base"][j, L]))
    df = pd.DataFrame(rows)
    df["delta"] = df.score_fg - df.score_base
    df.to_csv(RESULTS / "stage1_scores.csv", index=False)

    for (animacy, layer), d in df.groupby(["animacy", "layer"], sort=False):
        summary.setdefault(animacy, {})[str(layer)] = dict(
            accuracy=float((d.delta > 0).mean()), mean_delta=float(d.delta.mean()),
            sd_delta=float(d.delta.std()), mean_score_fg=float(d.score_fg.mean()),
            mean_score_base=float(d.score_base.mean()), n=int(len(d)))
    save_json(summary, "stage1_summary.json")
    for a in summary:
        o = summary[a]["output"]
        print(f"[{a}] output: acc={o['accuracy']:.3f} mean Δ={o['mean_delta']:.3f} "
              f"(fg {o['mean_score_fg']:.2f} / base {o['mean_score_base']:.2f})")
        # sanity: logit lens at layer 25 must equal the model output
        print("  lens25 vs output Δ:", summary[a]["25"]["mean_delta"], o["mean_delta"])
    plot(df)


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    lay = df[df.layer != "output"].copy()
    lay["layer"] = lay.layer.astype(int)
    for a, d in lay.groupby("animacy"):
        s = d.groupby("layer").delta.agg(["mean", lambda x: (x > 0).mean()])
        axes[0].plot(s.index, s.iloc[:, 1], marker="o", label=a)
        axes[1].plot(s.index, s.iloc[:, 0], marker="o", label=a)
    axes[0].set(title="Accuracy (Δ>0) by layer (logit lens)", xlabel="layer", ylim=(0, 1.02))
    axes[0].axhline(0.5, color="gray", ls=":")
    axes[1].set(title="Mean Δ by layer (logit lens)", xlabel="layer")
    axes[1].axhline(0, color="gray", ls=":")
    out = df[df.layer == "output"]
    for a, d in out.groupby("animacy"):
        axes[2].hist(d.delta, bins=50, alpha=0.6, label=a)
    axes[2].axvline(0, color="k", ls=":")
    axes[2].set(title="Δ distribution (model output)", xlabel="Δ = score(fg) - score(base)")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "stage1_behavior.png", dpi=130)


if __name__ == "__main__":
    main()
