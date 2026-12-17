"""예시 문장 하나에서 의존상태 tracer 의 토큰별 활성값."""
import json
import os
import sys

import numpy as np
import torch

from common import RESULTS, load_model, run_batch, save_json
from stage4b_joint import SlicedSAE

SENTS = {
    "filler-gap": "She knows who the client replaced yesterday .",
    "that": "She knows that the client replaced him yesterday .",
}
if len(sys.argv) >= 3:
    SENTS = {"filler-gap": sys.argv[1], "that": sys.argv[2]}
SUFFIX = f"_{sys.argv[3]}" if len(sys.argv) >= 4 else ""


@torch.no_grad()
def main():
    model, tok = load_model()
    types = json.loads((RESULTS / "stage3_types.json").read_text(encoding="utf-8"))
    if os.environ.get("FEATURES"):  # 예: FEATURES="16:9616,18:2471"
        tracers = [tuple(int(x) for x in s.split(":")) for s in os.environ["FEATURES"].split(",")]
    else:
        tracers = [(int(L), r["feature"]) for L, rs in types.items() for r in rs
                   if r["type"] == "tracer" and r["dependency_off"] and r["sign"] == "fg>base"]
    tracers.sort()
    saes = {L: SlicedSAE(L, [f for l, f in tracers if l == L]) for L in sorted({l for l, _ in tracers})}
    out = {}
    for name, s in SENTS.items():
        _, resid, _ = run_batch(model, tok, [s], layers=list(saes))
        ids = tok(s)["input_ids"]
        toks = [tok.decode([t]) for t in ids][1:]  # BOS 제외
        acts = []
        for L, f in tracers:
            sae = saes[L]
            i = sae.idx[f]
            pre = resid[L][0, 1:].float() @ sae.W_enc[:, i] + sae.b_enc[i]
            acts.append((pre * (pre > sae.threshold[i])).cpu().numpy())
        out[name] = dict(tokens=toks, acts=np.array(acts))
    save_json({k: dict(tokens=v["tokens"], acts={f"L{L}#{f}": a.round(2).tolist() for (L, f), a in zip(tracers, v["acts"])})
               for k, v in out.items()}, f"example_tracer{SUFFIX}.json")
    for name, v in out.items():
        print(f"== {name}: {SENTS[name]}")
        print(" " * 12 + "".join(f"{t:>11s}" for t in v["tokens"]))
        for (L, f), a in zip(tracers, v["acts"]):
            print(f"{f'L{L}#{f}':12s}" + "".join(f"{x:11.1f}" for x in a))
    plot(out, tracers)


def plot(out, tracers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vmax = max(v["acts"].max() for v in out.values())
    fig, axes = plt.subplots(1, 2, figsize=(max(15, 1.1 * sum(len(v["tokens"]) for v in out.values())), 4.6), gridspec_kw=dict(width_ratios=[len(v["tokens"]) for v in out.values()]))
    for ax, (name, v) in zip(axes, out.items()):
        # 행마다 해당 feature 의 filler-gap 문장 최대값으로 정규화해서 패턴 비교
        norm = np.array([out["filler-gap"]["acts"][k].max() for k in range(len(tracers))])[:, None]
        im = ax.imshow(v["acts"] / np.maximum(norm, 1e-6), cmap="Reds", vmin=0, vmax=1, aspect="auto")
        for r in range(v["acts"].shape[0]):
            for c in range(v["acts"].shape[1]):
                x = v["acts"][r, c]
                if x > 0.05:
                    ax.text(c, r, f"{x:.1f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(v["tokens"])), v["tokens"], rotation=60)
        ax.set_yticks(range(len(tracers)), [f"L{L} #{f}" for L, f in tracers])
        ax.set_title(f"{name}: \"{''.join(v['tokens']).strip()}\"")
    fig.colorbar(im, ax=axes, shrink=0.8, label="activation / max in filler-gap sentence")
    fig.savefig(RESULTS / f"example_tracer{SUFFIX}.png", dpi=140, bbox_inches="tight")


if __name__ == "__main__":
    main()
