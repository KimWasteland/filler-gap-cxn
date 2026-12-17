"""발표용 추가 그림 3장 (torch 불필요).

  stage4b_joint.png      묶음 개입: 후보 노드 묶음 vs 같은 층, 같은 개수 무작위 묶음
  stage5_head_scatter.png 208개 head: attn(verb, filler) 차이 vs patching 효과
  depth_summary.png      층별 요약: 행동(Δ) / 노드 유형 수 / head patching 효과
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "xtick.color": "#5f5e5a", "ytick.color": "#5f5e5a",
                     "axes.labelcolor": "#3d3d3a", "font.size": 11})
BLUE, ORANGE, GRAY, INK, GRID = "#2a78d6", "#eb6834", "#c9c8c2", "#3d3d3a", "#ebeae6"


def joint():
    d = json.loads((RESULTS / "stage4b_joint.json").read_text(encoding="utf-8"))
    groups = [("dep_tracers", "tracer 10개"), ("output", "output 50개"), ("all_fg", "fg>base 전체 181개")]
    metrics = [("ablate", "꺼보기 (fg 문장)"), ("amplify_x1", "증폭 k=1 (that 문장)"), ("amplify_x4", "증폭 k=4 (that 문장)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    y = np.arange(len(groups))
    for ax, (m, title) in zip(axes, metrics):
        cand = [d[g][m] for g, _ in groups]
        rand = [d[f"random_like_{g}"][m] for g, _ in groups]
        ax.barh(y - 0.19, cand, 0.36, color=BLUE, label="후보 노드 묶음")
        ax.barh(y + 0.19, rand, 0.36, color=GRAY, label="무작위 묶음 (같은 층, 개수)")
        for yi, v in zip(y, cand):
            ax.text(v + (0.12 if v >= 0 else -0.12), yi - 0.19, f"{v:+.2f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=10, color=INK)
        ax.axvline(0, color="#8a8984", lw=0.8)
        ax.set_yticks(y, [n for _, n in groups])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=12, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        lo, hi = min(cand + rand + [0]), max(cand + rand + [0])
        pad = (hi - lo) * 0.25 + 0.3
        ax.set_xlim(lo - (pad if lo < 0 else 0.3), hi + (pad if hi > 0 else 0.3))
        ax.set_xlabel("score 변화 (개입 후 - 개입 전)")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle("여러 노드를 한꺼번에 조작했을 때 score 변화 (200쌍 평균)", fontsize=13, color=INK, y=1.06)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS / "stage4b_joint.png", dpi=160, bbox_inches="tight")


def heads():
    z = np.load(RESULTS / "stage5_attention.npz")
    att = (z["att_animate"] + z["att_inanimate"]) / 2          # (cond fg/base, pos the/np1/verb, L, h)
    eff = (z["eff_animate"] + z["eff_inanimate"]) / 2          # (L, h)
    diff = att[0, 2] - att[1, 2]
    x, yv = diff.ravel(), eff.ravel()
    r = np.corrcoef(x, yv)[0, 1]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.scatter(x, yv, s=26, color=GRAY, edgecolor="white", lw=0.6, zorder=2)
    top = np.argsort(yv)[:4]
    ax.scatter(x[top], yv[top], s=60, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    for i in top:
        L, h = divmod(i, 8)
        off = {(15, 4): (-10, 6), (4, 3): (8, -14)}.get((L, h), (8, -2))
        ax.annotate(f"L{L}H{h}", (x[i], yv[i]), xytext=off, textcoords="offset points", fontsize=11, color=INK,
                    ha="right" if off[0] < 0 else "left")
    ax.axhline(0, color="#8a8984", lw=0.8)
    ax.axvline(0, color="#8a8984", lw=0.8)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("attn(verb, filler) 차이 (fg - base)")
    ax.set_ylabel("patching 효과 (score 변화, 음수 = gap 예측에 기여)")
    ax.set_title(f"head 208개: who를 더 볼수록 gap 예측에 더 기여 (r = {r:.2f})", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "stage5_head_scatter.png", dpi=160, bbox_inches="tight")


def depth():
    s1 = json.loads((RESULTS / "stage1_summary.json").read_text(encoding="utf-8"))
    types = json.loads((RESULTS / "stage3_types.json").read_text(encoding="utf-8"))
    z = np.load(RESULTS / "stage5_attention.npz")
    eff = (z["eff_animate"] + z["eff_inanimate"]) / 2
    Ls = np.arange(26)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1, 1]))

    ax = axes[0]
    for a, c, n in [("animate", BLUE, "유정"), ("inanimate", ORANGE, "무정")]:
        ax.plot(Ls, [s1[a][str(L)]["mean_delta"] for L in Ls], color=c, lw=2, marker="o", ms=4, label=n)
    ax.axhline(0, color="#8a8984", lw=0.8)
    ax.set_ylabel("Δ (logit lens)")
    ax.set_title("① 행동: 몇 층부터 fg 문장에서 gap을 더 예측하나", loc="left", fontsize=12, color=INK)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    cnt = {t: np.zeros(26) for t in ["tracer", "output"]}
    for L, rs in types.items():
        for r in rs:
            if r["sign"] == "fg>base" and r["type"] in cnt:
                cnt[r["type"]][int(L)] += 1
    ax.bar(Ls - 0.2, cnt["tracer"], 0.38, color=BLUE, label="tracer (fg>base)")
    ax.bar(Ls + 0.2, cnt["output"], 0.38, color=ORANGE, label="output (fg>base)")
    ax.set_ylabel("노드 수")
    ax.set_title("② 노드: tracer는 층 전반에 드문드문, output은 거의 모든 층에 있고 20층 이후 가장 많음", loc="left", fontsize=12, color=INK)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[2]
    best = eff.min(1)
    ax.bar(Ls, best, 0.6, color=[BLUE if v < -0.5 else GRAY for v in best])
    for L in np.where(best < -0.5)[0]:
        ax.text(L, best[L] - 0.04, f"L{L}H{eff[L].argmin()}", ha="center", va="top", fontsize=10, color=INK)
    ax.axhline(0, color="#8a8984", lw=0.8)
    ax.set_ylim(best.min() - 0.25, 0.15)
    ax.set_ylabel("가장 큰 patching 효과")
    ax.set_title("③ head: 층마다 가장 기여하는 head 하나의 patching 효과", loc="left", fontsize=12, color=INK)
    ax.set_xticks(Ls)
    ax.set_xlabel("layer")
    for a in axes:
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RESULTS / "depth_summary.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    joint()
    heads()
    depth()
    print("saved")
