"""단계4c 그림: 개입 전/후 1순위 단어 범주 비율 (누적 막대)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"  # torch 를 불러오지 않으려고 common 대신 직접 지정

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

COLORS = {"gap": "#2a78d6", "object": "#eb6834", "other": "#d6d5cf"}
LABELS = {"gap": "gap (after, before, in, on, .)", "object": "목적어 (him, it, the ...)", "other": "기타"}
TEXT, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"

s = json.loads((RESULTS / "stage4c_top_token.json").read_text(encoding="utf-8"))["summary"]
CONDS = [("animate", "base|amplify", "x4.0", "유정 that\n+ 증폭×4"),
         ("inanimate", "base|amplify", "x4.0", "무정 that\n+ 증폭×4"),
         ("animate", "fg|ablate", None, "유정 who\n+ 꺼보기"),
         ("inanimate", "fg|ablate", None, "무정 what\n+ 꺼보기")]
GROUPS = [("output", "output 노드 (50개)"), ("dep_tracers", "의존상태 tracer (10개)")]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, facecolor=SURFACE)
W, GAP_PAIR = 0.38, 0.06
for ax, (grp, title) in zip(axes, GROUPS):
    ax.set_facecolor(SURFACE)
    for i, (a, mode, k, lab) in enumerate(CONDS):
        key = f"{a}|{mode}|{grp}" + (f"|{k}" if k else "")
        r = s[key]
        for j, when in enumerate(["before", "after"]):
            x = i + (j - 0.5) * (W + GAP_PAIR)
            bottom = 0.0
            for cat in ["gap", "object", "other"]:
                v = r[when][cat]
                if v > 0:
                    ax.bar(x, v, W, bottom=bottom, color=COLORS[cat], edgecolor=SURFACE, linewidth=2)
                    if v >= 0.08 and cat != "other":
                        ax.text(x, bottom + v / 2, f"{v:.0%}", ha="center", va="center",
                                fontsize=9, color="white", fontweight="bold")
                bottom += v
            ax.text(x, -0.045, "전" if when == "before" else "후", ha="center", va="top", fontsize=9, color=MUTED)
        ax.text(i, 1.03, f"1순위 변경 {r['top1_changed']:.0%}", ha="center", va="bottom", fontsize=10,
                color=TEXT, fontweight="bold" if r["top1_changed"] >= 0.5 else "normal")
    ax.set_xticks(range(len(CONDS)), [c[3] for c in CONDS], fontsize=10, color=TEXT)
    ax.tick_params(axis="x", length=0, pad=30)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"], color=MUTED)
    ax.set_title(title, fontsize=13, color=TEXT, pad=10)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color="#ebeae6", linewidth=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("동사 다음 1순위 단어의 범주 비율", color=MUTED)
fig.legend(handles=[Patch(color=COLORS[c], label=LABELS[c]) for c in ["gap", "object", "other"]],
           loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=10)
fig.suptitle("개입 전후 다음 단어 1순위 예측의 변화 (각 200쌍)", y=1.09, fontsize=14, color=TEXT)
fig.tight_layout()
fig.savefig(RESULTS / "stage4c_top_token.png", dpi=180, bbox_inches="tight", facecolor=SURFACE)
print("saved")
