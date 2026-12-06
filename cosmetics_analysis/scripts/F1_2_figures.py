
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

OUT = Path.home() / "stock_project/cosmetics_analysis"
FIG = OUT / "figures"

FIG.mkdir(exist_ok=True)

# 한글 폰트
available = {f.name for f in fm.fontManager.ttflist}

for font in [
    "NanumGothic",
    "Noto Sans CJK KR",
    "Noto Sans KR",
    "Malgun Gothic"
]:
    if font in available:
        plt.rcParams["font.family"] = font
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

df = pd.read_csv(
    OUT / "results/F1_2_stock_margin_change.csv",
    dtype={"code": str}
)

sens = pd.read_csv(
    OUT / "results/F1_2_sensitivity.csv"
)

Y = "cumulative_return_pct"
CUTOFF = 4.46

order = [
    "고영업이익률·개선",
    "저영업이익률·개선",
    "고영업이익률·비개선",
    "저영업이익률·비개선"
]

short = [
    "고·개선",
    "저·개선",
    "고·비개선",
    "저·비개선"
]

colors = [
    "#27966C",
    "#D5A13B",
    "#648BD5",
    "#C95C5C"
]

def save(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIG / name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("저장 완료:", name)


# ======================================
# Figure 1. 초기 수준과 변화량 비교
# ======================================

fig, axes = plt.subplots(
    1, 2, figsize=(16, 7)
)

for ax, x, title in zip(
    axes,
    ["initial_margin", "margin_change"],
    ["초기 영업이익률", "영업이익률 변화량"]
):

    for group, color in zip(order, colors):

        sample = df[df["group"] == group]

        ax.scatter(
            sample[x],
            sample[Y],
            color=color,
            alpha=0.8,
            s=50,
            label=group
        )

    p = df[x].corr(df[Y])

    s = df[x].corr(
        df[Y], method="spearman"
    )

    ax.set_xscale(
        "symlog", linthresh=30
    )

    ax.axhline(
        0, color="gray", linestyle="--"
    )

    ax.axvline(
        CUTOFF if x == "initial_margin" else 0,
        color="gray",
        linestyle=":"
    )

    ax.set_xlabel(
        title
        + (" (%)" if x == "initial_margin" else " (%p)")
        + " — 대칭 로그 축"
    )

    ax.set_ylabel("누적수익률 (%)")

    ax.set_title(
        f"{title}\n"
        f"Pearson={p:.4f}, Spearman={s:.4f}"
    )

    ax.grid(alpha=0.15)

axes[0].legend(fontsize=9)

fig.suptitle(
    "초기 영업이익률과 영업이익률 개선 정도의 비교",
    fontsize=16
)

save(fig, "F1_2_01_correlation_scatter.png")


# ======================================
# Figure 2. 네 집단별 수익률 분포
# ======================================

fig, ax = plt.subplots(figsize=(12, 8))

values = [
    df.loc[df["group"] == g, Y]
    for g in order
]

bp = ax.boxplot(
    values,
    tick_labels=[
        f"{s}\n({len(v)}개)"
        for s, v in zip(short, values)
    ],
    patch_artist=True,
    showmeans=True,
    showfliers=False,
    meanprops={
        "marker": "D",
        "markerfacecolor": "black",
        "markeredgecolor": "black"
    }
)

rng = np.random.default_rng(42)

for i, (patch, v, c) in enumerate(
    zip(bp["boxes"], values, colors), 1
):

    patch.set_facecolor(c)
    patch.set_alpha(0.35)

    ax.scatter(
        rng.normal(i, 0.06, len(v)),
        v,
        color=c,
        s=45,
        alpha=0.8
    )

ax.axhline(
    0, color="gray", linestyle="--"
)

ax.set_ylabel("누적수익률 (%)")

ax.set_title(
    "초기 수익성과 개선 여부에 따른 누적수익률 분포"
)

ax.text(
    0.02, 0.97,
    "검은 마름모: 평균\n상자 내부 선: 중앙값",
    transform=ax.transAxes,
    va="top"
)

ax.grid(axis="y", alpha=0.2)

save(fig, "F1_2_02_group_boxplot.png")


# ======================================
# Figure 3. 4분면별 실제 성과
# ======================================

fig, ax = plt.subplots(figsize=(12, 9))

ax.set_xlim(0, 2)
ax.set_ylim(0, 2)

positions = {
    order[0]: (1, 1),
    order[1]: (0, 1),
    order[2]: (1, 0),
    order[3]: (0, 0)
}

for group, color in zip(order, colors):

    x, y = positions[group]

    sample = df[df["group"] == group]

    ax.add_patch(
        plt.Rectangle(
            (x, y), 1, 1,
            color=color,
            alpha=0.15
        )
    )

    text = (
        f"{group}\n\n"
        f"종목 수: {len(sample)}개\n"
        f"평균 수익률: {sample[Y].mean():+.2f}%\n"
        f"중앙값 수익률: {sample[Y].median():+.2f}%\n"
        f"양의 수익률 비율: {(sample[Y]>0).mean()*100:.2f}%"
    )

    ax.text(
        x + 0.5,
        y + 0.5,
        text,
        ha="center",
        va="center",
        fontsize=14,
        linespacing=1.6
    )

ax.axvline(1, color="black")
ax.axhline(1, color="black")

ax.set_xticks([0.5, 1.5])
ax.set_xticklabels([
    "저영업이익률 (<4.46%)",
    "고영업이익률 (≥4.46%)"
])

ax.set_yticks([0.5, 1.5])
ax.set_yticklabels([
    "비개선 (≤0%p)",
    "개선 (>0%p)"
])

ax.set_xlabel("초기 영업이익률")
ax.set_ylabel("영업이익률 변화량")

ax.set_title(
    "초기 수익성과 개선 여부에 따른 4분면 분류",
    fontsize=17
)

save(fig, "F1_2_03_quadrant.png")


# ======================================
# Figure 4. 주요 종목 영업이익률 변화
# ======================================

targets = [
    "제닉",
    "에이피알",
    "한국콜마",
    "씨앤씨인터내셔널",
    "컬러레이"
]

sample = (
    df[df["name"].isin(targets)]
    .set_index("name")
    .reindex(targets)
    .dropna(subset=["initial_margin", "final_margin"])
    .reset_index()
)

fig, ax = plt.subplots(figsize=(12, 7))

for i, r in sample.iterrows():

    color = (
        "#27966C"
        if r["margin_change"] > 0
        else "#C95C5C"
    )

    ax.plot(
        [r["initial_margin"], r["final_margin"]],
        [i, i],
        color=color,
        linewidth=3
    )

    ax.scatter(
        r["initial_margin"], i,
        color="gray",
        s=80,
        zorder=3
    )

    ax.scatter(
        r["final_margin"], i,
        color=color,
        s=80,
        zorder=3
    )

    ax.annotate(
        f'{r["initial_margin"]:.2f}%',
        (r["initial_margin"], i),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center"
    )

    ax.annotate(
        f'{r["final_margin"]:.2f}%',
        (r["final_margin"], i),
        xytext=(0, -18),
        textcoords="offset points",
        ha="center"
    )

    ax.text(
        34, i,
        f'수익률 {r[Y]:+.2f}%',
        va="center",
        fontsize=11
    )

ax.set_yticks(range(len(sample)))

ax.set_yticklabels([
    f'{r["name"]} ({r["initial_year"]}→{r["final_year"]})'
    for _, r in sample.iterrows()
])

ax.set_xlim(-22, 55)
ax.set_ylim(-0.6, len(sample)-0.4)
ax.invert_yaxis()

ax.axvline(
    0, color="gray", linestyle="--"
)

ax.set_xlabel("영업이익률 (%)")

ax.set_title(
    "F1-1 주요 종목의 영업이익률 변화\n"
    "회색 점: 초기 / 색상 점: 최종"
)

ax.grid(axis="x", alpha=0.2)

save(fig, "F1_2_04_stock_margin_changes.png")


# ======================================
# Figure 5. 제닉 제외 전후 비교
# ======================================

fig, axes = plt.subplots(
    1, 2, figsize=(13, 6),
    sharey=True
)

for ax, label in zip(
    axes, ["전체 표본", "제닉 제외"]
):

    r = sens[sens["sample"] == label].iloc[0]

    x = np.arange(2)

    a = [
        r["low_improved_mean"],
        r["low_improved_median"]
    ]

    b = [
        r["high_not_improved_mean"],
        r["high_not_improved_median"]
    ]

    bars1 = ax.bar(
        x-0.18, a,
        width=0.34,
        color="#D5A13B",
        label="저·개선"
    )

    bars2 = ax.bar(
        x+0.18, b,
        width=0.34,
        color="#648BD5",
        label="고·비개선"
    )

    ax.bar_label(
        bars1, fmt="%.2f%%", padding=3
    )

    ax.bar_label(
        bars2, fmt="%.2f%%", padding=3
    )

    ax.axhline(
        0, color="gray", linestyle="--"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(["평균", "중앙값"])

    ax.set_ylim(-45, 15)

    ax.set_title(
        "제닉 포함" if label == "전체 표본"
        else "제닉 제외"
    )

    ax.grid(axis="y", alpha=0.15)

axes[0].set_ylabel("누적수익률 (%)")
axes[0].legend()

fig.suptitle(
    "제닉 제외에 따른 집단 간 수익률 비교 변화",
    fontsize=16
)

save(fig, "F1_2_05_jenic_sensitivity.png")


# ======================================
# Figure 6. 상관계수 민감도 분석
# ======================================

fig, axes = plt.subplots(
    1, 2, figsize=(18, 10),
    sharey=True
)

y = np.arange(len(sens))

for ax, method in zip(
    axes, ["pearson", "spearman"]
):

    a = sens[f"initial_{method}"]
    b = sens[f"change_{method}"]

    ax.barh(
        y-0.18, a,
        height=0.34,
        color="#3978BF",
        label="초기 영업이익률"
    )

    ax.barh(
        y+0.18, b,
        height=0.34,
        color="#27966C",
        label="영업이익률 변화량"
    )

    for i in range(len(sens)):

        ax.text(
            a.iloc[i]+0.006,
            i-0.18,
            f"{a.iloc[i]:.4f}",
            va="center",
            fontsize=9
        )

        ax.text(
            b.iloc[i]+0.006,
            i+0.18,
            f"{b.iloc[i]:.4f}",
            va="center",
            fontsize=9
        )

    ax.set_xlim(0, 0.55)

    ax.set_title(method.capitalize())
    ax.set_xlabel("상관계수")

    ax.grid(axis="x", alpha=0.15)
    ax.legend()

axes[0].set_yticks(y)

axes[0].set_yticklabels([
    f'{r["sample"]} ({r["stocks"]}개)'
    for _, r in sens.iterrows()
])

axes[0].invert_yaxis()

fig.suptitle(
    "초기 영업이익률과 변화량의 상관관계 민감도 분석",
    fontsize=17
)

save(fig, "F1_2_06_correlation_sensitivity.png")

print("\n===== F1-2 그래프 6개 제작 완료 =====")
