
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

OUT = Path.home() / "stock_project/cosmetics_analysis"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

# 한글 폰트 설정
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

# 데이터 불러오기
df = pd.read_csv(
    OUT / "results/F1_1_final_stock_results.csv",
    dtype={"code": str}
)

sens = pd.read_csv(
    OUT / "results/F1_1_sensitivity.csv"
)

X = "operating_margin"
Y = "cumulative_return_pct"

cutoff = df[X].median()

high = df[df[X] >= cutoff]
low = df[df[X] < cutoff]

pearson = df[X].corr(df[Y])
spearman = df[X].corr(df[Y], method="spearman")

blue = "#3978BF"
orange = "#E39A51"

# 주요 종목
labels = [
    "에이피알",
    "제닉",
    "컬러레이",
    "씨앤씨인터내셔널",
    "한국콜마",
    "올리패스",
    "코스나인"
]

def save(fig, filename):
    fig.tight_layout()
    fig.savefig(
        FIG / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    print("저장 완료:", filename)


# ======================================
# Figure 1. 전체 산점도 및 확대 산점도
# ======================================

fig, axes = plt.subplots(1, 2, figsize=(17, 7))

for ax in axes:

    ax.scatter(
        high[X], high[Y],
        color=blue, alpha=0.8,
        label="고영업이익률", s=50
    )

    ax.scatter(
        low[X], low[Y],
        color=orange, alpha=0.8,
        label="저영업이익률", s=50
    )

    ax.axhline(0, color="gray", linestyle="--")

    ax.axvline(
        cutoff, color="gray",
        linestyle=":"
    )

    ax.set_xlabel("기준 시점 영업이익률 (%)")
    ax.set_ylabel("이후 누적수익률 (%)")
    ax.grid(alpha=0.15)

# 전체 표본 회귀선
slope, intercept = np.polyfit(df[X], df[Y], 1)

xx = np.linspace(df[X].min(), df[X].max(), 200)

axes[0].plot(
    xx, slope * xx + intercept,
    color="black", linestyle="--",
    label="선형 추세선"
)

axes[0].set_title(
    f"전체 54개 종목\n"
    f"Pearson={pearson:.4f}, "
    f"Spearman={spearman:.4f}"
)

axes[0].legend()

# 확대 그림
axes[1].set_xlim(-75, 35)
axes[1].set_ylim(-110, 650)

axes[1].set_title(
    "주요 종목 확대\n"
    "현대바이오·올리패스는 표시 범위 밖"
)

for ax in axes:

    for _, row in df[df["name"].isin(labels)].iterrows():

        ax.annotate(
            row["name"],
            (row[X], row[Y]),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=9,
            annotation_clip=True
        )

fig.suptitle(
    "화장품 업종: 영업이익률과 누적수익률",
    fontsize=17
)

save(fig, "F1_1_01_scatter.png")


# ======================================
# Figure 2. 집단별 수익률 분포
# ======================================

fig, ax = plt.subplots(figsize=(9, 7))

groups = [low[Y], high[Y]]

bp = ax.boxplot(
    groups,
    tick_labels=["저영업이익률", "고영업이익률"],
    patch_artist=True,
    showmeans=True,
    showfliers=False,
    meanprops={
        "marker": "D",
        "markerfacecolor": "black",
        "markeredgecolor": "black"
    }
)

for patch, color in zip(
    bp["boxes"], [orange, blue]
):
    patch.set_facecolor(color)
    patch.set_alpha(0.35)

rng = np.random.default_rng(42)

for i, (values, color) in enumerate(
    zip(groups, [orange, blue]), 1
):

    jitter = rng.normal(i, 0.055, len(values))

    ax.scatter(
        jitter, values,
        color=color,
        alpha=0.75, s=35
    )

ax.axhline(0, color="gray", linestyle="--")
ax.set_ylabel("누적수익률 (%)")
ax.set_title("영업이익률 집단별 누적수익률 분포")
ax.grid(axis="y", alpha=0.2)

ax.text(
    0.02, 0.97,
    "검은 마름모: 평균\n상자 내부 선: 중앙값",
    transform=ax.transAxes,
    va="top"
)

save(fig, "F1_1_02_group_boxplot.png")


# ======================================
# Figure 3. 민감도 분석
# ======================================

fig, ax = plt.subplots(figsize=(12, 8))

y = np.arange(len(sens))

ax.barh(
    y - 0.18,
    sens["pearson"],
    height=0.34,
    color=blue,
    label="Pearson"
)

ax.barh(
    y + 0.18,
    sens["spearman"],
    height=0.34,
    color="#3B9B87",
    label="Spearman"
)

for i, row in sens.iterrows():

    ax.text(
        row["pearson"] + 0.005,
        i - 0.18,
        f'{row["pearson"]:.4f}',
        va="center", fontsize=9
    )

    ax.text(
        row["spearman"] + 0.005,
        i + 0.18,
        f'{row["spearman"]:.4f}',
        va="center", fontsize=9
    )

ax.set_yticks(y)

ax.set_yticklabels([
    f'{r["sample"]} ({r["stocks"]}개)'
    for _, r in sens.iterrows()
])

ax.invert_yaxis()
ax.set_xlim(0, 0.35)
ax.set_xlabel("상관계수")
ax.set_title("표본 조건에 따른 상관계수 민감도 분석")
ax.legend()
ax.grid(axis="x", alpha=0.2)

save(fig, "F1_1_03_sensitivity.png")


# ======================================
# Figure 4. 실제 종목 4분면 분류
# ======================================

df["quadrant"] = np.select(
    [
        (df[X] >= cutoff) & (df[Y] > 0),
        (df[X] < cutoff) & (df[Y] > 0),
        (df[X] < cutoff) & (df[Y] <= 0),
        (df[X] >= cutoff) & (df[Y] <= 0)
    ],
    [
        "고수익성·양의 수익률",
        "저수익성·양의 수익률",
        "저수익성·비양의 수익률",
        "고수익성·비양의 수익률"
    ],
    default="미분류"
)

counts = df["quadrant"].value_counts()

colors = {
    "고수익성·양의 수익률": "#27966C",
    "저수익성·양의 수익률": "#D5A13B",
    "저수익성·비양의 수익률": "#C95C5C",
    "고수익성·비양의 수익률": "#648BD5"
}

fig, ax = plt.subplots(figsize=(13, 9))

for label, color in colors.items():

    sample = df[df["quadrant"] == label]

    ax.scatter(
        sample[X], sample[Y],
        s=65, color=color,
        alpha=0.8,
        label=f"{label} ({len(sample)}개)"
    )

ax.axvline(
    cutoff, color="black",
    linestyle="--"
)

ax.axhline(
    0, color="black",
    linestyle="--"
)

# 극단적인 음의 영업이익률을 포함하면서
# 중앙부의 가독성을 확보하기 위한 대칭 로그 축
ax.set_xscale("symlog", linthresh=30)

ax.set_xticks([
    -250, -100, -50, -20, 0, 10, 20, 30
])

ax.set_xticklabels([
    "-250", "-100", "-50", "-20",
    "0", "10", "20", "30"
])

ax.set_xlim(-330, 45)
ax.set_ylim(-160, 730)

for _, row in df[df["name"].isin(labels)].iterrows():

    ax.annotate(
        row["name"],
        (row[X], row[Y]),
        xytext=(6, 7),
        textcoords="offset points",
        fontsize=10
    )

ax.set_xlabel(
    "기준 시점 영업이익률 (%) — 대칭 로그 축"
)

ax.set_ylabel("이후 누적수익률 (%)")

ax.set_title(
    "영업이익률과 누적수익률의 4분면 분류\n"
    f"영업이익률 중앙값 {cutoff:.2f}% 기준"
)

ax.legend(loc="upper left")
ax.grid(alpha=0.15)

save(fig, "F1_1_04_quadrant.png")

# 4분면 분류 결과 저장
df.to_csv(
    OUT / "results/F1_1_quadrant_stocks.csv",
    index=False,
    encoding="utf-8-sig"
)

counts.rename("stocks").to_csv(
    OUT / "results/F1_1_quadrant_summary.csv",
    encoding="utf-8-sig"
)

print("\n===== 4분면별 종목 수 =====")
print(counts.to_string())

print("\n===== F1-1 그래프 4개 제작 완료 =====")
