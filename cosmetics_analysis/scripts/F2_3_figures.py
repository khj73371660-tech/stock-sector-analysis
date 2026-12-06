
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

OUT = Path.home() / "stock_project/cosmetics_analysis"
RES = OUT / "results"
FIG = OUT / "figures"

FIG.mkdir(exist_ok=True)

fonts = {f.name for f in fm.fontManager.ttflist}

for font in [
    "NanumGothic",
    "Noto Sans CJK KR",
    "Noto Sans KR",
    "Malgun Gothic"
]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

BLUE = "#3978BF"
RED = "#C95C5C"
GREEN = "#27966C"
GRAY = "#9299A4"

BEAT = "추정치 상회"
MISS = "추정치 하회"
MEET = "추정치 일치"

PRE = "관측 이전 10일"
POST = "관측일~10일"

def load(name):
    return pd.read_csv(
        RES / f"F2_3_{name}.csv",
        dtype={"code": str}
    )

def save(fig, name):
    path = FIG / f"F2_3_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("저장:", path.name)

group = load("group_summary")
daily = load("daily_summary")
windows = load("window_events")
tests = load("statistical_tests")
within = load("within_stock_details")
sensitivity = load("sensitivity")
loo = load("leave_one_stock_out")

# ======================================
# 그림 01. 실적 상회·하회 분포
# ======================================

g = group.set_index("surprise_group").reindex(
    [BEAT, MISS, MEET]
)

fig, ax = plt.subplots(figsize=(8, 6))

ax.pie(
    g["events"],
    labels=g.index,
    colors=[BLUE, RED, GRAY],
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"width": 0.38, "edgecolor": "white"}
)

ax.text(
    0, 0.08,
    f'{int(g["events"].sum())}건',
    ha="center",
    fontsize=24,
    fontweight="bold"
)

ax.text(0, -0.15, "27개 기업", ha="center")

ax.set_title("실적 추정치 상회·하회 분포")

save(fig, "01_surprise_distribution")

# ======================================
# 공통 상대 거래일 설정
# ======================================

def event_axis(ax):
    ax.axhline(0, color=GRAY, linewidth=1)
    ax.axvline(0, color="black", linestyle="--")
    ax.set_xticks(range(-10, 11))
    ax.set_xlabel("실적 최초 관측일 기준 상대 거래일")
    ax.grid(axis="y", alpha=0.2)

def draw_daily(ax, col, median_col, title):

    for label, color in [(BEAT, BLUE), (MISS, RED)]:

        g = daily[
            daily["surprise_group"].eq(label)
        ].sort_values("event_day")

        n = int(g["events"].iloc[0])

        ax.plot(
            g["event_day"], g[col],
            color=color, marker="o",
            label=f"{label} 평균 ({n}건)"
        )

        ax.plot(
            g["event_day"], g[median_col],
            color=color, linestyle=":",
            label=f"{label} 중앙값"
        )

    event_axis(ax)
    ax.set_ylabel("수익률 (%)")
    ax.set_title(title)
    ax.legend(fontsize=9)

# ======================================
# 그림 02. 집단별 누적수익률
# ======================================

fig, ax = plt.subplots(figsize=(12, 6))

draw_daily(
    ax,
    "raw_cumulative",
    "raw_median_cumulative",
    "실적 상회·하회 집단 누적수익률"
)

ax.set_title(
    "실적 상회·하회 집단 누적수익률\n"
    "Day -1 기준 0% · 상회 57건 / 하회 87건"
)

save(fig, "02_group_cumulative_returns")

# ======================================
# 그림 03. 시장·업종 CAR
# ======================================

fig, axes = plt.subplots(
    2, 1, figsize=(12, 11)
)

draw_daily(
    axes[0],
    "market_CAR",
    "market_median_CAR",
    "시장 대비 누적초과수익률"
)

draw_daily(
    axes[1],
    "sector_CAR",
    "sector_median_CAR",
    "업종 대비 누적초과수익률"
)

for ax in axes:
    ax.set_ylabel("누적초과수익률 (%p)")

fig.suptitle(
    "실적 상회·하회 집단 CAR 비교 · Day -1 기준",
    fontsize=15
)

save(fig, "03_adjusted_cumulative_returns")

# ======================================
# 그림 04. 수익률 격차 및 신뢰구간
# ======================================

fig, axes = plt.subplots(
    1, 2, figsize=(15, 7),
    sharey=True
)

for ax, metric, title in zip(
    axes,
    ["market_CAR", "sector_CAR"],
    ["시장 CAR", "업종 CAR"]
):

    g = tests[
        tests["metric"].eq(metric)
    ].reset_index(drop=True)

    for i, row in g.iterrows():

        color = (
            BLUE
            if row["cluster_ci_lower"] > 0
            else GRAY
        )

        ax.hlines(
            i,
            row["cluster_ci_lower"],
            row["cluster_ci_upper"],
            color=color,
            linewidth=2
        )

        ax.scatter(
            row["mean_gap"], i,
            color=color, s=45, zorder=3
        )

    ax.axvline(0, color="black", linestyle="--")
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels(g["window"])
    ax.set_xlabel("상회 - 하회 격차 (%p)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)

axes[0].invert_yaxis()

fig.suptitle(
    "구간별 수익률 격차와 종목 군집 95% 신뢰구간",
    fontsize=15
)

save(fig, "04_gap_confidence_intervals")

# ======================================
# 그림 05. 이전·이후 수익률 분포
# ======================================

fig, axes = plt.subplots(
    2, 2, figsize=(12, 10)
)

rng = np.random.default_rng(42)

for i, window in enumerate([PRE, POST]):

    for j, metric in enumerate(
        ["market_CAR", "sector_CAR"]
    ):

        ax = axes[i, j]

        g = windows[
            windows["window"].eq(window)
        ]

        values = [
            g.loc[
                g["surprise_group"].eq(label),
                metric
            ].dropna().to_numpy()
            for label in [BEAT, MISS]
        ]

        bp = ax.boxplot(
            values,
            positions=[1, 2],
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            showmeans=True
        )

        for patch, color in zip(
            bp["boxes"], [BLUE, RED]
        ):
            patch.set_facecolor(color)
            patch.set_alpha(0.3)

        for pos, vals, color in zip(
            [1, 2], values, [BLUE, RED]
        ):
            ax.scatter(
                pos + rng.uniform(-0.12, 0.12, len(vals)),
                vals,
                color=color,
                alpha=0.45,
                s=17
            )

        ax.axhline(0, color=GRAY, linestyle="--")
        ax.set_xticks([1, 2])
        ax.set_xticklabels([BEAT, MISS])
        ax.set_ylabel("CAR (%p)")

        title = (
            "시장 CAR"
            if metric == "market_CAR"
            else "업종 CAR"
        )

        ax.set_title(f"{window} / {title}")

fig.suptitle(
    "실적 관측 이전과 이후의 수익률 분포",
    fontsize=15
)

save(fig, "05_return_distributions")

# ======================================
# 그림 06. 동일 기업 내 수익률 격차
# ======================================

names = (
    windows.drop_duplicates("code")
    .set_index("code")["name"]
)

fig, axes = plt.subplots(
    1, 2, figsize=(14, 9)
)

for ax, metric, title in zip(
    axes,
    ["market_CAR", "sector_CAR"],
    ["시장 CAR", "업종 CAR"]
):

    g = within[
        within["window"].eq(PRE)
        & within["metric"].eq(metric)
    ].sort_values("within_gap")

    labels = g["code"].map(names).fillna(g["code"])

    colors = [
        BLUE if v > 0 else RED
        for v in g["within_gap"]
    ]

    ax.barh(
        labels,
        g["within_gap"],
        color=colors
    )

    ax.axvline(0, color="black", linewidth=1)

    ax.axvline(
        g["within_gap"].mean(),
        color=GREEN,
        linestyle="--",
        label="기업별 격차 평균"
    )

    ax.set_xlabel("동일 기업 내 상회 - 하회 (%p)")
    ax.set_title(title)
    ax.legend(fontsize=9)

fig.suptitle(
    "동일 기업 내 관측 이전 10일 수익률 비교 · 19개 기업",
    fontsize=15
)

save(fig, "06_within_stock_comparison")

# ======================================
# 그림 07. 민감도 분석
# ======================================

fig, axes = plt.subplots(
    1, 2, figsize=(15, 7)
)

for ax, window in zip(axes, [PRE, POST]):

    g = sensitivity[
        sensitivity["window"].eq(window)
        & sensitivity["metric"].isin(
            ["market_CAR", "sector_CAR"]
        )
    ]

    p = g.pivot(
        index="sample",
        columns="metric",
        values="mean_gap"
    )

    order = [
        "전체",
        "관측 간격 1일",
        "관측 간격 3일 이내",
        "관측일과 반응일 동일",
        "극단 실적 오차 제외",
        "수익률 상하위 1% 제외"
    ]

    p = p.reindex(order)

    y = np.arange(len(p))

    ax.barh(
        y - 0.18,
        p["market_CAR"],
        height=0.34,
        color=BLUE,
        label="시장 CAR"
    )

    ax.barh(
        y + 0.18,
        p["sector_CAR"],
        height=0.34,
        color=GREEN,
        label="업종 CAR"
    )

    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(p.index)
    ax.invert_yaxis()
    ax.set_xlabel("상회 - 하회 격차 (%p)")
    ax.set_title(window)
    ax.legend()

fig.suptitle(
    "분석 조건 변경에 따른 수익률 격차",
    fontsize=15
)

save(fig, "07_sensitivity")

# ======================================
# 그림 08. 개별 기업 제외 민감도
# ======================================

fig, axes = plt.subplots(
    2, 1, figsize=(13, 10)
)

for ax, window in zip(axes, [PRE, POST]):

    g = loo[
        loo["window"].eq(window)
        & loo["metric"].isin(
            ["market_CAR", "sector_CAR"]
        )
    ]

    p = g.pivot(
        index="excluded_name",
        columns="metric",
        values="mean_gap"
    ).sort_values("market_CAR")

    x = np.arange(len(p))

    ax.scatter(
        x, p["market_CAR"],
        color=BLUE, label="시장 CAR"
    )

    ax.scatter(
        x, p["sector_CAR"],
        color=GREEN, label="업종 CAR"
    )

    ax.axhline(0, color="black", linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(
        p.index, rotation=65, ha="right",
        fontsize=8
    )

    ax.set_ylabel("상회 - 하회 격차 (%p)")
    ax.set_title(window)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

fig.suptitle(
    "개별 기업을 하나씩 제외한 수익률 격차",
    fontsize=15
)

save(fig, "08_leave_one_stock_out")

print("\n===== F2-3 시각화 완료 =====")
print("생성 그래프: 8개")
