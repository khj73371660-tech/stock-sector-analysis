
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "cosmetics_analysis"
FIG = OUT / "figures"
RES = OUT / "results"

FIG.mkdir(exist_ok=True)

# ======================================
# 1. 그래프 설정
# ======================================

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
GOLD = "#D5A13B"

def save(fig, name):
    path = FIG / f"F2_2_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("저장:", path.name)

def event_axis(ax):
    ax.axvline(
        0, color=RED,
        linestyle="--",
        linewidth=1.3,
        label="실적 최초 관측일"
    )
    ax.set_xticks(range(-10, 11))
    ax.set_xlabel("상대 거래일")
    ax.grid(axis="y", alpha=0.2)

# ======================================
# 2. 기존 결과 불러오기
# ======================================

audit = pd.read_csv(
    RES / "F2_2_event_audit.csv"
)

daily = pd.read_csv(
    RES / "F2_2_daily_summary.csv"
)

adjusted = pd.read_csv(
    RES / "F2_2_adjusted_daily_summary.csv"
)

normal = pd.read_csv(
    RES / "F2_2_normal_daily_comparison.csv"
)

phase = pd.read_csv(
    RES / "F2_2_normal_phase_comparison.csv"
)

# ======================================
# 그림 01. 표본 변화
# ======================================

labels = [
    "실적 최초 관측 후보",
    "전후 21거래일 유효",
    "시장·업종 보정 가능",
    "평상시 비교 가능"
]

counts = [
    len(audit),
    int(daily["events"].iloc[0]),
    int(adjusted["events"].iloc[0]),
    int(normal["events"].iloc[0])
]

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    labels[::-1],
    counts[::-1],
    color=[GREEN, BLUE, BLUE, GRAY]
)

for bar, n in zip(bars, counts[::-1]):
    ax.text(
        n + 8,
        bar.get_y() + bar.get_height()/2,
        f"{n}건 ({n/counts[0]*100:.1f}%)",
        va="center"
    )

ax.set_xlim(0, max(counts)*1.25)
ax.set_xlabel("이벤트 수")
ax.set_title("실적 관측 이벤트 분석 표본 변화")

save(fig, "01_sample_selection")

# ======================================
# 그림 02. 누적수익률
# ======================================

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    daily["event_day"],
    daily["mean_cumulative"],
    color=BLUE,
    marker="o",
    label="평균 누적수익률"
)

ax.plot(
    daily["event_day"],
    daily["median_cumulative"],
    color=GREEN,
    marker="s",
    label="중앙값 누적수익률"
)

ax.axhline(0, color=GRAY, linewidth=1)

event_axis(ax)

ax.set_ylabel("누적수익률 (%)")
ax.set_title(
    "실적 최초 관측 전후 누적수익률\n"
    "Day -10 직전 기준가격 출발 · 411건"
)

ax.legend()

save(fig, "02_cumulative_returns")

# ======================================
# 그림 03. 평균 절대 일별 수익률
# ======================================

fig, ax = plt.subplots(figsize=(12, 6))

colors = [
    RED if d == 0 else
    GOLD if d in [-4, 4] else
    BLUE
    for d in daily["event_day"]
]

ax.bar(
    daily["event_day"],
    daily["mean_absolute_daily"],
    color=colors
)

for d in [-4, 0, 4]:

    value = daily.loc[
        daily["event_day"].eq(d),
        "mean_absolute_daily"
    ].iloc[0]

    ax.text(
        d, value + 0.07,
        f"{value:.2f}%",
        ha="center"
    )

event_axis(ax)

ax.set_ylim(
    0,
    daily["mean_absolute_daily"].max()*1.2
)

ax.set_ylabel("평균 절대 일별 수익률 (%)")
ax.set_title(
    "실적 최초 관측 전후 주가 변동 크기 · 411건"
)

save(fig, "03_absolute_returns")

# ======================================
# 그림 04. 누적초과수익률
# ======================================

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    adjusted["event_day"],
    adjusted["market_CAR"],
    color=BLUE,
    marker="o",
    label="시장 보정 평균 CAR"
)

ax.plot(
    adjusted["event_day"],
    adjusted["market_median_CAR"],
    color=BLUE,
    linestyle=":",
    label="시장 보정 중앙값 CAR"
)

ax.plot(
    adjusted["event_day"],
    adjusted["sector_CAR"],
    color=GREEN,
    marker="s",
    label="업종 보정 평균 CAR"
)

ax.plot(
    adjusted["event_day"],
    adjusted["sector_median_CAR"],
    color=GREEN,
    linestyle=":",
    label="업종 보정 중앙값 CAR"
)

ax.axhline(0, color=GRAY, linewidth=1)

event_axis(ax)

ax.set_ylabel("누적초과수익률 (%p)")
ax.set_title(
    "시장 및 업종 대비 누적초과수익률\n"
    "Day -1을 0으로 설정 · 396건"
)

ax.legend()

save(fig, "04_adjusted_cumulative_returns")

# ======================================
# 그림 05. 보정 전후 변동 크기
# ======================================

fig, ax = plt.subplots(figsize=(12, 6))

for col, label, color in [
    ("raw_abs", "보정 전", GRAY),
    ("market_abs", "시장 보정", BLUE),
    ("sector_abs", "업종 보정", GREEN)
]:

    ax.plot(
        adjusted["event_day"],
        adjusted[col],
        marker="o",
        color=color,
        label=label
    )

event_axis(ax)

ax.set_ylabel("평균 절대 일별 수익률 (%)")
ax.set_title(
    "시장·업종 보정 전후 주가 변동 비교 · 396건"
)

ax.legend()

save(fig, "05_adjusted_absolute_returns")

# ======================================
# 그림 06. 평상시 대비 일별 변동
# ======================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 12),
    sharex=True
)

for ax, kind, label in zip(
    axes,
    ["raw", "market", "sector"],
    ["보정 전", "시장 보정", "업종 보정"]
):

    values = normal[f"{kind}_ratio"]

    colors = [
        RED if d == 0 else
        BLUE if v >= 1 else GRAY
        for d, v in zip(
            normal["event_day"], values
        )
    ]

    ax.bar(
        normal["event_day"],
        values - 1,
        bottom=1,
        color=colors
    )

    ax.axhline(
        1, color="black",
        linestyle="--",
        linewidth=1
    )

    event_axis(ax)

    ax.set_ylim(0.7, 1.45)
    ax.set_ylabel("평상시 대비 배수")
    ax.set_title(label)

    peak = normal.loc[values.idxmax()]

    ax.annotate(
        f'{peak[f"{kind}_ratio"]:.2f}배',
        xy=(
            peak["event_day"],
            peak[f"{kind}_ratio"]
        ),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center"
    )

fig.suptitle(
    "실적 최초 관측 전후 평상시 대비 주가 변동 · 226건",
    fontsize=15
)

save(fig, "06_normal_daily_comparison")

# ======================================
# 그림 07. 평상시 대비 구간별 변동
# ======================================

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(phase))
width = 0.24

for offset, kind, label, color in [
    (-1, "raw", "보정 전", GRAY),
    (0, "market", "시장 보정", BLUE),
    (1, "sector", "업종 보정", GREEN)
]:

    bars = ax.bar(
        x + offset*width,
        phase[f"{kind}_ratio"],
        width=width,
        color=color,
        label=label
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=9
    )

ax.axhline(
    1,
    color="black",
    linestyle="--",
    linewidth=1,
    label="평상시 수준"
)

ax.set_xticks(x)
ax.set_xticklabels(phase["phase"])
ax.set_ylim(0, 1.4)
ax.set_ylabel("평상시 대비 주가 변동 배수")
ax.set_title("구간별 평상시 대비 주가 변동 · 226건")
ax.legend(ncol=2)

save(fig, "07_normal_phase_comparison")

print("\n===== F2-2 시각화 완료 =====")
print("생성 그래프: 7개")
