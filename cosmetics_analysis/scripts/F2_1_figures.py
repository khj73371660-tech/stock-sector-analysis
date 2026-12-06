
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

OUT = Path.home() / "stock_project/cosmetics_analysis"
FIG = OUT / "figures"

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

df = pd.read_parquet(
    OUT / "data/F2_1_final_events.parquet"
)

df["folder_date"] = pd.to_datetime(
    df["folder_date"]
)

stock = pd.read_csv(
    OUT / "results/F2_1_final_stock_summary.csv",
    dtype={"code": str}
)

quarter = pd.read_csv(
    OUT / "results/F2_1_quarterly_events.csv",
    dtype={"period": str}
)

gap = pd.read_csv(
    OUT / "results/F2_1_gap_summary.csv"
)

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
# Figure 1. 월별 실적 최초 관측 건수
# ======================================

monthly = (
    df.groupby(
        df["folder_date"].dt.to_period("M")
    )
    .size()
)

months = pd.period_range(
    "2024-04", "2026-09", freq="M"
)

monthly = monthly.reindex(
    months, fill_value=0
)

fig, ax = plt.subplots(figsize=(17, 7))

colors = [
    "#D5A13B" if m.month in [3, 4, 5, 8, 11]
    else "#648BD5"
    for m in monthly.index
]

bars = ax.bar(
    np.arange(len(monthly)),
    monthly.values,
    color=colors
)

ax.bar_label(
    bars,
    labels=[
        str(v) if v > 0 else ""
        for v in monthly.values
    ],
    padding=3,
    fontsize=9
)

ax.set_xticks(np.arange(len(monthly)))

ax.set_xticklabels(
    monthly.index.astype(str),
    rotation=60,
    ha="right"
)

ax.set_ylabel("실적 최초 관측 건수")

ax.set_title(
    "화장품 업종의 월별 실적 최초 관측 건수\n"
    "62개 종목 · 595건"
)

ax.set_ylim(0, monthly.max()*1.18)

ax.grid(axis="y", alpha=0.2)

ax.text(
    0.99, 0.97,
    "2026년 9월은 2일까지 관측",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=10
)

save(fig, "F2_1_01_monthly_events.png")


# ======================================
# Figure 2. 실적 대상 분기별 관측 건수
# ======================================

fig, ax = plt.subplots(figsize=(13, 6))

colors = [
    "#A0A6AF" if p == "2023.12"
    else "#3978BF"
    for p in quarter["period"]
]

bars = ax.bar(
    quarter["period"],
    quarter["events"],
    color=colors
)

ax.bar_label(bars, padding=3)

ax.set_ylim(0, 72)

ax.set_ylabel("관측 건수")

ax.set_xlabel("실적 대상 분기")

ax.set_title(
    "분기별 추정치에서 확정치로의 전환 건수"
)

ax.tick_params(axis="x", rotation=45)

ax.grid(axis="y", alpha=0.2)

ax.text(
    0.02, 0.95,
    "2023년 4분기: 자료 수집 시작 시점에 따른 관측 제한",
    transform=ax.transAxes,
    va="top",
    fontsize=10
)

save(fig, "F2_1_02_quarterly_events.png")


# ======================================
# Figure 3. 종목별 추정치 확보 현황
# ======================================

stock["estimate_rate"] = (
    stock["valid_estimates"]
    / stock["events"] * 100
)

stock["missing_estimates"] = (
    stock["events"] - stock["valid_estimates"]
)

stock = stock.sort_values(
    ["estimate_rate", "events", "code"],
    ascending=[False, False, True]
).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(13, 22))

y = np.arange(len(stock))

ax.barh(
    y,
    stock["valid_estimates"],
    color="#3978BF",
    label="유효 추정치 확보"
)

ax.barh(
    y,
    stock["missing_estimates"],
    left=stock["valid_estimates"],
    color="#D0D4DA",
    label="유효 추정치 미확보"
)

for i, r in stock.iterrows():

    ax.text(
        r["events"] + 0.15,
        i,
        f'{r["estimate_rate"]:.0f}%',
        va="center",
        fontsize=9
    )

ax.set_yticks(y)

ax.set_yticklabels(
    stock["latest_name"],
    fontsize=10
)

ax.invert_yaxis()

ax.set_xlim(0, 13)

ax.set_xlabel("실적 최초 관측 건수")

ax.set_title(
    "종목별 실적 관측 횟수와 사전 추정치 확보율"
)

ax.legend(loc="lower right")

ax.grid(axis="x", alpha=0.15)

save(fig, "F2_1_03_stock_estimate_coverage.png")


# ======================================
# Figure 4. 실적 변동 관측 간격
# ======================================

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    gap["gap_group"],
    gap["events"],
    color=[
        "#3978BF",
        "#78A6D7",
        "#D5A13B",
        "#C95C5C"
    ]
)

ax.bar_label(
    bars,
    labels=[
        f'{r["events"]}건\n({r["share_pct"]:.2f}%)'
        for _, r in gap.iterrows()
    ],
    padding=5
)

ax.set_ylim(0, gap["events"].max()*1.25)

ax.set_xlabel("이전 관측일과 최초 확정 실적 관측일 간격")

ax.set_ylabel("관측 건수")

ax.set_title(
    "실적 최초 관측일의 날짜 불확실성"
)

ax.grid(axis="y", alpha=0.2)

save(fig, "F2_1_04_observation_gap.png")


# ======================================
# Figure 5. 종목별·분기별 실적 최초 관측일
# ======================================

df["period"] = df["period"].astype(str)

df["quarter_end"] = (
    pd.to_datetime(
        df["period"].str.replace(".", "-", regex=False)
        + "-01",
        errors="coerce"
    )
    + pd.offsets.MonthEnd(0)
)

df["days_after_quarter"] = (
    df["folder_date"] - df["quarter_end"]
).dt.days

stock_order = stock["code"].tolist()

period_order = sorted(df["period"].unique())

matrix = df.pivot(
    index="code",
    columns="period",
    values="days_after_quarter"
).reindex(
    index=stock_order,
    columns=period_order
)

date_matrix = df.assign(
    date_label=df["folder_date"].dt.strftime("%m/%d")
).pivot(
    index="code",
    columns="period",
    values="date_label"
).reindex(
    index=stock_order,
    columns=period_order
)

fig, ax = plt.subplots(figsize=(17, 24))

cmap = plt.get_cmap("YlGnBu").copy()
cmap.set_bad("#EEEEEE")

im = ax.imshow(
    np.ma.masked_invalid(
        matrix.to_numpy(dtype=float)
    ),
    aspect="auto",
    cmap=cmap
)

for i in range(len(matrix.index)):

    for j in range(len(matrix.columns)):

        label = date_matrix.iloc[i, j]

        value = matrix.iloc[i, j]

        if pd.notna(label) and pd.notna(value):

            normalized = im.norm(value)

            ax.text(
                j, i,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if normalized > 0.6
                else "black"
            )

ax.set_xticks(np.arange(len(period_order)))

ax.set_xticklabels(
    period_order,
    rotation=45,
    ha="right"
)

ax.set_yticks(np.arange(len(stock_order)))

ax.set_yticklabels(
    stock["latest_name"],
    fontsize=10
)

ax.set_xlabel("실적 대상 분기")

ax.set_title(
    "화장품 종목별 실적 최초 관측일\n"
    "셀 내부: 최초 관측 월/일 · 회색: 미관측",
    fontsize=16
)

cbar = fig.colorbar(
    im, ax=ax, shrink=0.5, pad=0.02
)

cbar.set_label(
    "분기 종료 후 최초 관측까지의 달력일 수"
)

save(fig, "F2_1_05_event_date_heatmap.png")


# ======================================
# Figure 6. 사전 추정치 확보 여부
# ======================================

valid = int(df["valid_surprise"].sum())
missing = len(df) - valid

fig, ax = plt.subplots(figsize=(9, 7))

ax.pie(
    [valid, missing],
    labels=[
        f"유효 추정치 확보\n{valid}건",
        f"유효 추정치 미확보\n{missing}건"
    ],
    colors=["#3978BF", "#D0D4DA"],
    autopct="%1.2f%%",
    startangle=90,
    wedgeprops={"width": 0.4},
    textprops={"fontsize": 12}
)

ax.text(
    0, 0,
    f"{len(df)}건\n전체 후보",
    ha="center",
    va="center",
    fontsize=19,
    fontweight="bold"
)

ax.set_title(
    "실적 발표 이전 영업이익 추정치 확보 여부"
)

save(fig, "F2_1_06_estimate_availability.png")

print("\n===== F2-1 그래프 6개 제작 완료 =====")
