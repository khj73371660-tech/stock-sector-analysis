
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import PercentFormatter

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

# ==========================================
# 0. 그래프 설정
# ==========================================

fonts = {f.name for f in fm.fontManager.ttflist}

for font in [
    "NanumGothic",
    "Noto Sans CJK KR",
    "Noto Sans KR",
    "Malgun Gothic",
    "NanumBarunGothic"
]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break
else:
    print("주의: 한글 폰트를 찾지 못했습니다.")

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

OVER = "#CC6677"
UNDER = "#4477AA"
EXACT = "#BDBDBD"
GREEN = "#228833"
DARK = "#333333"

saved = []

def read(name):
    return pd.read_csv(
        RESULTS / f"F3_3_{name}.csv",
        dtype={"code": str}
    )

def save(fig, name):

    path = FIGURES / f"F3_3_{name}.png"

    fig.tight_layout()
    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    saved.append(path)
    print("저장:", path.name)

def clean(ax, axis="y"):

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(
        axis=axis,
        alpha=0.18
    )
    ax.set_axisbelow(True)

def signed_colors(values):

    return [
        OVER if x < 0
        else UNDER if x > 0
        else EXACT
        for x in values
    ]

# ==========================================
# 1. 기존 분석 결과 불러오기
# ==========================================

df = pd.read_parquet(
    DATA / "F3_3_signed_errors.parquet"
)

overall = read("overall_summary").iloc[0]
direction = read("direction_summary")
stocks = read("stock_tests")
quarters = read("quarter_tests")
matched = read("quarter_matched_comparison")
horizons = read("horizon_bias")
transition = read("bias_transition")
sensitivity = read("sensitivity")
market = read("market_comparison")
tests = read("statistical_tests").iloc[0]

ranking = stocks.loc[
    stocks["events"] >= 5
].copy()

# ==========================================
# 01. 전체 추정 방향
# ==========================================

fig, ax = plt.subplots(figsize=(10, 5))

labels = ["과대추정", "과소추정", "일치"]

counts = [
    overall["overestimated"],
    overall["underestimated"],
    overall["exact"]
]

pct = np.array(counts) / sum(counts) * 100

bars = ax.bar(
    labels,
    pct,
    color=[OVER, UNDER, EXACT],
    width=0.55
)

for bar, p, n in zip(bars, pct, counts):

    ax.text(
        bar.get_x() + bar.get_width()/2,
        p + 2,
        f"{p:.2f}%\n({int(n)}건)",
        ha="center",
        fontweight="bold"
    )

ax.axhline(
    50,
    linestyle="--",
    color="gray",
    alpha=0.6
)

ax.set_ylim(0, 75)
ax.set_ylabel("이벤트 비율 (%)")
ax.set_title("화장품 업종의 실적 추정 방향")

clean(ax)
save(fig, "01_overall_bias")

# ==========================================
# 02. signed sPE 분포
# ==========================================

fig, ax = plt.subplots(figsize=(12, 6))

bins = np.arange(-200, 201, 20)

ax.hist(
    df.loc[
        df["signed_sPE"] < 0,
        "signed_sPE"
    ],
    bins=bins,
    color=OVER,
    edgecolor="white",
    label="과대추정"
)

ax.hist(
    df.loc[
        df["signed_sPE"] > 0,
        "signed_sPE"
    ],
    bins=bins,
    color=UNDER,
    edgecolor="white",
    label="과소추정"
)

ax.scatter(
    [0],
    [int((df["signed_sPE"] == 0).sum())],
    color=DARK,
    s=60,
    label="일치",
    zorder=5
)

ax.axvline(0, color=DARK, linewidth=1.2)

ax.axvline(
    df["signed_sPE"].mean(),
    color=GREEN,
    linestyle="--",
    linewidth=2,
    label=f"평균 {df['signed_sPE'].mean():.2f}%"
)

ax.set_xlim(-205, 205)
ax.set_xlabel("signed sPE (%)")
ax.set_ylabel("이벤트 수")
ax.set_title("부호를 포함한 실적 추정 오차 분포")
ax.legend()

clean(ax)
save(fig, "02_signed_error_distribution")

# ==========================================
# 03. 추정 방향별 오차 크기
# ==========================================

g = (
    direction
    .set_index("bias_group")
    .reindex(["과대추정", "과소추정"])
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

for ax, columns, title, ylabel in [

    (
        axes[0],
        ["mean_sAPE", "median_sAPE"],
        "상대적 오차 비교",
        "sAPE (%)"
    ),

    (
        axes[1],
        ["MAE"],
        "금액 기준 오차 비교",
        "절대오차 (억원)"
    )
]:

    x = np.arange(2)
    width = 0.32

    for i, col in enumerate(columns):

        offset = (
            i - (len(columns)-1)/2
        ) * width

        bars = ax.bar(
            x + offset,
            g[col],
            width=width,
            color=[OVER, UNDER],
            alpha=1 if i == 0 else 0.5,
            label={
                "mean_sAPE": "평균",
                "median_sAPE": "중앙값",
                "MAE": "평균 절대오차"
            }[col]
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3
        )

    ax.set_xticks(x, g.index)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(
        0,
        g[columns].max().max() * 1.25
    )

    ax.legend()
    clean(ax)

save(fig, "03_direction_error_size")

# ==========================================
# 04. 기업별 추정 방향
# ==========================================

g = ranking.sort_values(
    "overestimate_pct"
)

fig, ax = plt.subplots(
    figsize=(12, 9)
)

y = np.arange(len(g))

o = g["overestimate_pct"]
u = g["underestimate_pct"]
e = 100 - o - u

ax.barh(y, o, color=OVER, label="과대추정")
ax.barh(y, u, left=o, color=UNDER, label="과소추정")
ax.barh(y, e, left=o+u, color=EXACT, label="일치")

for i, (_, row) in enumerate(g.iterrows()):

    if row["overestimate_pct"] >= 15:

        ax.text(
            row["overestimate_pct"]/2,
            i,
            f"{row['overestimate_pct']:.0f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=10
        )

    if row["underestimate_pct"] >= 15:

        ax.text(
            row["overestimate_pct"]
            + row["underestimate_pct"]/2,
            i,
            f"{row['underestimate_pct']:.0f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=10
        )

ax.set_yticks(
    y,
    [
        f"{n} (n={int(k)})"
        for n, k in zip(g["name"], g["events"])
    ]
)

ax.axvline(
    50,
    color=DARK,
    linestyle="--",
    alpha=0.5
)

ax.set_xlim(0, 100)
ax.set_xlabel("추정 방향별 비율 (%)")
ax.set_title("기업별 과대·과소추정 비율: 5건 이상")
ax.legend(loc="lower right")

clean(ax, "x")
save(fig, "04_stock_bias_direction")

# ==========================================
# 05. 기업별 평균 signed sPE
# ==========================================

g = ranking.sort_values(
    "mean_signed_sPE"
)

fig, ax = plt.subplots(
    figsize=(12, 9)
)

bars = ax.barh(
    g["name"],
    g["mean_signed_sPE"],
    color=signed_colors(
        g["mean_signed_sPE"]
    )
)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=4,
    fontsize=10
)

ax.axvline(0, color=DARK)

ax.set_xlim(
    min(-10, g["mean_signed_sPE"].min()-15),
    max(15, g["mean_signed_sPE"].max()+15)
)

ax.set_xlabel("평균 signed sPE (%)")
ax.set_title("기업별 실적 추정 편향의 크기")

clean(ax, "x")
save(fig, "05_stock_mean_bias")

# ==========================================
# 06. 분기별 추정 방향
# ==========================================

g = quarters.sort_values("period")

x = np.arange(len(g))

o = g["overestimated"] / g["events"] * 100
u = g["underestimated"] / g["events"] * 100
e = g["exact"] / g["events"] * 100

fig, ax = plt.subplots(figsize=(14, 6))

ax.bar(x, o, color=OVER, label="과대추정")
ax.bar(x, u, bottom=o, color=UNDER, label="과소추정")
ax.bar(x, e, bottom=o+u, color=EXACT, label="일치")

for i in range(len(g)):

    if o.iloc[i] >= 15:

        ax.text(
            i, o.iloc[i]/2,
            f"{o.iloc[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=9
        )

    if u.iloc[i] >= 15:

        ax.text(
            i,
            o.iloc[i]+u.iloc[i]/2,
            f"{u.iloc[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=9
        )

ax.set_xticks(
    x,
    [
        f"{p}\n(n={int(n)})"
        for p, n in zip(g["period"], g["events"])
    ],
    rotation=35
)

ax.axhline(
    50,
    color=DARK,
    linestyle="--",
    alpha=0.6
)

ax.set_ylim(0, 112)
ax.set_ylabel("이벤트 비율 (%)")
ax.set_title("분기별 실적 추정 방향의 변화")
ax.legend(ncol=3, loc="upper center")

clean(ax)
save(fig, "06_quarter_bias_direction")

# ==========================================
# 07. 분기별 평균 추정 편향
# ==========================================

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    g["period"],
    g["mean_signed_sPE"],
    marker="o",
    linewidth=2.3,
    color=DARK,
    label="평균"
)

ax.plot(
    g["period"],
    g["median_signed_sPE"],
    marker="s",
    linestyle="--",
    color=UNDER,
    label="중앙값"
)

ax.axhline(0, color="gray")

for i, v in enumerate(g["mean_signed_sPE"]):

    ax.annotate(
        f"{v:.1f}",
        (i, v),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )

ax.set_ylabel("signed sPE (%)")
ax.set_title("분기별 평균 및 중앙값 추정 편향")
ax.tick_params(axis="x", rotation=35)
ax.legend()

clean(ax)
save(fig, "07_quarter_mean_bias")

# ==========================================
# 08. 동일 기업 분기 비교
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

x = np.arange(len(matched))
width = 0.34

labels = [
    f"{a} → {b}\n(n={int(n)})"
    for a, b, n in zip(
        matched["start_period"],
        matched["end_period"],
        matched["common_stocks"]
    )
]

for ax, start, end, title, ylabel in [

    (
        axes[0],
        "start_overestimate_pct",
        "end_overestimate_pct",
        "동일 기업의 과대추정 비율",
        "과대추정 비율 (%)"
    ),

    (
        axes[1],
        "start_mean_sPE",
        "end_mean_sPE",
        "동일 기업의 평균 추정 편향",
        "평균 signed sPE (%)"
    )
]:

    b1 = ax.bar(
        x-width/2,
        matched[start],
        width,
        color=OVER,
        label="비교 시작 분기"
    )

    b2 = ax.bar(
        x+width/2,
        matched[end],
        width,
        color=UNDER,
        label="2026년 2분기"
    )

    ax.bar_label(b1, fmt="%.1f", padding=3)
    ax.bar_label(b2, fmt="%.1f", padding=3)

    ax.axhline(0, color=DARK)
    ax.set_xticks(x, labels, rotation=15)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.margins(y=0.2)
    ax.legend()

    clean(ax)

save(fig, "08_matched_quarter_comparison")

# ==========================================
# 09. 추정 시점별 편향 변화
# ==========================================

g = horizons.sort_values(
    "horizon",
    ascending=False
)

labels = [
    f"{int(h)}일 전" if h > 0 else "직전"
    for h in g["horizon"]
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 5.5)
)

axes[0].plot(
    labels,
    g["overestimated"]/g["events"]*100,
    marker="o",
    color=OVER,
    linewidth=2,
    label="과대추정"
)

axes[0].plot(
    labels,
    g["underestimated"]/g["events"]*100,
    marker="s",
    color=UNDER,
    linewidth=2,
    label="과소추정"
)

axes[0].set_ylim(0, 100)
axes[0].set_ylabel("이벤트 비율 (%)")
axes[0].set_title("추정 시점별 방향 변화")
axes[0].legend()

axes[1].plot(
    labels,
    g["mean_signed_sPE"],
    marker="o",
    color=DARK,
    linewidth=2
)

axes[1].fill_between(
    np.arange(len(g)),
    g["spe_ci_low"].to_numpy(),
    g["spe_ci_high"].to_numpy(),
    color=UNDER,
    alpha=0.16,
    label="기업 단위 95% 신뢰구간"
)

axes[1].axhline(0, color="gray")
axes[1].set_ylabel("평균 signed sPE (%)")
axes[1].set_title("추정 시점별 평균 편향")
axes[1].legend()

for ax in axes:

    ax.tick_params(axis="x", rotation=30)
    clean(ax)

fig.suptitle(
    "균형 표본: 아카이브 확정 실적 반영일 기준",
    fontsize=13
)

save(fig, "09_horizon_bias")

# ==========================================
# 10. 추정 방향 전환
# ==========================================

order = ["과대추정", "과소추정", "일치"]

matrix = (
    transition
    .set_index(transition.columns[0])
    .reindex(index=order, columns=order)
    .fillna(0)
    .to_numpy(dtype=float)
)

fig, ax = plt.subplots(figsize=(8, 7))

im = ax.imshow(
    matrix,
    cmap="Blues"
)

for i in range(3):

    for j in range(3):

        ax.text(
            j, i,
            f"{int(matrix[i,j])}건",
            ha="center",
            va="center",
            fontsize=15,
            color=(
                "white"
                if matrix[i,j] > matrix.max()/2
                else DARK
            )
        )

ax.set_xticks(range(3), order)
ax.set_yticks(range(3), order)

ax.set_xlabel("직전 추정 방향")
ax.set_ylabel("90일 전 추정 방향")
ax.set_title("추정 방향의 전환")

fig.colorbar(im, ax=ax, label="이벤트 수")

save(fig, "10_bias_transition")

# ==========================================
# 11. 민감도 분석
# ==========================================

g = sensitivity.copy()

y = np.arange(len(g))

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6.5)
)

for ax, center, low, high, null, title in [

    (
        axes[0],
        "overestimate_nonzero_pct",
        "over_ci_low",
        "over_ci_high",
        50,
        "과대추정 비율: 일치 제외"
    ),

    (
        axes[1],
        "mean_signed_sPE",
        "spe_ci_low",
        "spe_ci_high",
        0,
        "평균 signed sPE"
    )
]:

    values = g[center].to_numpy()

    err = np.vstack([
        np.maximum(
            values-g[low].to_numpy(), 0
        ),
        np.maximum(
            g[high].to_numpy()-values, 0
        )
    ])

    ax.errorbar(
        values,
        y,
        xerr=err,
        fmt="o",
        color=DARK,
        ecolor=UNDER,
        capsize=4
    )

    ax.axvline(
        null,
        linestyle="--",
        color=OVER
    )

    ax.set_yticks(
        y,
        [
            s.replace("_", " ")
            for s in g["scenario"]
        ]
    )

    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("%")

    clean(ax, "x")

fig.suptitle(
    "극단값 제외 민감도: 기업 단위 95% 신뢰구간",
    fontsize=14
)

save(fig, "11_bias_sensitivity")

# ==========================================
# 12. 전체 시장 비교
# ==========================================

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(market))

o = market["overestimated_pct"]
u = market["underestimated_pct"]
e = market["exact_pct"]

ax.bar(x, o, color=OVER, label="과대추정", width=0.55)
ax.bar(x, u, bottom=o, color=UNDER, label="과소추정", width=0.55)
ax.bar(x, e, bottom=o+u, color=EXACT, label="일치", width=0.55)

for i in range(len(market)):

    ax.text(
        i, o.iloc[i]/2,
        f"{o.iloc[i]:.2f}%",
        color="white",
        ha="center",
        va="center",
        fontweight="bold"
    )

    ax.text(
        i,
        o.iloc[i]+u.iloc[i]/2,
        f"{u.iloc[i]:.2f}%",
        color="white",
        ha="center",
        va="center",
        fontweight="bold"
    )

ax.set_xticks(
    x,
    [
        f"{s}\n(n={int(n):,})"
        for s, n in zip(
            market["sample"],
            market["events"]
        )
    ]
)

ax.set_ylim(0, 112)
ax.set_ylabel("이벤트 비율 (%)")
ax.set_title("전체 시장과 화장품 업종의 추정 편향 비교")
ax.legend(ncol=3, loc="upper center")

clean(ax)
save(fig, "12_market_comparison")

# ==========================================
# 13. 대표 기업 실적 비교
# ==========================================

# 공식 발표일 확장 비교 결과 활용
# 발표 이전 최종 관측 추정치와 실제값 비교
# 발표 이후 추정치 혼입 방지

official = pd.read_csv(
    RESULTS / "F3_2_official_date_comparison_extended.csv",
    dtype={"code": str}
)

official["period"] = official["period"].astype(str)

cases = [

    ("018250", "2025.12"),
    ("352480", "2024.12"),
    ("090430", "2024.09"),
    ("051900", "2025.09"),
    ("278470", "2025.12"),
    ("161890", "2026.06")

]

selected = []

for code, period in cases:

    row = official.loc[
        (official["code"].str.zfill(6) == code)
        & (official["period"] == period)
    ]

    if not row.empty:

        selected.append(row.iloc[0])

g = pd.DataFrame(selected)

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 9)
)

for ax, (_, row) in zip(
    axes.flat,
    g.iterrows()
):

    values = [
        row["pre_forecast"],
        row["actual_profit"]
    ]

    actual_color = (
        OVER if values[1] < values[0]
        else UNDER if values[1] > values[0]
        else EXACT
    )

    bars = ax.bar(
        ["발표 전 추정치", "실제 영업이익"],
        values,
        color=["#999999", actual_color],
        width=0.6
    )

    ax.bar_label(
        bars,
        fmt="%.0f억",
        padding=4
    )

    ax.axhline(0, color=DARK)

    ax.set_title(
        f"{row['name']} ({row['period']})"
    )

    error = values[1] - values[0]

    ax.set_xlabel(
        f"추정 오차: {error:+.0f}억 원"
    )

    ax.set_ylabel("영업이익 (억원)")
    ax.margins(y=0.25)

    clean(ax)

for ax in list(axes.flat)[len(g):]:
    ax.set_visible(False)

fig.suptitle(
    "대표 기업의 공식 발표 이전 추정치와 실제 실적",
    fontsize=17
)

save(fig, "13_representative_company_cases")

# ==========================================
# 최종 저장 결과
# ==========================================

print("\n===== F3-3 시각화 완료 =====")
print("저장 위치:", FIGURES)
print("이번 실행 그래프 수:", len(saved))

for path in saved:

    print(
        f"{path.name} "
        f"({path.stat().st_size/1024:.1f} KB)"
    )
