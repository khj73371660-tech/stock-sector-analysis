
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

# ==========================================
# 0. 그래프 설정 및 데이터 불러오기
# ==========================================

available_fonts = {f.name for f in fm.fontManager.ttflist}

for font in [
    "NanumGothic",
    "Noto Sans CJK KR",
    "NanumBarunGothic",
    "Malgun Gothic"
]:
    if font in available_fonts:
        plt.rcParams["font.family"] = font
        break
else:
    print("주의: 한글 폰트를 찾지 못했습니다.")

plt.rcParams.update({
    "axes.unicode_minus": False,
    "figure.dpi": 130,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "axes.axisbelow": True
})

BLUE = "#4477AA"
RED = "#CC6677"
GREEN = "#228833"
ORANGE = "#DD9944"
GRAY = "#999999"

def save(fig, filename):
    fig.tight_layout()
    fig.savefig(
        FIGURES / filename,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)
    print("저장:", filename)

def read_result(name):
    return pd.read_csv(
        RESULTS / f"F3_1_{name}.csv",
        dtype={"code": str, "period": str}
    )

df = pd.read_parquet(
    DATA / "F3_1_estimation_errors.parquet"
)

df["code"] = df["code"].astype(str).str.zfill(6)
df["period"] = df["period"].astype(str)

ranking = read_result("stock_ranking")
persistence = read_result("error_persistence")
exclusion = read_result("largest_error_exclusion")
quarter = read_result("quarter_summary")
sensitivity = read_result("stock_sensitivity")
stability = read_result("rank_stability")

ranking = ranking.sort_values(
    "mean_sAPE", ascending=False
)

main_codes = ranking["code"].tolist()
order = ranking["name"].tolist()

main = df.loc[
    df["code"].isin(main_codes)
].copy()

name_map = ranking.set_index("code")["name"]
main["plot_name"] = main["code"].map(name_map)

rng = np.random.default_rng(42)

# ==========================================
# 1. 전체 추정 오차 분포
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

ax = axes[0]

ax.hist(
    df["sAPE"],
    bins=np.arange(0, 210, 10),
    color=BLUE,
    edgecolor="white",
    alpha=0.85
)

ax.axvline(
    df["sAPE"].mean(),
    color=RED,
    linestyle="--",
    linewidth=2,
    label=f"평균 {df['sAPE'].mean():.2f}%"
)

ax.axvline(
    df["sAPE"].median(),
    color=GREEN,
    linestyle="--",
    linewidth=2,
    label=f"중앙값 {df['sAPE'].median():.2f}%"
)

ax.set_title("전체 추정 오차 분포")
ax.set_xlabel("sAPE (%)")
ax.set_ylabel("이벤트 수")
ax.legend()

dist = read_result("error_distribution")

ax = axes[1]

bars = ax.bar(
    dist["sAPE_group"],
    dist["share_pct"],
    color=[BLUE, BLUE, BLUE, ORANGE, RED]
)

for bar, count, pct in zip(
    bars, dist["events"], dist["share_pct"]
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.7,
        f"{count}건\n({pct:.1f}%)",
        ha="center"
    )

ax.set_ylim(0, dist["share_pct"].max() + 9)
ax.set_ylabel("전체 이벤트 대비 비중 (%)")
ax.set_title("추정 오차 구간별 비중")

fig.suptitle(
    f"화장품 업종 영업이익 추정 오차: {len(df)}건",
    fontsize=16,
    fontweight="bold"
)

save(fig, "F3_1_01_error_distribution.png")

# ==========================================
# 2. 종목별 평균 및 중앙값 sAPE
# ==========================================

plot = ranking.sort_values("mean_sAPE")

fig, ax = plt.subplots(figsize=(12, 10))

y = np.arange(len(plot))
h = 0.35

ax.barh(
    y + h/2,
    plot["mean_sAPE"],
    height=h,
    color=BLUE,
    label="평균 sAPE"
)

ax.barh(
    y - h/2,
    plot["median_sAPE"],
    height=h,
    color=ORANGE,
    label="중앙값 sAPE"
)

ax.set_yticks(y)
ax.set_yticklabels([
    f"{name} (n={n})"
    for name, n in zip(plot["name"], plot["events"])
])

for i, value in enumerate(plot["mean_sAPE"]):
    ax.text(
        value + 0.8,
        i + h/2,
        f"{value:.1f}",
        va="center",
        fontsize=9
    )

ax.axvline(
    df["sAPE"].mean(),
    color=GRAY,
    linestyle="--",
    label="전체 이벤트 평균"
)

ax.set_xlim(0, plot["mean_sAPE"].max() + 12)
ax.set_xlabel("sAPE (%)")

ax.set_title(
    "종목별 영업이익 추정 오차 비교\n"
    "유효 추정치 5건 이상 종목"
)

ax.legend(loc="lower right")

save(fig, "F3_1_02_stock_ranking.png")

# ==========================================
# 3. 종목별 추정 오차 박스플롯
# ==========================================

fig, ax = plt.subplots(figsize=(13, 10))

box_order = order[::-1]

values = [
    main.loc[
        main["plot_name"] == name, "sAPE"
    ].dropna().to_numpy()
    for name in box_order
]

ax.boxplot(
    values,
    vert=False,
    patch_artist=True,
    showfliers=False,
    widths=0.55,
    boxprops={
        "facecolor": "#A8C5DF",
        "edgecolor": BLUE
    },
    medianprops={
        "color": RED,
        "linewidth": 2
    }
)

for i, vals in enumerate(values, start=1):
    jitter = rng.uniform(-0.13, 0.13, len(vals))

    ax.scatter(
        vals,
        i + jitter,
        color="#333333",
        s=18,
        alpha=0.65,
        zorder=3
    )

ax.set_yticks(np.arange(1, len(box_order) + 1))
ax.set_yticklabels(box_order)

for threshold, color in [
    (25, GREEN),
    (50, ORANGE),
    (100, RED)
]:
    ax.axvline(
        threshold,
        color=color,
        linestyle="--",
        alpha=0.65,
        label=f"sAPE {threshold}%"
    )

ax.set_xlim(-5, 210)
ax.set_xlabel("sAPE (%)")
ax.set_title(
    "종목별 실적 추정 오차 분포\n"
    "박스플롯 및 개별 분기 관측값"
)

ax.legend(loc="lower right")

save(fig, "F3_1_03_stock_boxplot.png")

# ==========================================
# 4. 금액 기준 오차와 상대적 오차
# ==========================================

fig, ax = plt.subplots(figsize=(13, 8))

ax.scatter(
    ranking["MAE"],
    ranking["mean_sAPE"],
    s=ranking["events"] * 16,
    color=BLUE,
    alpha=0.75,
    edgecolor="white"
)

label_offsets = {
    "LG생활건강": (8, 6),
    "아모레퍼시픽홀딩스": (8, -12),
    "아모레퍼시픽": (8, 5),
    "에이피알": (8, -13),
    "한국콜마": (8, 10),
    "클리오": (8, 12),
    "애경산업": (8, -12),
    "씨앤씨인터내셔널": (8, 6),
    "잉글우드랩": (8, -12),
    "네오팜": (8, -12),
    "코스맥스": (8, 8)
}

for _, row in ranking.iterrows():
    if row["name"] in label_offsets:
        ax.annotate(
            row["name"],
            (row["MAE"], row["mean_sAPE"]),
            xytext=label_offsets[row["name"]],
            textcoords="offset points",
            fontsize=9
        )

ax.axvline(
    ranking["MAE"].median(),
    color=GRAY,
    linestyle="--"
)

ax.axhline(
    ranking["mean_sAPE"].median(),
    color=GRAY,
    linestyle="--"
)

ax.set_xlabel("평균 절대오차 MAE (억원)")
ax.set_ylabel("평균 sAPE (%)")

ax.set_title(
    "금액 기준 추정 오차와 상대적 추정 오차\n"
    "점의 크기: 유효 추정치 관측 횟수"
)

ax.margins(x=0.18, y=0.15)

save(fig, "F3_1_04_absolute_vs_relative.png")

# ==========================================
# 5. 큰 추정 오차의 반복 발생
# ==========================================

plot = persistence.loc[
    persistence["code"].isin(main_codes)
].sort_values("mean_sAPE")

fig, ax = plt.subplots(figsize=(12, 11))

y = np.arange(len(plot))
h = 0.24

for offset, threshold, color in [
    (h, 25, BLUE),
    (0, 50, ORANGE),
    (-h, 100, RED)
]:
    ax.barh(
        y + offset,
        plot[f"over_{threshold}_pct"],
        height=h,
        color=color,
        label=f"sAPE {threshold}% 초과"
    )

ax.set_yticks(y)
ax.set_yticklabels([
    f"{name} (n={n})"
    for name, n in zip(plot["name"], plot["events"])
])

ax.set_xlim(0, 110)
ax.set_xlabel("종목별 전체 이벤트 대비 비율 (%)")

ax.set_title(
    "큰 추정 오차의 반복 발생 비율\n"
    "각 기준은 서로 중첩되는 비율"
)

ax.legend(loc="lower right")

save(fig, "F3_1_05_error_persistence.png")

# ==========================================
# 6. 최대 오차 제외 전후 비교
# ==========================================

plot = exclusion.sort_values("mean_sAPE")

fig, axes = plt.subplots(
    1, 2, figsize=(17, 10)
)

ax = axes[0]
y = np.arange(len(plot))
h = 0.35

ax.barh(
    y + h/2,
    plot["mean_sAPE"],
    height=h,
    color=BLUE,
    label="기존 평균"
)

ax.barh(
    y - h/2,
    plot["mean_sAPE_without_max"],
    height=h,
    color=ORANGE,
    label="최대 오차 1건 제외"
)

ax.set_yticks(y)
ax.set_yticklabels(plot["name"])
ax.set_xlabel("평균 sAPE (%)")
ax.set_title("종목별 최대 오차 제외 전후")
ax.legend()

ax = axes[1]

plot2 = plot.sort_values("mean_reduction")

ax.barh(
    plot2["name"],
    plot2["mean_reduction"],
    color=RED,
    alpha=0.85
)

for i, value in enumerate(plot2["mean_reduction"]):
    ax.text(
        value + 0.3,
        i,
        f"{value:.1f}",
        va="center",
        fontsize=9
    )

ax.set_xlim(
    0, plot2["mean_reduction"].max() + 4
)

ax.set_xlabel("평균 sAPE 감소 폭 (%p)")
ax.set_title("최대 오차 1건의 영향")

fig.suptitle(
    "극단적인 개별 실적 오차의 영향",
    fontsize=16,
    fontweight="bold"
)

save(fig, "F3_1_06_largest_error_exclusion.png")

# ==========================================
# 7. 분기별 추정 오차 변화
# ==========================================

quarter = quarter.sort_values("period")

x = np.arange(len(quarter))

fig, axes = plt.subplots(
    2, 1,
    figsize=(14, 9),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 1]}
)

ax = axes[0]

ax.plot(
    x,
    quarter["mean_sAPE"],
    marker="o",
    color=BLUE,
    linewidth=2.3,
    label="평균 sAPE"
)

ax.plot(
    x,
    quarter["median_sAPE"],
    marker="s",
    color=ORANGE,
    linewidth=2,
    label="중앙값 sAPE"
)

for i, row in enumerate(
    quarter.itertuples(index=False)
):
    if row.period in ["2024.12", "2025.12"]:
        ax.axvspan(
            i - 0.35,
            i + 0.35,
            color=RED,
            alpha=0.12
        )

    ax.annotate(
        f"{row.mean_sAPE:.1f}",
        (i, row.mean_sAPE),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )

ax.set_ylim(0, quarter["mean_sAPE"].max() + 12)
ax.set_ylabel("sAPE (%)")
ax.set_title("분기별 실적 추정 오차 변화")
ax.legend()

ax = axes[1]

bars = ax.bar(
    x,
    quarter["events"],
    color=[
        RED if p in ["2024.12", "2025.12"]
        else GRAY
        for p in quarter["period"]
    ],
    alpha=0.85
)

for bar, n in zip(bars, quarter["events"]):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.4,
        str(n),
        ha="center",
        fontsize=9
    )

ax.set_ylim(0, quarter["events"].max() + 5)
ax.set_ylabel("이벤트 수")
ax.set_xticks(x)
ax.set_xticklabels(
    quarter["period"],
    rotation=35,
    ha="right"
)

ax.set_xlabel("실적 대상 분기")

fig.suptitle(
    "2024년과 2025년 4분기의 추정 오차 확대",
    fontsize=16,
    fontweight="bold"
)

save(fig, "F3_1_07_quarterly_errors.png")

# ==========================================
# 8. 종목별·분기별 추정 오차 히트맵
# ==========================================

matrix = main.pivot_table(
    index="plot_name",
    columns="period",
    values="sAPE",
    aggfunc="mean"
)

matrix = matrix.reindex(
    index=order,
    columns=quarter["period"].tolist()
)

fig, ax = plt.subplots(figsize=(17, 11))

cmap = plt.get_cmap("YlOrRd").copy()
cmap.set_bad("#E5E5E5")

values = matrix.to_numpy(dtype=float)

im = ax.imshow(
    np.ma.masked_invalid(values),
    cmap=cmap,
    vmin=0,
    vmax=200,
    aspect="auto"
)

ax.set_xticks(np.arange(matrix.shape[1]))
ax.set_xticklabels(
    matrix.columns,
    rotation=35,
    ha="right"
)

ax.set_yticks(np.arange(matrix.shape[0]))
ax.set_yticklabels(matrix.index)

ax.grid(False)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        value = values[i, j]

        if np.isnan(value):
            label = "-"
            color = "#888888"
        else:
            label = f"{value:.1f}"
            color = "white" if value >= 130 else "#222222"

        ax.text(
            j, i, label,
            ha="center",
            va="center",
            fontsize=9,
            color=color
        )

for j, period in enumerate(matrix.columns):
    if period in ["2024.12", "2025.12"]:
        ax.add_patch(
            plt.Rectangle(
                (j - 0.5, -0.5),
                1,
                matrix.shape[0],
                fill=False,
                edgecolor=BLUE,
                linewidth=2.5
            )
        )

cbar = fig.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label("sAPE (%)")

ax.set_title(
    "종목별·분기별 영업이익 추정 오차\n"
    "파란 테두리: 2024년·2025년 4분기 / 회색: 추정치 미확보"
)

ax.set_xlabel("실적 대상 분기")

save(fig, "F3_1_08_stock_quarter_heatmap.png")

# ==========================================
# 9. 분석 조건별 종목 순위 변화
# ==========================================

condition_order = [
    "전체",
    "sAPE_200_제외",
    "부호반전_제외",
    "동일부호만",
    "최대오차1건제외"
]

condition_labels = [
    "기존 순위",
    "sAPE 200%\n제외",
    "부호 반전\n제외",
    "동일 부호만",
    "최대 오차\n1건 제외"
]

rank_matrix = sensitivity.pivot(
    index="code",
    columns="condition",
    values="rank"
)

rank_matrix = rank_matrix.reindex(
    index=main_codes,
    columns=condition_order
)

rank_matrix.index = rank_matrix.index.map(name_map)

original_rank = rank_matrix["전체"]

rank_change = rank_matrix.sub(
    original_rank, axis=0
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 11),
    gridspec_kw={"width_ratios": [3, 1]}
)

ax = axes[0]

values = rank_change.to_numpy(dtype=float)

finite = values[np.isfinite(values)]
limit = max(1, np.abs(finite).max()) if finite.size else 1

cmap = plt.get_cmap("RdBu").copy()
cmap.set_bad("#E5E5E5")

im = ax.imshow(
    np.ma.masked_invalid(values),
    cmap=cmap,
    vmin=-limit,
    vmax=limit,
    aspect="auto"
)

ax.set_xticks(np.arange(len(condition_order)))
ax.set_xticklabels(condition_labels)

ax.set_yticks(np.arange(len(rank_matrix)))
ax.set_yticklabels(rank_matrix.index)

ax.grid(False)

for i in range(rank_matrix.shape[0]):
    for j in range(rank_matrix.shape[1]):

        rank = rank_matrix.iloc[i, j]
        change = rank_change.iloc[i, j]

        if pd.isna(rank):
            label = "-"
            color = "#888888"
        else:
            if j == 0:
                label = f"{rank:.0f}위"
            else:
                label = f"{rank:.0f}위 ({change:+.0f})"

            color = (
                "white"
                if abs(change) >= limit * 0.65
                else "#222222"
            )

        ax.text(
            j, i, label,
            ha="center",
            va="center",
            fontsize=9,
            color=color
        )

cbar = fig.colorbar(im, ax=ax, shrink=0.75)
cbar.set_label("기존 순위 대비 순위 번호 변화")

ax.set_title(
    "분석 조건별 종목 순위 변화\n"
    "양수: 오차 순위 하락 / 음수: 오차 순위 상승"
)

ax = axes[1]

rho = stability.set_index(
    "condition"
)["spearman"].reindex(condition_order[1:])

bars = ax.barh(
    np.arange(len(rho)),
    rho.to_numpy(),
    color=GREEN,
    alpha=0.85
)

ax.set_yticks(np.arange(len(rho)))
ax.set_yticklabels(condition_labels[1:])
ax.invert_yaxis()

for bar, value in zip(bars, rho):
    ax.text(
        value - 0.02,
        bar.get_y() + bar.get_height()/2,
        f"{value:.4f}",
        ha="right",
        va="center",
        color="white",
        fontweight="bold"
    )

ax.set_xlim(0, 1.05)
ax.set_xlabel("스피어만 순위상관계수")
ax.set_title("기존 순위와의 일치도")

fig.suptitle(
    "추정 오차 순위의 안정성",
    fontsize=16,
    fontweight="bold"
)

save(fig, "F3_1_09_rank_sensitivity.png")

# ==========================================
# 10. 최종 저장 결과
# ==========================================

files = sorted(
    FIGURES.glob("F3_1_*.png")
)

print("\n===== F3-1 시각화 완료 =====")
print("저장 위치:", FIGURES)
print("그래프 수:", len(files))

for path in files:
    print(
        path.name,
        f"({path.stat().st_size / 1024:.1f} KB)"
    )
