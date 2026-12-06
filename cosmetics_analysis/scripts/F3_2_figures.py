
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FIGURES.mkdir(exist_ok=True)

# 한글 폰트 설정
fonts = {f.name for f in fm.fontManager.ttflist}

for font in [
    "NanumGothic",
    "Noto Sans CJK KR",
    "Malgun Gothic",
    "NanumBarunGothic"
]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.size"] = 11

BLUE = "#4477AA"
GREEN = "#228866"
RED = "#CC6677"
GRAY = "#BBBBBB"
ORANGE = "#DD9944"

HORIZONS = [90, 60, 30, 14, 7, 0]
LABELS = ["90일 전", "60일 전", "30일 전",
          "14일 전", "7일 전", "직전"]

saved = []

def read_csv(name):
    return pd.read_csv(
        RESULTS / f"F3_2_{name}.csv",
        dtype={"code": str, "period": str}
    )

def save(fig, name):
    path = FIGURES / f"F3_2_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(path)
    print("저장:", path.name)

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

# ==========================================
# 자료 불러오기
# ==========================================

balanced = pd.read_parquet(
    DATA / "F3_2_balanced_forecasts.parquet"
)

history = pd.read_parquet(
    DATA / "F3_2_forecast_history.parquet"
)

interval = read_csv("interval_revision")
tests = read_csv("statistical_tests")
relation = read_csv("revision_accuracy_summary")
frequency = read_csv("stock_revision_frequency")
improvement = read_csv("event_improvement")
official = read_csv("official_date_comparison_extended")
post = read_csv("post_announcement_revisions")

main = official.loc[
    official["source_group"] != "사업보고서_참고"
].copy()

# 앞서 확인한 시점별 전체 가용 표본 결과
coverage = np.array([95, 136, 152, 168, 171, 170])
all_mean = np.array([
    47.9393, 42.9118, 39.8532,
    36.9758, 35.8454, 35.4374
])

balanced_summary = (
    balanced.groupby("horizon")["sAPE"]
    .agg(["mean", "median"])
    .reindex(HORIZONS)
)

x = np.arange(6)

# ==========================================
# 01. 시점별 추정치 확보율
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

pct = coverage / 182 * 100

bars = ax.bar(x, pct, color=BLUE)

for bar, n, p in zip(bars, coverage, pct):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        p + 1.5,
        f"{n}건\n({p:.1f}%)",
        ha="center"
    )

ax.set_xticks(x, LABELS)
ax.set_ylim(0, 110)
ax.set_ylabel("추정치 확보율 (%)")
ax.set_title("시점별 영업이익 추정치 확보율")
style(ax)

save(fig, "01_forecast_coverage")

# ==========================================
# 02. 전체 가용 표본과 균형 표본
# ==========================================

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    x, all_mean, "o--",
    color=ORANGE,
    label="전체 가용 표본 평균"
)

ax.plot(
    x, balanced_summary["mean"], "o-",
    color=BLUE,
    linewidth=2.5,
    label="균형 표본 평균 (76건)"
)

ax.plot(
    x, balanced_summary["median"], "s-",
    color=GREEN,
    label="균형 표본 중앙값"
)

ax.set_xticks(x, LABELS)
ax.set_ylabel("sAPE (%)")
ax.set_title("실적 관측 시점별 추정 오차 변화")
ax.legend()
style(ax)

save(fig, "02_forecast_error_by_horizon")

# ==========================================
# 03. 구간별 정확성 개선 및 악화
# ==========================================

matrix = balanced.pivot(
    index="forecast_event_id",
    columns="horizon",
    values="sAPE"
)

pairs = [(90,60), (60,30), (30,14),
         (14,7), (7,0), (90,0)]

rows = []

for a, b in pairs:
    change = matrix[a] - matrix[b]

    rows.append([
        (change > 1e-9).mean()*100,
        (change.abs() <= 1e-9).mean()*100,
        (change < -1e-9).mean()*100
    ])

arr = np.array(rows)

fig, ax = plt.subplots(figsize=(11, 6))

bottom = np.zeros(len(pairs))

for j, (label, color) in enumerate([
    ("개선", GREEN),
    ("동일", GRAY),
    ("악화", RED)
]):
    ax.bar(
        range(len(pairs)),
        arr[:, j],
        bottom=bottom,
        label=label,
        color=color
    )
    bottom += arr[:, j]

ax.set_xticks(
    range(len(pairs)),
    [f"{a}일→{b}일" for a,b in pairs]
)

ax.set_ylabel("이벤트 비율 (%)")
ax.set_title("구간별 추정 정확성 변화")
ax.legend()
style(ax)

save(fig, "03_accuracy_improvement")

# ==========================================
# 04. 구간별 추정 금액 수정
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

labels = [
    f"{a}일→{b}일"
    for a,b in zip(
        interval["start_horizon"],
        interval["end_horizon"]
    )
]

bars = ax.bar(
    labels,
    interval["forecast_changed_pct"],
    color=BLUE
)

ax.bar_label(bars, fmt="%.1f%%", padding=4)
ax.set_ylim(0, 110)
ax.set_ylabel("추정치 변경 이벤트 비율 (%)")
ax.set_title("구간별 실제 추정 금액 변경 비율")
style(ax)

save(fig, "04_forecast_revision_by_interval")

# ==========================================
# 05. 평균 개선 폭과 신뢰구간
# ==========================================

t = tests.iloc[0]

mean = t["mean_improvement"]
low = t["cluster_bootstrap_ci_low"]
high = t["cluster_bootstrap_ci_high"]

fig, ax = plt.subplots(figsize=(9, 4))

ax.errorbar(
    mean, 0,
    xerr=[[mean-low], [high-mean]],
    fmt="o",
    color=GREEN,
    markersize=9,
    capsize=8,
    linewidth=2.5
)

ax.axvline(0, color="black", linestyle="--")

ax.text(
    mean, 0.15,
    f"{mean:.2f}%p",
    ha="center"
)

ax.text(
    mean, -0.2,
    f"95% CI [{low:.2f}, {high:.2f}]",
    ha="center"
)

ax.set_ylim(-0.5, 0.5)
ax.set_xlim(min(-1, low-1), high+1)
ax.set_yticks([])
ax.set_xlabel("평균 sAPE 개선 폭 (%p)")
ax.set_title("기업 단위 클러스터 부트스트랩")

save(fig, "05_improvement_confidence_interval")

# ==========================================
# 06. 수정 횟수와 추정 정확성
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

labels = relation["revision_group"].astype(str)

bars = axes[0].bar(
    labels,
    relation["mean_improvement"],
    color=BLUE
)

axes[0].bar_label(bars, fmt="%.2f", padding=3)
axes[0].set_ylabel("평균 sAPE 개선 폭 (%p)")
axes[0].set_title("수정 횟수별 오차 개선")

bars = axes[1].bar(
    labels,
    relation["improved_pct"],
    color=GREEN
)

axes[1].bar_label(bars, fmt="%.1f%%", padding=3)
axes[1].set_ylim(0, 110)
axes[1].set_ylabel("개선 이벤트 비율 (%)")
axes[1].set_title("수정 횟수별 개선 비율")

for ax in axes:
    style(ax)

fig.suptitle("추정치 수정 빈도와 정확성 개선")

save(fig, "06_revision_frequency_accuracy")

# ==========================================
# 07. 종목별 수정 빈도
# ==========================================

f = frequency.sort_values(
    "mean_revisions_per_30_days"
)

fig, ax = plt.subplots(figsize=(10, 11))

ax.barh(
    f["name"],
    f["mean_revisions_per_30_days"],
    color=BLUE
)

ax.set_xlabel("30일당 평균 수정 횟수")
ax.set_title("화장품 기업별 추정치 수정 빈도")
ax.grid(axis="x", alpha=0.2)

save(fig, "07_stock_revision_frequency")

# ==========================================
# 08. 종목별 추정 정확성 변화
# ==========================================

stock = (
    improvement.groupby("stock_name")
    .agg(
        events=("sAPE_improvement", "size"),
        initial=("sAPE_90", "mean"),
        final=("sAPE_final", "mean"),
        change=("sAPE_improvement", "mean")
    )
    .reset_index()
    .sort_values("change")
)

fig, ax = plt.subplots(figsize=(11, 9))

y = np.arange(len(stock))

for i, (_, r) in enumerate(stock.iterrows()):

    color = GREEN if r["change"] >= 0 else RED

    ax.plot(
        [r["initial"], r["final"]],
        [i, i],
        color=color,
        linewidth=2
    )

ax.scatter(
    stock["initial"], y,
    color=ORANGE, label="90일 전", zorder=3
)

ax.scatter(
    stock["final"], y,
    color=BLUE, label="직전", zorder=3
)

ax.set_yticks(
    y,
    [
        f"{r.stock_name} (n={r.events})"
        for r in stock.itertuples()
    ]
)

ax.set_xlabel("평균 sAPE (%)")
ax.set_title("기업별 최초 및 최종 추정 오차")
ax.legend()
ax.grid(axis="x", alpha=0.2)

save(fig, "08_stock_accuracy_comparison")

# ==========================================
# 09. 대표 기업별 추정치 수정 이력
# ==========================================

history["code"] = (
    history["code"].astype(str).str.zfill(6)
)

history["period"] = history["period"].astype(str)

history["forecast_date"] = pd.to_datetime(
    history["forecast_date"]
)

cases = [
    ("090430", "2024.09"),
    ("090430", "2025.12"),
    ("483650", "2025.09"),
    ("051900", "2025.09"),
    ("237880", "2025.12"),
    ("214420", "2025.12"),
    ("092730", "2025.09"),
    ("278470", "2025.12"),
    ("161890", "2026.06")
]

fig, axes = plt.subplots(
    3, 3, figsize=(18, 13)
)

for ax, (code, period) in zip(axes.flat, cases):

    g = history.loc[
        (history["code"] == code)
        & (history["period"] == period)
    ].sort_values("forecast_date")

    if g.empty:
        ax.set_visible(False)
        continue

    ax.step(
        g["forecast_date"],
        g["forecast_profit"],
        where="post",
        color=BLUE,
        label="추정 영업이익"
    )

    ax.axhline(
        g["actual_profit"].iloc[0],
        color=GREEN,
        linestyle="--",
        label="실제 영업이익"
    )

    event = main.loc[
        (main["code"] == code)
        & (main["period"] == period)
    ]

    if not event.empty:
        ax.axvline(
            pd.Timestamp(event["official_date"].iloc[0]),
            color=RED,
            linestyle=":",
            label="조사된 발표일"
        )

    ax.set_title(
        f'{g["stock_name"].iloc[0]} / {period}'
    )

    ax.set_ylabel("영업이익 (억 원)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=8)
    style(ax)

fig.suptitle(
    "대표 기업별 영업이익 추정치 수정 과정",
    fontsize=17
)

save(fig, "09_representative_forecast_history")

# ==========================================
# 10. 공식 발표일과 아카이브 반영일 시차
# ==========================================

g = main.sort_values("lag_days").copy()

g["label"] = (
    g["name"] + " / " + g["period"]
)

fig, ax = plt.subplots(figsize=(11, 9))

bars = ax.barh(
    g["label"],
    g["lag_days"],
    color=BLUE
)

ax.bar_label(bars, fmt="%d일", padding=4)

ax.axvline(
    g["lag_days"].mean(),
    color=RED,
    linestyle="--",
    label=f'평균 {g["lag_days"].mean():.2f}일'
)

ax.set_xlim(0, g["lag_days"].max()+12)
ax.set_xlabel("달력일 기준 시차")
ax.set_title("조사된 실적 발표일과 아카이브 반영일 차이")
ax.legend()

fig.text(
    0.5, 0.01,
    "선별된 16건 기준 · 발표일 원문 최종 검증 필요",
    ha="center",
    fontsize=10
)

save(fig, "10_official_announcement_lag")

# ==========================================
# 11. 공식 발표 이후 추정 오차 변화
# ==========================================

g = post.copy()

g["label"] = (
    g["stock_name"] + "\n" + g["period"]
)

fig, axes = plt.subplots(
    1, 2, figsize=(15, 6)
)

y = np.arange(len(g))
w = 0.35

axes[0].barh(
    y-w/2, g["previous_AE"], w,
    color=ORANGE, label="수정 전"
)

axes[0].barh(
    y+w/2, g["current_AE"], w,
    color=BLUE, label="수정 후"
)

axes[0].set_yticks(y, g["label"])
axes[0].set_xlabel("절대오차 (억 원)")
axes[0].set_title("발표 이후 수정 전후 절대오차")
axes[0].legend()

colors = [
    GREEN if v < 0 else RED
    for v in g["AE_change"]
]

bars = axes[1].barh(
    y, g["AE_change"],
    color=colors
)

axes[1].bar_label(bars, fmt="%+.0f", padding=4)
axes[1].set_yticks(y, g["label"])
axes[1].axvline(0, color="black")
axes[1].set_xlabel("절대오차 변화 (억 원)")
axes[1].set_title("음수: 개선 / 양수: 악화")

fig.suptitle(
    "실적 발표 이후 추정치 수정 사례",
    fontsize=16
)

save(fig, "11_post_announcement_error_changes")

# ==========================================
# 완료 확인
# ==========================================

print("\n===== F3-2 시각화 완료 =====")
print("저장 위치:", FIGURES)
print("그래프 수:", len(saved))

for path in saved:
    print(
        f"{path.name} "
        f"({path.stat().st_size/1024:.1f} KB)"
    )
