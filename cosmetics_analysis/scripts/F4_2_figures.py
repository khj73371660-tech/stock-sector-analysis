
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

ROOT = Path.home() / "stock_project/cosmetics_analysis"
R = ROOT / "results"
F = ROOT / "figures"
F.mkdir(exist_ok=True)

fonts = {f.name for f in fm.fontManager.ttflist}

for font in ["NanumGothic", "Noto Sans CJK KR", "Malgun Gothic"]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

BLUE = "#2563EB"
ORANGE = "#D97706"
GRAY = "#9CA3AF"

def read(name):
    return pd.read_csv(
        R / f"F4_2_{name}.csv",
        dtype={"code": str}
    )

def save(fig, name):
    path = F / f"F4_2_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("저장:", path.name)

market = read("market_regimes")
market["date"] = pd.to_datetime(market["date"])

wide = read("paired_stock_changes")
group = read("regime_group_summary")
corr = read("regime_correlations")
diff = read("correlation_difference")
tests = read("group_difference_tests")
sen = read("threshold_sensitivity")
stock_sen = read("stock_sensitivity")
reg = read("controlled_regression")
event = read("crash_day_comparison")
cases = read("representative_daily_returns")
compare = read("first_market_comparison")

# ==========================================
# 1. 시장수익률과 급락일
# ==========================================

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(
    market.date,
    market.market_return_pct,
    color=GRAY, lw=.8
)

d = market[market.regime == "crash"]

ax.scatter(
    d.date, d.market_return_pct,
    color=ORANGE, s=15, label="시장 급락일"
)

threshold = market.market_return_pct.quantile(.10)

ax.axhline(
    threshold, color=ORANGE, ls="--",
    label=f"하위 10% 기준: {threshold:.2f}%"
)

for _, r in d.nsmallest(3, "market_return_pct").iterrows():
    ax.annotate(
        r.date.strftime("%Y-%m-%d"),
        (r.date, r.market_return_pct),
        xytext=(5, -15),
        textcoords="offset points",
        fontsize=8
    )

ax.set(
    ylabel="일별 시장수익률 (%)",
    title="전체 시장수익률과 급락일 분류"
)
ax.legend()

save(fig, "01_market_crash_dates")

# ==========================================
# 2. 시장 구간별 산점도
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, regime, title in zip(
    axes, ["normal", "crash"], ["보통 구간", "급락 구간"]
):

    y = f"volatility_{regime}"

    for key, color, label in [
        ("low_debt", BLUE, "저부채"),
        ("high_debt", ORANGE, "고부채")
    ]:
        d = wide[wide.debt_group == key]
        ax.scatter(
            d.debt_ratio, d[y],
            color=color, alpha=.8, label=label
        )

    x = np.linspace(
        wide.debt_ratio.min(),
        wide.debt_ratio.max(), 100
    )

    ax.plot(
        x,
        np.polyval(
            np.polyfit(wide.debt_ratio, wide[y], 1), x
        ),
        color="gray", ls="--"
    )

    c = corr[
        (corr.regime == regime)
        & (corr.metric == "volatility")
    ].iloc[0]

    ax.set_title(
        f"{title}\nPearson={c.pearson:.3f}, "
        f"Spearman={c.spearman:.3f}"
    )

    ax.set(
        xlabel="초기 부채비율 (%)",
        ylabel="연율화 변동성 (%)"
    )
    ax.legend()

    for _, r in wide[
        wide.name.isin([
            "본느", "컬러레이", "뷰티스킨",
            "올리패스", "코스맥스", "원익"
        ])
    ].iterrows():
        ax.annotate(
            r["name"], (r.debt_ratio, r[y]),
            xytext=(4, 4),
            textcoords="offset points", fontsize=8
        )

ymin = min(
    wide.volatility_normal.min(),
    wide.volatility_crash.min()
)
ymax = max(
    wide.volatility_normal.max(),
    wide.volatility_crash.max()
)

for ax in axes:
    ax.set_ylim(ymin-5, ymax+10)

save(fig, "02_regime_scatter")

# ==========================================
# 3. 집단별 변동성 비교
# ==========================================

def group_bars(metric, ylabel, title, filename):

    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(2)

    for i, (key, label, color) in enumerate([
        ("low_debt", "저부채", BLUE),
        ("high_debt", "고부채", ORANGE)
    ]):

        d = group[group.debt_group == key].set_index(
            "regime"
        ).loc[["normal", "crash"]]

        bars = ax.bar(
            x+(i-.5)*.34, d[metric], .34,
            color=color, label=label
        )
        ax.bar_label(bars, fmt="%.2f", padding=3)

    ax.set_xticks(x, ["보통 구간", "급락 구간"])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0, color="gray", lw=.8)
    ax.legend()
    ax.margins(y=.15)

    save(fig, filename)

group_bars(
    "mean_volatility",
    "연율화 변동성 (%)",
    "시장 구간별 고부채·저부채 변동성",
    "03_group_volatility"
)

# ==========================================
# 4. 동일 기업의 변동성 변화
# ==========================================

fig, ax = plt.subplots(figsize=(11, 12))

d = wide.sort_values("volatility_change")

ax.barh(
    d.name, d.volatility_change,
    color=np.where(
        d.debt_group == "high_debt", ORANGE, BLUE
    )
)

ax.axvline(0, color="gray")
ax.set(
    xlabel="급락 구간 - 보통 구간 변동성 (%p)",
    title="동일 기업의 시장 급락 시 변동성 변화"
)

from matplotlib.patches import Patch

ax.legend(handles=[
    Patch(color=BLUE, label="저부채"),
    Patch(color=ORANGE, label="고부채")
])

save(fig, "04_paired_volatility_change")

# ==========================================
# 5. 하방 위험
# ==========================================

group_bars(
    "downside_rms",
    "연율화 하락 RMS (%)",
    "시장 구간별 하방 위험 비교",
    "05_downside_risk"
)

# ==========================================
# 6. 평균 수익률
# ==========================================

group_bars(
    "mean_return",
    "평균 일별 수익률 (%)",
    "시장 구간별 평균 수익률 비교",
    "06_mean_return"
)

# ==========================================
# 7. 상관계수 변화와 신뢰구간
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

x = np.arange(len(diff))

axes[0].bar(
    x-.18, diff.normal, .36,
    label="보통 구간", color=BLUE
)

axes[0].bar(
    x+.18, diff.crash, .36,
    label="급락 구간", color=ORANGE
)

axes[0].set_xticks(x, diff.method)
axes[0].set_ylabel("상관계수")
axes[0].set_title("시장 구간별 상관계수")
axes[0].legend()

for i, r in diff.iterrows():

    axes[1].hlines(
        i, r.ci_lower, r.ci_upper,
        color=BLUE, lw=2
    )

    axes[1].scatter(r.difference, i, color=BLUE)

axes[1].axvline(0, color="gray", ls="--")
axes[1].set_yticks(x, diff.method)
axes[1].set_xlabel("급락 - 보통 상관계수")
axes[1].set_title("상관계수 변화의 95% 신뢰구간")

save(fig, "07_correlation_difference")

# ==========================================
# 8. 집단 차이와 신뢰구간
# ==========================================

labels = {
    "volatility_normal": "보통 구간 변동성",
    "volatility_crash": "급락 구간 변동성",
    "volatility_change": "변동성 증가폭",
    "downside_rms_normal": "보통 구간 하락 RMS",
    "downside_rms_crash": "급락 구간 하락 RMS",
    "downside_change": "하락 RMS 증가폭"
}

d = tests[tests.metric.isin(labels)].reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, 6))

for i, r in d.iterrows():

    ax.hlines(
        i, r.ci_lower, r.ci_upper,
        color=BLUE, lw=2
    )

    ax.scatter(r.mean_gap, i, color=BLUE)

ax.set_yticks(
    range(len(d)), d.metric.map(labels)
)
ax.axvline(0, color="gray", ls="--")
ax.invert_yaxis()
ax.set(
    xlabel="고부채 - 저부채 차이 (%p)",
    title="집단 차이와 95% 부트스트랩 신뢰구간"
)

save(fig, "08_group_difference_ci")

# ==========================================
# 9. 급락 기준 민감도
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for days, d in sen.groupby("min_crash_days"):

    d = d.sort_values("crash_quantile")
    x = d.crash_quantile*100

    axes[0].plot(
        x, d.gap_change,
        marker="o", label=f"최소 {days}일"
    )

    axes[1].plot(
        x,
        d.crash_spearman-d.normal_spearman,
        marker="o", label=f"최소 {days}일"
    )

for ax in axes:
    ax.axhline(0, color="gray", ls="--")
    ax.set_xlabel("시장 급락 기준: 하위 (%)")
    ax.legend()

axes[0].set_ylabel("집단 변동성 격차 변화 (%p)")
axes[0].set_title("급락 기준별 집단 격차 변화")

axes[1].set_ylabel("Spearman 상관계수 변화")
axes[1].set_title("급락 기준별 순위상관 변화")

save(fig, "09_threshold_sensitivity")

# ==========================================
# 10. 극단 종목 제외 민감도
# ==========================================

fig, ax = plt.subplots(figsize=(11, 7))

d = stock_sen.reset_index(drop=True)
y = np.arange(len(d))

ax.scatter(
    d.normal_gap, y,
    color=BLUE, label="보통 구간"
)

ax.scatter(
    d.crash_gap, y,
    color=ORANGE, label="급락 구간"
)

for i, r in d.iterrows():
    ax.plot(
        [r.normal_gap, r.crash_gap],
        [i, i], color=GRAY
    )

ax.set_yticks(y, d.scenario)
ax.invert_yaxis()
ax.set(
    xlabel="고부채 - 저부채 변동성 차이 (%p)",
    title="극단 종목 및 거래일 기준 민감도"
)
ax.legend()

save(fig, "10_stock_sensitivity")

# ==========================================
# 11. 통제 회귀분석
# ==========================================

d = reg[
    reg.variable.isin(["debt_ratio", "log_debt"])
].copy()

d["label"] = d.target + " / " + d.model

fig, ax = plt.subplots(figsize=(12, 10))

bars = ax.barh(
    d.label, d.p_value,
    color=np.where(d.p_value < .05, BLUE, GRAY)
)

ax.bar_label(bars, fmt="%.3f", padding=3)
ax.axvline(.05, color=ORANGE, ls="--")
ax.set_xlim(0, 1.12)
ax.invert_yaxis()
ax.set(
    xlabel="HC3 p-value",
    title="시장 구간별 부채비율 회귀분석"
)

save(fig, "11_controlled_regression")

# ==========================================
# 12. 주요 시장 급락일 집단 반응
# ==========================================

d = event.nsmallest(
    10, "market_return_pct"
).sort_values("market_return_pct")

fig, ax = plt.subplots(figsize=(13, 6))

x = np.arange(len(d))

for i, (col, label, color) in enumerate([
    ("market_return_pct", "전체 시장", GRAY),
    ("low_debt", "저부채", BLUE),
    ("high_debt", "고부채", ORANGE)
]):

    ax.bar(
        x+(i-1)*.25, d[col], .25,
        label=label, color=color
    )

ax.set_xticks(x, d.date, rotation=45)
ax.axhline(0, color="gray")
ax.set(
    ylabel="일별 수익률 (%)",
    title="시장 최대 급락일 10일의 집단별 반응"
)
ax.legend()

save(fig, "12_major_crash_days")

# ==========================================
# 13. 대표 기업의 특이 수익률
# ==========================================

names = ["본느", "뷰티스킨", "컬러레이", "원익"]

fig, axes = plt.subplots(
    2, 2, figsize=(14, 9), sharey=True
)

for ax, name in zip(axes.ravel(), names):

    d = cases[cases.name == name].copy()

    if d.empty:
        ax.set_title(f"{name}: 관측 자료 없음")
        continue

    d["date"] = pd.to_datetime(d.date)
    d = d.sort_values("date")

    ax.scatter(
        d.date, d.return_pct,
        color=BLUE, s=20, label="기업 수익률"
    )

    ax.scatter(
        d.date, d.market_return_pct,
        color=GRAY, s=12, label="시장 수익률"
    )

    extreme = d.loc[
        d.return_pct.abs().nlargest(3).index
    ]

    for _, r in extreme.iterrows():
        ax.annotate(
            f"{r.date:%m/%d}\n{r.return_pct:.1f}%",
            (r.date, r.return_pct),
            xytext=(4, 4),
            textcoords="offset points", fontsize=8
        )

    ax.axhline(0, color="gray", lw=.8)
    ax.set_title(name)
    ax.set_ylabel("일별 수익률 (%)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=8)

fig.suptitle("시장 급락일 대표 기업의 개별 주가 반응")

save(fig, "13_representative_company_returns")

# ==========================================
# 14. 1차 발표와 2차 발표 비교
# ==========================================

d = compare.set_index("regime").loc[
    ["normal", "crash"]
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

x = np.arange(2)

for ax, metric in zip(
    axes, ["pearson", "spearman"]
):

    a = ax.bar(
        x-.18, d[f"first_market_{metric}"],
        .36, color=GRAY, label="1차 전체 시장"
    )

    b = ax.bar(
        x+.18, d[metric],
        .36, color=BLUE, label="2차 화장품 업종"
    )

    ax.bar_label(a, fmt="%.3f", padding=3)
    ax.bar_label(b, fmt="%.3f", padding=3)

    ax.set_xticks(x, ["보통 구간", "급락 구간"])
    ax.axhline(0, color="gray")
    ax.set_title(metric.capitalize())
    ax.set_ylabel("상관계수")
    ax.legend()
    ax.margins(y=.2)

fig.suptitle("전체 시장과 화장품 업종의 부채비율·변동성 관계")

save(fig, "14_first_market_comparison")

# ==========================================
# 최종 저장 확인
# ==========================================

files = sorted(F.glob("F4_2_*.png"))

print("\n===== F4-2 시각화 완료 =====")
print("저장 위치:", F)
print("그래프 수:", len(files))

for path in files:
    print(
        path.name,
        f"({path.stat().st_size/1024:.1f} KB)"
    )
