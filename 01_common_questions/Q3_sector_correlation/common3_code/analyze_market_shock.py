import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path

ROOT = Path.home() / "stock_project/common3_analysis"

df = pd.read_parquet(ROOT / "sector_daily_returns.parquet")
df["date"] = pd.to_datetime(df["date"])

# 앞선 분석과 동일한 64개 업종
coverage = df.groupby("sector")["date"].nunique()
valid = coverage[coverage >= 500].index
df = df[df["sector"].isin(valid)].copy()

returns = df.pivot(
    index="date",
    columns="sector",
    values="sector_return"
).sort_index()

# 시장 전체 수익률의 대용 지표:
# 64개 업종 수익률의 동일가중 평균
market_return = returns.mean(axis=1)

threshold = market_return.abs().quantile(0.90)

shock_days = market_return.abs() >= threshold
normal_days = ~shock_days

print("===== 시장 급변일 기준 =====")
print("절대 시장 수익률 상위 10% 기준:", round(threshold * 100, 4), "%")
print("급변일:", shock_days.sum(), "일")
print("보통 날:", normal_days.sum(), "일")

def get_pair_correlations(data, min_periods):
    corr = data.corr(min_periods=min_periods)
    values = corr.values[np.triu_indices(len(corr), k=1)]
    return values

shock_corr = get_pair_correlations(
    returns.loc[shock_days],
    min_periods=30
)

normal_corr = get_pair_correlations(
    returns.loc[normal_days],
    min_periods=300
)

valid_pairs = np.isfinite(shock_corr) & np.isfinite(normal_corr)
shock_corr = shock_corr[valid_pairs]
normal_corr = normal_corr[valid_pairs]

difference = shock_corr - normal_corr

print("\n===== 상관관계 비교 =====")
print("비교 업종 쌍:", len(shock_corr))
print("급변일 평균 상관계수:", round(shock_corr.mean(), 4))
print("보통 날 평균 상관계수:", round(normal_corr.mean(), 4))
print("평균 차이:", round(difference.mean(), 4))
print("급변일 상관계수가 더 높은 업종 쌍:", (difference > 0).sum())
print("급변일 상관계수가 더 낮은 업종 쌍:", (difference < 0).sum())

summary = pd.DataFrame({
    "condition": ["시장 급변일", "보통 날"],
    "mean_correlation": [
        shock_corr.mean(),
        normal_corr.mean()
    ],
    "median_correlation": [
        np.median(shock_corr),
        np.median(normal_corr)
    ],
    "days": [
        int(shock_days.sum()),
        int(normal_days.sum())
    ]
})

summary.to_csv(
    ROOT / "market_shock_correlation_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# 한글 폰트
available = {f.name for f in font_manager.fontManager.ttflist}
for font in ["NanumGothic", "Noto Sans CJK KR", "Malgun Gothic"]:
    if font in available:
        plt.rcParams["font.family"] = font
        break

plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    summary["condition"],
    summary["mean_correlation"],
    width=0.5
)

for bar, value in zip(bars, summary["mean_correlation"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.015,
        f"{value:.3f}",
        ha="center",
        fontsize=12
    )

ax.set_title("시장 급변일과 보통 날의 업종 간 평균 상관계수")
ax.set_ylabel("평균 피어슨 상관계수")
ax.set_ylim(
    min(0, summary["mean_correlation"].min() - 0.1),
    max(0.2, summary["mean_correlation"].max() + 0.12)
)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

output = ROOT / "03_market_shock_correlation.png"
fig.savefig(output, dpi=180, bbox_inches="tight")
plt.close(fig)

print("\n그래프 저장:", output)
