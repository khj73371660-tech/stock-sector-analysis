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

# 첫 번째 분석과 동일한 64개 업종
coverage = df.groupby("sector")["date"].nunique()
valid = coverage[coverage >= 500].index

df = df[df["sector"].isin(valid)]

returns = (
    df.pivot(
        index="date",
        columns="sector",
        values="sector_return"
    )
    .sort_index()
)

WINDOW = 60
results = []

for end in range(WINDOW, len(returns) + 1):
    window = returns.iloc[end-WINDOW:end]

    # 60일 중 최소 50일 이상 공통 관측
    corr = window.corr(min_periods=50)

    # 대각선 제외, 중복 업종 쌍 제외
    values = corr.values[
        np.triu_indices(len(corr), k=1)
    ]

    values = values[np.isfinite(values)]

    if len(values) == 0:
        continue

    results.append({
        "date": returns.index[end-1],
        "mean_correlation": values.mean(),
        "median_correlation": np.median(values),
        "positive_ratio": (values > 0).mean(),
        "pair_count": len(values)
    })

result = pd.DataFrame(results)

result.to_csv(
    ROOT / "rolling_sector_correlation.csv",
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

fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(
    result["date"],
    result["mean_correlation"],
    linewidth=1.8,
    label="평균 상관계수"
)

ax.plot(
    result["date"],
    result["median_correlation"],
    linewidth=1.2,
    linestyle="--",
    alpha=0.8,
    label="중앙값"
)

ax.set_title("업종 간 상관관계의 시간 변화 (60거래일 이동)")
ax.set_xlabel("날짜")
ax.set_ylabel("피어슨 상관계수")
ax.grid(alpha=0.25)
ax.legend()

fig.autofmt_xdate()
fig.tight_layout()

output = ROOT / "02_rolling_sector_correlation.png"
fig.savefig(output, dpi=180, bbox_inches="tight")
plt.close(fig)

print("===== 60거래일 이동 상관계수 =====")
print("분석 업종:", len(valid))
print("분석 기간 수:", len(result))
print("평균:", round(result["mean_correlation"].mean(), 4))

highest = result.loc[result["mean_correlation"].idxmax()]
lowest = result.loc[result["mean_correlation"].idxmin()]

print("\n상관관계 최고 시점:")
print(highest.to_string())

print("\n상관관계 최저 시점:")
print(lowest.to_string())

print("\n===== 연도별 평균 상관계수 =====")
print(
    result.groupby(result["date"].dt.year)["mean_correlation"]
    .agg(["mean", "min", "max", "count"])
    .round(4)
    .to_string()
)

print("\n그래프 저장:", output)
