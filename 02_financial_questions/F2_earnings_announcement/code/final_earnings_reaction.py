from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

ROOT = Path.home() / "stock_project/financial_analysis"
df = pd.read_parquet(ROOT / "earnings_market_adjusted.parquet")

# 발표 전후 관측이 모두 있는 표본
required = (
    [f"close_{k:+d}" for k in range(-10, 11)]
    + [f"market_return_{k:+d}" for k in range(11)]
)

df = df[
    df["surprise_group"].isin(["above", "below"])
].dropna(subset=required).copy()

# 동일 종목의 동일 분기 중복 사건 제거
# period 컬럼이 있으면 동일 종목·분기·기준별 첫 사건만 유지
keys = [
    c for c in ["code", "period", "basis"]
    if c in df.columns
]

if len(keys) >= 2:
    sort_col = (
        "reaction_date"
        if "reaction_date" in df.columns
        else "folder_date"
    )
    df = (
        df.sort_values(sort_col)
        .drop_duplicates(keys, keep="first")
        .copy()
    )

print("===== 분석 표본 =====")
print(df["surprise_group"].value_counts().to_string())

def calculate(data):
    rows = []

    for day in range(11):
        ar_col = f"AR_{day}"
        car_cols = [f"AR_{k}" for k in range(day + 1)]

        data = data.copy()
        data["CAR_temp"] = data[car_cols].sum(
            axis=1, min_count=day + 1
        )

        a = data[data["surprise_group"] == "above"]
        b = data[data["surprise_group"] == "below"]

        for metric, col in [
            ("AR", ar_col),
            ("CAR", "CAR_temp")
        ]:
            av = a[col].dropna()
            bv = b[col].dropna()

            p = ttest_ind(
                av, bv, equal_var=False
            ).pvalue

            rows.append({
                "day": day,
                "metric": metric,
                "above_n": len(av),
                "below_n": len(bv),
                "above": av.mean(),
                "below": bv.mean(),
                "difference": av.mean() - bv.mean(),
                "p_value": p
            })

    return pd.DataFrame(rows)

# 전체 표본
result = calculate(df)
result.to_csv(
    ROOT / "final_reaction_daily.csv",
    index=False,
    encoding="utf-8-sig"
)

# 극단적인 일별 종목 수익률을 포함한 사건 제외
daily_stock_returns = pd.concat(
    [
        (
            df[f"close_{k:+d}"]
            / df[f"close_{k-1:+d}"] - 1
        ).abs()
        for k in range(11)
    ],
    axis=1
)

clean = df[
    daily_stock_returns.le(0.30).all(axis=1)
].copy()

clean_result = calculate(clean)

clean_result.to_csv(
    ROOT / "final_reaction_clean.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 전체 표본 AR =====")
print(
    result[result.metric == "AR"]
    .round(4).to_string(index=False)
)

print("\n===== 전체 표본 CAR =====")
print(
    result[result.metric == "CAR"]
    .round(4).to_string(index=False)
)

print("\n===== 이상치 제외 후 CAR =====")
print(
    clean_result[clean_result.metric == "CAR"]
    .round(4).to_string(index=False)
)

print("\n이상치 제외 전:", len(df))
print("이상치 제외 후:", len(clean))

# 그림: AR / CAR
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, metric, title in [
    (axes[0], "AR", "Daily abnormal return"),
    (axes[1], "CAR", "Cumulative abnormal return")
]:
    sub = result[result.metric == metric]

    ax.plot(
        sub.day, sub.above,
        marker="o", label="Above estimate"
    )
    ax.plot(
        sub.day, sub.below,
        marker="s", label="Below estimate"
    )

    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Trading days after earnings observation")
    ax.set_ylabel("Return (%)")
    ax.set_xticks(range(11))
    ax.grid(alpha=0.25)
    ax.legend()

fig.suptitle(
    "Stock reaction after earnings estimate realization",
    fontsize=14
)

fig.tight_layout()
fig.savefig(
    ROOT / "final_earnings_reaction.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close(fig)

print("\n===== 저장 완료 =====")
print(ROOT / "final_reaction_daily.csv")
print(ROOT / "final_reaction_clean.csv")
print(ROOT / "final_earnings_reaction.png")
