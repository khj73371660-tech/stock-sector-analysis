import pandas as pd
import numpy as np
from scipy.stats import ttest_ind
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_analysis"

df = pd.read_parquet(
    OUT / "earnings_event_returns.parquet"
)

# -10일부터 +10일까지 모두 종가가 있는 사건
price_cols = [f"close_{k:+d}" for k in range(-10, 11)]

balanced = df.dropna(subset=price_cols).copy()

# 추정치 초과/미달 집단만 사용
balanced = balanced[
    balanced["surprise_group"].isin(["above", "below"])
].copy()

# 일별 수익률: t-1일 종가 대비 t일 종가
for k in range(-9, 11):
    balanced[f"daily_{k:+d}"] = (
        balanced[f"close_{k:+d}"]
        / balanced[f"close_{k-1:+d}"]
        - 1
    ) * 100

# 발표일 포함 이후 일별 수익률
rows = []

for k in range(0, 11):
    col = f"daily_{k:+d}"

    above = balanced.loc[
        balanced["surprise_group"] == "above", col
    ].replace([np.inf, -np.inf], np.nan).dropna()

    below = balanced.loc[
        balanced["surprise_group"] == "below", col
    ].replace([np.inf, -np.inf], np.nan).dropna()

    test = ttest_ind(
        above, below,
        equal_var=False
    )

    rows.append({
        "day": k,
        "above_n": len(above),
        "below_n": len(below),
        "above_mean": above.mean(),
        "below_mean": below.mean(),
        "difference": above.mean() - below.mean(),
        "p_value": test.pvalue
    })

result = pd.DataFrame(rows)

print("===== 균형 표본 =====")
print("전체 사건:", len(balanced))
print(
    balanced["surprise_group"]
    .value_counts()
    .to_string()
)

print("\n===== 발표일 이후 일별 수익률 차이 (%) =====")
print(
    result.round(4).to_string(index=False)
)

print("\n===== p < 0.05인 거래일 =====")
significant = result[result["p_value"] < 0.05]

if significant.empty:
    print("없음")
else:
    print(
        significant[
            ["day", "difference", "p_value"]
        ].round(4).to_string(index=False)
    )

output = OUT / "daily_earnings_reaction.csv"

result.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("\n저장 완료:", output)
