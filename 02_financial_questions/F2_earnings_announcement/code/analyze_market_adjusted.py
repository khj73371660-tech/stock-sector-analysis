import pandas as pd
import numpy as np
from scipy.stats import ttest_ind
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_analysis"

events = pd.read_parquet(
    OUT / "earnings_event_returns.parquet"
)

prices = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "code", "market",
        "close", "prev_close"
    ]
)

prices["date"] = pd.to_datetime(prices["date"])
prices["market"] = prices["market"].astype(str).str.upper()

# 일별 시장수익률 계산
prices["return"] = (
    prices["close"] / prices["prev_close"] - 1
) * 100

prices.loc[
    ~np.isfinite(prices["return"])
    | (prices["return"].abs() > 30),
    "return"
] = np.nan

# 시장 구분 확인
print("===== 시장 구분 =====")
print(prices["market"].value_counts().head(15).to_string())

# 종목별 시장 정보
stock_market = (
    prices.sort_values("date")
    .drop_duplicates("code", keep="last")
    [["code", "market"]]
)

events = events.merge(
    stock_market,
    on="code",
    how="left",
    suffixes=("", "_lookup")
)

if "market_lookup" in events.columns:
    events["market"] = events["market"].fillna(
        events["market_lookup"]
    )
    events = events.drop(columns=["market_lookup"])

market_returns = (
    prices.groupby(["date", "market"], as_index=False)
    ["return"]
    .mean()
    .rename(columns={"return": "market_return"})
)

# 사건의 종목별 거래일 인덱스 재구성
trading_dates = (
    prices[["code", "date", "market"]]
    .drop_duplicates(["code", "date"])
    .sort_values(["code", "date"])
    .reset_index(drop=True)
)

trading_dates["trading_index"] = (
    trading_dates.groupby("code").cumcount()
)

trading_dates = trading_dates.merge(
    market_returns,
    on=["date", "market"],
    how="left",
    validate="many_to_one"
)

# event_index 기준 -10~+10일의 시장수익률
events = events.reset_index(drop=True)
events["event_id"] = np.arange(len(events))

for k in range(-10, 11):
    target = events[
        ["event_id", "code", "event_index"]
    ].copy()

    target["trading_index"] = (
        target["event_index"] + k
    )

    matched = target.merge(
        trading_dates[
            ["code", "trading_index", "market_return"]
        ],
        on=["code", "trading_index"],
        how="left"
    )

    events[f"market_return_{k:+d}"] = (
        matched.sort_values("event_id")[
            "market_return"
        ].to_numpy()
    )

# 종목 일별 수익률과 초과수익률
for k in range(0, 11):
    stock_return = (
        events[f"close_{k:+d}"]
        / events[f"close_{k-1:+d}"]
        - 1
    ) * 100

    events[f"AR_{k}"] = (
        stock_return
        - events[f"market_return_{k:+d}"]
    )

# CAR: 0일부터 k일까지 초과수익률 합계
for k in [0, 1, 3, 5, 10]:
    cols = [f"AR_{j}" for j in range(k + 1)]

    events[f"CAR_{k}"] = (
        events[cols].sum(axis=1, min_count=k + 1)
    )

# 동일한 관측 기간을 확보한 표본
required = (
    [f"close_{k:+d}" for k in range(-10, 11)]
    + [f"market_return_{k:+d}" for k in range(0, 11)]
)

balanced = events.dropna(subset=required)

balanced = balanced[
    balanced["surprise_group"].isin(
        ["above", "below"]
    )
].copy()

rows = []

for k in [0, 1, 3, 5, 10]:
    col = f"CAR_{k}"

    above = balanced.loc[
        balanced["surprise_group"] == "above",
        col
    ]

    below = balanced.loc[
        balanced["surprise_group"] == "below",
        col
    ]

    test = ttest_ind(
        above, below,
        equal_var=False,
        nan_policy="omit"
    )

    rows.append({
        "day": k,
        "above_n": above.notna().sum(),
        "below_n": below.notna().sum(),
        "above_CAR": above.mean(),
        "below_CAR": below.mean(),
        "difference": above.mean() - below.mean(),
        "p_value": test.pvalue
    })

result = pd.DataFrame(rows)

print("\n===== 시장 대비 누적초과수익률 CAR (%) =====")
print(result.round(4).to_string(index=False))

print("\n===== p < 0.05 =====")
sig = result[result["p_value"] < 0.05]

print(
    "없음" if sig.empty
    else sig.round(4).to_string(index=False)
)

print("\n===== 분석 표본 =====")
print("전체 사건:", len(events))
print("균형 표본:", len(balanced))
print(
    balanced["surprise_group"]
    .value_counts()
    .to_string()
)

result.to_csv(
    OUT / "market_adjusted_CAR_results.csv",
    index=False,
    encoding="utf-8-sig"
)

events.to_parquet(
    OUT / "earnings_market_adjusted.parquet",
    index=False
)

print("\n저장 완료")
