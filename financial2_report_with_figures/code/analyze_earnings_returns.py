import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_analysis"

events = pd.read_parquet(
    OUT / "quarter_earnings_with_estimates.parquet"
)

price_paths = [
    ROOT / "corrected/price_trading_days.parquet",
    ROOT / "analysis/price_trading_days.parquet",
    ROOT / "analysis/price_all.parquet"
]

price_path = next((p for p in price_paths if p.exists()), None)

if price_path is None:
    raise FileNotFoundError("주가 Parquet 파일을 찾지 못했습니다.")

prices = pd.read_parquet(
    price_path,
    columns=["date", "code", "close"]
)

prices["date"] = pd.to_datetime(prices["date"])
events["folder_date"] = pd.to_datetime(events["folder_date"])

prices = prices.dropna(subset=["date", "code", "close"])
prices = prices[prices["close"] > 0]

prices = (
    prices.sort_values(["code", "date"])
    .drop_duplicates(["code", "date"], keep="last")
    .reset_index(drop=True)
)

# 종목별 거래일 순서
prices["trading_index"] = prices.groupby("code").cumcount()

# 실적 확정일 이후 첫 관측 거래일 연결
event_dates = events[
    ["folder_date", "code"]
].copy()

event_dates["event_id"] = np.arange(len(event_dates))

event_dates = event_dates.sort_values("folder_date")

price_lookup = prices[
    ["date", "code", "trading_index"]
].sort_values("date")

aligned = pd.merge_asof(
    event_dates,
    price_lookup,
    left_on="folder_date",
    right_on="date",
    by="code",
    direction="forward"
)

# 사건의 실제 반응 기준일
aligned = aligned.rename(columns={
    "date": "reaction_date",
    "trading_index": "event_index"
})

events = events.reset_index(drop=True)
events["event_id"] = np.arange(len(events))

events = events.merge(
    aligned[
        ["event_id", "reaction_date", "event_index"]
    ],
    on="event_id",
    how="left"
)

# 원래 확정일과 반응 기준일의 차이
events["alignment_gap_days"] = (
    events["reaction_date"] - events["folder_date"]
).dt.days

# 장기간 거래정지 후 재개된 경우 제외
events.loc[
    events["alignment_gap_days"] > 7,
    ["reaction_date", "event_index"]
] = [pd.NaT, np.nan]

# 이벤트별 전후 10거래일 가격
for k in range(-10, 11):
    target = events[
        ["event_id", "code", "event_index"]
    ].copy()

    target["trading_index"] = target["event_index"] + k

    matched = target.merge(
        prices[["code", "trading_index", "close"]],
        on=["code", "trading_index"],
        how="left"
    )

    events[f"close_{k:+d}"] = (
        matched.sort_values("event_id")["close"].to_numpy()
    )

# 발표일 기준 가격 변화
# 발표일 수익률: 직전 거래일 대비
events["return_day0"] = (
    events["close_+0"] / events["close_-1"] - 1
) * 100

# 발표 전 10거래일: -10일부터 -1일까지
events["return_pre10"] = (
    events["close_-1"] / events["close_-10"] - 1
) * 100

# 발표일 포함 누적수익률
for k in [1, 3, 5, 10]:
    events[f"return_post{k}"] = (
        events[f"close_+{k}"] / events["close_-1"] - 1
    ) * 100

# 추정치 초과 여부
events["surprise_group"] = np.select(
    [
        events["has_valid_estimate"]
        & (events["operating_profit"] > events["estimated_profit"]),

        events["has_valid_estimate"]
        & (events["operating_profit"] < events["estimated_profit"]),

        events["has_valid_estimate"]
        & (events["operating_profit"] == events["estimated_profit"])
    ],
    ["above", "below", "equal"],
    default="no_estimate"
)

output = OUT / "earnings_event_returns.parquet"
events.to_parquet(output, index=False)

print("===== 실적 발표 전후 주가 반응 =====")
print("전체 사건:", len(events))
print("반응 기준일 연결:", events["reaction_date"].notna().sum())
print("10거래일 후 수익률 계산 가능:", events["return_post10"].notna().sum())

print("\n===== 추정치 초과 여부 =====")
print(events["surprise_group"].value_counts().to_string())

cols = [
    "return_pre10", "return_day0",
    "return_post1", "return_post3",
    "return_post5", "return_post10"
]

print("\n===== 전체 사건 평균 수익률 (%) =====")
print(events[cols].mean().round(3).to_string())

print("\n===== 추정치 초과 여부별 평균 수익률 (%) =====")
print(
    events.groupby("surprise_group")[cols]
    .mean()
    .round(3)
    .to_string()
)

print("\n===== 추정치 초과 여부별 관측 수 =====")
print(
    events.groupby("surprise_group")["return_post10"]
    .count()
    .to_string()
)

print("\n===== 반응 기준일 연결 간격 =====")
print(
    events["alignment_gap_days"]
    .value_counts()
    .sort_index()
    .head(12)
    .to_string()
)

print("\n저장 완료:", output)
