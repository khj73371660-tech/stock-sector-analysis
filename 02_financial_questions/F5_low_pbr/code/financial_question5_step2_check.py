from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question5"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

print("===== 1. 기존 분석 결과 읽기 =====")

df = pd.read_parquet(
    OUT / "step2_stock_returns_all.parquet"
)

df = df[
    df["is_low_pbr"]
    & df["analysis_eligible"]
].copy()

df["return_gap"] = (
    df["endpoint_return"]
    - df["cumulative_return"]
)

df["abs_gap"] = df["return_gap"].abs()

print("분석 종목:", len(df))

print("\n===== 2. 수익률 계산 방식 차이 =====")

print(
    df["abs_gap"].describe().round(4)
)

for threshold in [1, 5, 10, 30, 50, 100]:
    print(
        f"차이 {threshold}%p 초과:",
        (df["abs_gap"] > threshold).sum()
    )

cols = [
    "code", "name", "sector", "roe_group",
    "start_close", "end_close",
    "cumulative_return", "endpoint_return",
    "return_gap", "n_days"
]

top = df.sort_values(
    "abs_gap", ascending=False
).head(30)

print("\n===== 3. 수익률 차이 상위 30개 종목 =====")

print(
    top[cols].round(4).to_string(index=False)
)

df.sort_values(
    "abs_gap", ascending=False
).to_csv(
    OUT / "step2_return_method_check.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 4. ROE 집단별 계산 방식 차이 =====")

print(
    df.groupby("roe_group")
    .agg(
        n_stocks=("code", "size"),
        compound_mean=("cumulative_return", "mean"),
        endpoint_mean=("endpoint_return", "mean"),
        mean_gap=("return_gap", "mean"),
        median_abs_gap=("abs_gap", "median")
    ).round(4).to_string()
)

print("\n===== 5. 계산 방식 차이가 작은 종목 비교 =====")

rows = []

for threshold in [1, 5, 10, 30, 50, 100, np.inf]:

    d = df[df["abs_gap"] <= threshold]

    pos = d[d["roe_group"] == "ROE 양수"]
    neg = d[d["roe_group"] == "ROE 음수"]

    rows.append({
        "threshold": threshold,
        "n_positive": len(pos),
        "n_negative": len(neg),
        "compound_mean_gap":
            pos["cumulative_return"].mean()
            - neg["cumulative_return"].mean(),
        "compound_median_gap":
            pos["cumulative_return"].median()
            - neg["cumulative_return"].median(),
        "endpoint_mean_gap":
            pos["endpoint_return"].mean()
            - neg["endpoint_return"].mean(),
        "endpoint_median_gap":
            pos["endpoint_return"].median()
            - neg["endpoint_return"].median()
    })

comparison = pd.DataFrame(rows)

print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    OUT / "step2_return_method_sensitivity.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 6. 차이가 큰 종목의 가격 흐름 점검 =====")

price = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "folder_date", "code",
        "name", "close", "prev_close", "volume"
    ]
)

price["date"] = pd.to_datetime(price["date"])
price["folder_date"] = pd.to_datetime(
    price["folder_date"]
)

price["code"] = (
    price["code"].astype(str)
    .str.strip()
    .str.replace(r"\.0$", "", regex=True)
    .str.zfill(6)
)

for c in ["close", "prev_close", "volume"]:
    price[c] = pd.to_numeric(
        price[c], errors="coerce"
    )

price = price[
    price["code"].isin(top["code"])
    & (price["date"] >= BASE)
    & (price["date"] <= END)
    & (price["folder_date"] <= END)
].copy()

price = (
    price.sort_values(
        ["date", "code", "folder_date"]
    )
    .drop_duplicates(
        ["date", "code"], keep="first"
    )
    .sort_values(["code", "date"])
)

price["previous_observed_close"] = (
    price.groupby("code")["close"].shift(1)
)

price["previous_observed_date"] = (
    price.groupby("code")["date"].shift(1)
)

price["reference_gap_pct"] = (
    price["prev_close"]
    / price["previous_observed_close"] - 1
) * 100

price["daily_return_pct"] = (
    price["close"] / price["prev_close"] - 1
) * 100

price["direct_return_pct"] = (
    price["close"]
    / price["previous_observed_close"] - 1
) * 100

price["gap_days"] = (
    price["date"]
    - price["previous_observed_date"]
).dt.days

events = price[
    (price["date"] > BASE)
    & (price["previous_observed_close"] > 0)
    & (price["prev_close"] > 0)
    & (
        price["reference_gap_pct"].abs() > 1
    )
].copy()

events["abs_reference_gap"] = (
    events["reference_gap_pct"].abs()
)

events = events.sort_values(
    "abs_reference_gap", ascending=False
)

print("기준가격 차이 1% 초과 관측:", len(events))
print("해당 종목 수:", events["code"].nunique())

event_cols = [
    "date", "code", "name",
    "previous_observed_close",
    "prev_close", "close",
    "reference_gap_pct",
    "daily_return_pct",
    "direct_return_pct",
    "volume", "gap_days"
]

print("\n===== 기준가격 차이 상위 30건 =====")

print(
    events[event_cols]
    .head(30)
    .round(4)
    .to_string(index=False)
)

events.to_csv(
    OUT / "step2_reference_price_check.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 7. 종목별 기준가격 차이 발생 횟수 =====")

event_summary = (
    events.groupby(["code", "name"])
    .agg(
        n_events=("date", "size"),
        max_reference_gap=(
            "abs_reference_gap", "max"
        )
    )
    .reset_index()
    .sort_values(
        "max_reference_gap",
        ascending=False
    )
)

print(
    event_summary.round(4).to_string(index=False)
)

print("\n===== 점검 완료 =====")
print("저장 위치:", OUT)

