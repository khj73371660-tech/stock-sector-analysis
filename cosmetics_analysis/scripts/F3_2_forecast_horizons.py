
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

history = pd.read_parquet(
    DATA / "F3_2_forecast_history.parquet"
)

history["forecast_date"] = pd.to_datetime(
    history["forecast_date"]
)

history["actual_date"] = pd.to_datetime(
    history["actual_date"]
)

HORIZONS = [90, 60, 30, 14, 7, 0]
TOLERANCE = 14

# ==========================================
# 1. 시점별 추정치 추출
# ==========================================

rows = []

for event_id, group in history.groupby(
    "forecast_event_id"
):

    group = group.sort_values("forecast_date")
    actual_date = group["actual_date"].iloc[0]

    for horizon in HORIZONS:

        target_date = actual_date - pd.Timedelta(
            days=max(horizon, 1)
        )

        available = group.loc[
            group["forecast_date"] <= target_date
        ]

        if available.empty:
            continue

        selected = available.iloc[-1].copy()

        gap = (
            target_date - selected["forecast_date"]
        ).days

        if gap > TOLERANCE:
            continue

        selected["horizon"] = horizon
        selected["target_date"] = target_date
        selected["matching_gap"] = gap

        rows.append(selected)

matched = pd.DataFrame(rows)

# ==========================================
# 2. 시점별 표본 확보 현황
# ==========================================

total_events = history[
    "forecast_event_id"
].nunique()

coverage = (
    matched.groupby("horizon")
    .agg(
        events=("forecast_event_id", "nunique"),
        stocks=("code", "nunique"),
        mean_matching_gap=("matching_gap", "mean"),
        max_matching_gap=("matching_gap", "max"),
        mean_days_before=("days_before", "mean")
    )
    .reindex(HORIZONS)
    .reset_index()
)

coverage["coverage_pct"] = (
    coverage["events"] / total_events * 100
)

print("===== 시점별 추정치 확보 현황 =====")
print(coverage.to_string(index=False))

# ==========================================
# 3. 균형 표본 구축
# ==========================================

counts = (
    matched.groupby("forecast_event_id")[
        "horizon"
    ].nunique()
)

balanced_ids = counts.loc[
    counts == len(HORIZONS)
].index

balanced = matched.loc[
    matched["forecast_event_id"].isin(
        balanced_ids
    )
].copy()

print("\n===== 균형 표본 =====")
print("전체 이벤트:", total_events)
print("균형 표본 이벤트:", len(balanced_ids))
print("균형 표본 종목:", balanced["code"].nunique())
print(
    "균형 표본 비율:",
    len(balanced_ids) / total_events * 100
)

# ==========================================
# 4. 시점별 추정 오차 비교
# ==========================================

def summarize(data):

    result = (
        data.groupby("horizon")
        .agg(
            events=("forecast_event_id", "nunique"),
            stocks=("code", "nunique"),
            MAE=("absolute_error", "mean"),
            median_AE=("absolute_error", "median"),
            mean_sAPE=("sAPE", "mean"),
            median_sAPE=("sAPE", "median"),
            std_sAPE=("sAPE", "std"),
            mean_error=("error", "mean")
        )
        .reindex(HORIZONS)
        .reset_index()
    )

    return result

all_summary = summarize(matched)
balanced_summary = summarize(balanced)

print("\n===== 전체 가용 표본 시점별 오차 =====")
print(all_summary.to_string(index=False))

print("\n===== 균형 표본 시점별 오차 =====")
print(balanced_summary.to_string(index=False))

# ==========================================
# 5. 동일 이벤트 내 오차 개선 여부
# ==========================================

matrix = balanced.pivot(
    index="forecast_event_id",
    columns="horizon",
    values="sAPE"
).reindex(columns=HORIZONS)

comparison_rows = []

pairs = [
    (90, 60),
    (60, 30),
    (30, 14),
    (14, 7),
    (7, 0),
    (90, 0),
    (60, 0),
    (30, 0)
]

for start, end in pairs:

    change = matrix[start] - matrix[end]

    improved = change > 1e-9
    worsened = change < -1e-9
    unchanged = change.abs() <= 1e-9

    comparison_rows.append({
        "start_horizon": start,
        "end_horizon": end,
        "events": len(change),
        "mean_improvement": change.mean(),
        "median_improvement": change.median(),
        "improved": improved.sum(),
        "worsened": worsened.sum(),
        "unchanged": unchanged.sum(),
        "improved_pct": improved.mean() * 100,
        "worsened_pct": worsened.mean() * 100,
        "unchanged_pct": unchanged.mean() * 100
    })

comparison = pd.DataFrame(comparison_rows)

print("\n===== 구간별 추정 오차 개선 여부 =====")
print(comparison.to_string(index=False))

# ==========================================
# 6. 이벤트별 90일 전과 직전 비교
# ==========================================

first = balanced.loc[
    balanced["horizon"] == 90,
    [
        "forecast_event_id", "code",
        "stock_name", "period", "actual_profit",
        "forecast_profit", "forecast_date", "sAPE"
    ]
].rename(columns={
    "forecast_profit": "forecast_90",
    "forecast_date": "forecast_date_90",
    "sAPE": "sAPE_90"
})

last = balanced.loc[
    balanced["horizon"] == 0,
    [
        "forecast_event_id", "forecast_profit",
        "forecast_date", "sAPE"
    ]
].rename(columns={
    "forecast_profit": "forecast_final",
    "forecast_date": "forecast_date_final",
    "sAPE": "sAPE_final"
})

event_comparison = first.merge(
    last,
    on="forecast_event_id",
    validate="one_to_one"
)

event_comparison["forecast_change"] = (
    event_comparison["forecast_final"]
    - event_comparison["forecast_90"]
)

event_comparison["sAPE_improvement"] = (
    event_comparison["sAPE_90"]
    - event_comparison["sAPE_final"]
)

event_comparison["result"] = np.select(
    [
        event_comparison["sAPE_improvement"] > 1e-9,
        event_comparison["sAPE_improvement"] < -1e-9
    ],
    ["개선", "악화"],
    default="동일"
)

cols = [
    "stock_name", "period", "actual_profit",
    "forecast_90", "forecast_final",
    "sAPE_90", "sAPE_final", "sAPE_improvement"
]

print("\n===== 추정 정확성 개선 상위 10건 =====")

print(
    event_comparison.sort_values(
        "sAPE_improvement", ascending=False
    )[cols].head(10).to_string(index=False)
)

print("\n===== 추정 정확성 악화 상위 10건 =====")

print(
    event_comparison.sort_values(
        "sAPE_improvement"
    )[cols].head(10).to_string(index=False)
)

# ==========================================
# 7. 종목별 추정 정확성 개선 비교
# ==========================================

event_comparison["improved"] = (
    event_comparison["result"] == "개선"
)

event_comparison["worsened"] = (
    event_comparison["result"] == "악화"
)

stock_summary = (
    event_comparison.groupby("code")
    .agg(
        name=("stock_name", "last"),
        events=("forecast_event_id", "size"),
        mean_sAPE_90=("sAPE_90", "mean"),
        mean_sAPE_final=("sAPE_final", "mean"),
        mean_improvement=("sAPE_improvement", "mean"),
        median_improvement=("sAPE_improvement", "median"),
        improved=("improved", "sum"),
        worsened=("worsened", "sum")
    )
    .reset_index()
)

stock_summary["improved_pct"] = (
    stock_summary["improved"]
    / stock_summary["events"] * 100
)

stock_summary = stock_summary.sort_values(
    "mean_improvement", ascending=False
)

print("\n===== 종목별 추정 정확성 개선 =====")
print(stock_summary.to_string(index=False))

# ==========================================
# 8. 결과 저장
# ==========================================

matched.to_parquet(
    DATA / "F3_2_all_matched_forecasts.parquet",
    index=False
)

balanced.to_parquet(
    DATA / "F3_2_balanced_forecasts.parquet",
    index=False
)

outputs = {
    "horizon_coverage": coverage,
    "all_horizon_summary": all_summary,
    "balanced_horizon_summary": balanced_summary,
    "horizon_improvement": comparison,
    "event_improvement": event_comparison,
    "stock_improvement": stock_summary
}

for name, table in outputs.items():

    table.to_csv(
        RESULTS / f"F3_2_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n===== F3-2 시점별 추정치 비교 저장 완료 =====")
