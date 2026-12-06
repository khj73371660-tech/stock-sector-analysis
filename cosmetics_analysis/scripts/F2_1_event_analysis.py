
import pandas as pd
from pathlib import Path

OUT = Path.home() / "stock_project/cosmetics_analysis"

df = pd.read_parquet(
    OUT / "data/cosmetics_earnings_estimates.parquet"
)

df["code"] = df["code"].astype(str).str.zfill(6)

df["folder_date"] = pd.to_datetime(
    df["folder_date"], errors="coerce"
)

print("===== 전체 실적 변동 후보 =====")
print("전체 건수:", len(df))
print("종목 수:", df["code"].nunique())
print("최초 관측일:", df["folder_date"].min())
print("최종 관측일:", df["folder_date"].max())

# 1. 실적 변동 유형별 분류

event_summary = (
    df.groupby("event_type", dropna=False)
    .agg(
        events=("code", "size"),
        stocks=("code", "nunique")
    )
    .reset_index()
)

event_summary["share_pct"] = (
    event_summary["events"] / len(df) * 100
)

print("\n===== 실적 변동 유형별 건수 =====")

print(
    event_summary.round(4)
    .to_string(index=False)
)

# 2. 추정치와 확정치의 상태 변화

print("\n===== 추정치 상태 변화 =====")

transition = pd.crosstab(
    df["previous_estimate"],
    df["is_estimate"],
    dropna=False
)

print(transition.to_string())

# 3. 종목별 실적 변동 횟수

stock_summary = (
    df.groupby(["code", "name", "event_type"])
    .size()
    .unstack(fill_value=0)
)

stock_summary["total_events"] = (
    stock_summary.sum(axis=1)
)

stock_summary = stock_summary.sort_values(
    "total_events", ascending=False
)

print("\n===== 종목별 실적 변동 횟수 =====")
print(stock_summary.to_string())

# 4. 실적 대상 분기별 변동 횟수

quarter_summary = (
    df.groupby(["period", "event_type"])
    .size()
    .unstack(fill_value=0)
)

quarter_summary["total_events"] = (
    quarter_summary.sum(axis=1)
)

print("\n===== 실적 대상 분기별 변동 횟수 =====")
print(quarter_summary.to_string())

# 5. 실적 변동 관측 간격

print("\n===== 실적 변동 관측 간격 =====")
print(df["gap_days"].describe().to_string())

# 6. 유효한 사전 추정치 확보 여부

print("\n===== 사전 추정치 확보 여부 =====")

print(
    pd.crosstab(
        df["event_type"],
        df["has_valid_estimate"],
        dropna=False
    ).to_string()
)

# 7. 실적 변동 사례

cols = [
    "folder_date",
    "code",
    "name",
    "period",
    "basis",
    "event_type",
    "previous_estimate",
    "is_estimate",
    "previous_operating_profit",
    "operating_profit",
    "gap_days"
]

print("\n===== 유형별 대표 사례 =====")

for event_type, sample in df.groupby("event_type"):

    print(f"\n--- {event_type} ---")

    print(
        sample.sort_values("folder_date")
        .head(5)[cols]
        .to_string(index=False)
    )

# 8. 결과 저장

event_summary.to_csv(
    OUT / "results/F2_1_event_type_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

stock_summary.to_csv(
    OUT / "results/F2_1_stock_event_counts.csv",
    encoding="utf-8-sig"
)

quarter_summary.to_csv(
    OUT / "results/F2_1_quarter_event_counts.csv",
    encoding="utf-8-sig"
)

print("\n===== F2-1 실적 변동 유형 분석 저장 완료 =====")
