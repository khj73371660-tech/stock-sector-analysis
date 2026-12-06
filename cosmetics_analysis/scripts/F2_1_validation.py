
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path.home() / "stock_project/cosmetics_analysis"

df = pd.read_parquet(
    OUT / "data/cosmetics_earnings_adjusted.parquet"
)

df["code"] = df["code"].astype(str).str.zfill(6)

df["folder_date"] = pd.to_datetime(
    df["folder_date"], errors="coerce"
)

df["reaction_date"] = pd.to_datetime(
    df["reaction_date"], errors="coerce"
)

preferred = [
    "002795",
    "00279K",
    "051905",
    "090435"
]

print("전체 후보:", len(df))
print("전체 종목:", df["code"].nunique())

# ======================================
# 1. 우선주 제외
# ======================================

pref = df[df["code"].isin(preferred)]

print("\n===== 우선주 제외 =====")
print("제외 종목:", pref["code"].nunique())
print("제외 건수:", len(pref))

df = df[~df["code"].isin(preferred)].copy()

print("제외 후 후보:", len(df))
print("제외 후 종목:", df["code"].nunique())


# ======================================
# 2. 동일 종목·분기 중복 확인
# ======================================

duplicates = df[
    df.duplicated(
        ["code", "period"],
        keep=False
    )
].sort_values(
    ["code", "period", "folder_date"]
)

print("\n===== 동일 종목·분기 중복 =====")
print("중복 관련 행:", len(duplicates))

if len(duplicates) > 0:

    print(
        duplicates[[
            "code",
            "name",
            "period",
            "basis",
            "folder_date",
            "operating_profit"
        ]].to_string(index=False)
    )

duplicates.to_csv(
    OUT / "results/F2_1_duplicate_events.csv",
    index=False,
    encoding="utf-8-sig"
)

# 연결재무제표 우선, 최초 관측일 선택

df["consolidated"] = (
    df["basis"].astype(str)
    .str.contains("연결", na=False)
)

df = (
    df.sort_values(
        ["code", "period",
         "consolidated", "folder_date"],
        ascending=[True, True, False, True]
    )
    .drop_duplicates(
        ["code", "period"],
        keep="first"
    )
    .copy()
)

print("중복 정리 후:", len(df))


# ======================================
# 3. 실적 발표 후보 유효성
# ======================================

df["operating_profit"] = pd.to_numeric(
    df["operating_profit"],
    errors="coerce"
)

df["valid_actual"] = np.isfinite(
    df["operating_profit"]
)

print("\n===== 확정 영업이익 확보 여부 =====")

print(
    df["valid_actual"]
    .value_counts().to_string()
)

# 발표 후보 자체는 유지하고
# 영업이익 비교 가능 여부를 별도로 기록


# ======================================
# 4. 관측 간격 분류
# ======================================

df["gap_group"] = pd.cut(
    df["gap_days"],
    bins=[0, 1, 3, 5, np.inf],
    labels=[
        "1일",
        "2~3일",
        "4~5일",
        "6일 이상"
    ]
)

gap_summary = (
    df.groupby(
        "gap_group",
        observed=False
    )
    .agg(
        events=("code", "size"),
        stocks=("code", "nunique")
    )
    .reset_index()
)

gap_summary["share_pct"] = (
    gap_summary["events"] / len(df) * 100
)

print("\n===== 관측 간격별 분포 =====")

print(
    gap_summary.round(4)
    .to_string(index=False)
)


# ======================================
# 5. 종목명 통일
# ======================================

latest_names = (
    df.sort_values("folder_date")
    .drop_duplicates("code", keep="last")
    .set_index("code")["name"]
)

df["latest_name"] = df["code"].map(
    latest_names
)

stock_summary = (
    df.groupby(["code", "latest_name"])
    .agg(
        events=("period", "size"),
        quarters=("period", "nunique"),
        valid_actuals=("valid_actual", "sum"),
        valid_estimates=("has_valid_estimate", "sum"),
        first_event=("folder_date", "min"),
        last_event=("folder_date", "max"),
        mean_gap=("gap_days", "mean")
    )
    .reset_index()
    .sort_values(
        ["events", "code"],
        ascending=[False, True]
    )
)

print("\n===== 종목코드 기준 실적 발표 후보 =====")

print(
    stock_summary
    .to_string(index=False)
)


# ======================================
# 6. 월별·분기별 발생 건수
# ======================================

df["event_month"] = (
    df["folder_date"].dt.strftime("%Y-%m")
)

monthly = (
    df.groupby("event_month")
    .size()
    .rename("events")
    .reset_index()
)

quarterly = (
    df.groupby("period")
    .size()
    .rename("events")
    .reset_index()
)

print("\n===== 월별 실적 최초 관측 건수 =====")

print(monthly.to_string(index=False))

print("\n===== 실적 대상 분기별 건수 =====")

print(quarterly.to_string(index=False))


# ======================================
# 7. 후속 분석 가능 표본 확인
# ======================================

# 발표 전후 가격 자료 확보 여부

price_cols = [
    f"close_{i:+d}" if i >= 0
    else f"close_{i}"
    for i in range(-10, 11)
]

missing_cols = [
    c for c in price_cols
    if c not in df.columns
]

if missing_cols:

    print("\n가격 열 이름 확인 필요:", missing_cols)

    print([
        c for c in df.columns
        if c.startswith("close_")
    ])

else:

    prices = df[price_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    df["complete_price_window"] = (
        np.isfinite(prices)
        & (prices > 0)
    ).all(axis=1)

# 사전 추정치와 실제 영업이익 비교 가능

df["valid_surprise"] = (
    df["has_valid_estimate"].eq(True)
    & df["valid_actual"]
    & np.isfinite(
        pd.to_numeric(
            df["estimated_profit"],
            errors="coerce"
        )
    )
)

print("\n===== 후속 분석 후보 =====")

print("최종 발표 후보:", len(df))
print("종목 수:", df["code"].nunique())
print("확정 영업이익 확보:", df["valid_actual"].sum())
print("유효 사전 추정치 확보:", df["valid_surprise"].sum())
print("주가 반응일 확보:", df["reaction_date"].notna().sum())

if "complete_price_window" in df.columns:

    print(
        "전후 10일 가격 완비:",
        df["complete_price_window"].sum()
    )

    print(
        "가격 완비 및 추정치 확보:",
        (
            df["complete_price_window"]
            & df["valid_surprise"]
        ).sum()
    )

print("\n===== 주가 반응일 정렬 간격 =====")

print(
    df["alignment_gap_days"]
    .describe().to_string()
)


# ======================================
# 8. 최종 결과 저장
# ======================================

df.to_parquet(
    OUT / "data/F2_1_final_events.parquet",
    index=False
)

df.to_csv(
    OUT / "results/F2_1_final_events.csv",
    index=False,
    encoding="utf-8-sig"
)

for name, table in [
    ("gap_summary", gap_summary),
    ("final_stock_summary", stock_summary),
    ("monthly_events", monthly),
    ("quarterly_events", quarterly)
]:

    table.to_csv(
        OUT / f"results/F2_1_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n===== F2-1 최종 후보 구축 완료 =====")
