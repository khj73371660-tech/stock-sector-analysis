
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "cosmetics_analysis"

# ======================================
# 1. 기존 분석 자료 불러오기
# ======================================

panel = pd.read_parquet(
    OUT / "data/F2_2_adjusted_panel.parquet"
)

panel = panel.sort_values(
    ["event_id", "event_day"]
).copy()

print("전체 보정 이벤트:", panel["event_id"].nunique())

# ======================================
# 2. 유효 추정치 표본 추출
# ======================================

panel = panel[
    panel["valid_surprise"].eq(True)
].copy()

for col in [
    "estimated_profit",
    "operating_profit"
]:
    panel[col] = pd.to_numeric(
        panel[col], errors="coerce"
    )

panel = panel[
    np.isfinite(panel["estimated_profit"])
    & np.isfinite(panel["operating_profit"])
].copy()

events = (
    panel.drop_duplicates("event_id")
    .copy()
)

events["estimate_error"] = (
    events["operating_profit"]
    - events["estimated_profit"]
)

events["surprise_group"] = np.select(
    [
        events["estimate_error"] > 0,
        events["estimate_error"] < 0
    ],
    [
        "추정치 상회",
        "추정치 하회"
    ],
    default="추정치 일치"
)

# 대칭 실적 오차율
# 음수: 추정치 하회
# 양수: 추정치 상회

denom = (
    events["operating_profit"].abs()
    + events["estimated_profit"].abs()
)

events["signed_surprise_pct"] = (
    200 * events["estimate_error"]
    / denom.replace(0, np.nan)
).fillna(0)

events["absolute_surprise_pct"] = (
    events["signed_surprise_pct"].abs()
)

print("\n===== 유효 실적 추정치 표본 =====")
print("이벤트 수:", len(events))
print("종목 수:", events["code"].nunique())

# ======================================
# 3. 집단별 실적 특성
# ======================================

group_summary = (
    events.groupby("surprise_group")
    .agg(
        events=("event_id", "nunique"),
        stocks=("code", "nunique"),
        mean_estimate=("estimated_profit", "mean"),
        mean_actual=("operating_profit", "mean"),
        mean_error=("estimate_error", "mean"),
        median_error=("estimate_error", "median"),
        mean_surprise=("signed_surprise_pct", "mean"),
        median_surprise=("signed_surprise_pct", "median"),
        median_absolute_surprise=(
            "absolute_surprise_pct", "median"
        )
    )
    .reset_index()
)

group_summary["event_pct"] = (
    group_summary["events"] / len(events) * 100
)

print("\n===== 실적 상회·하회 집단 =====")

print(
    group_summary.round(4).to_string(index=False)
)

# ======================================
# 4. 이벤트 분류와 주가 자료 결합
# ======================================

panel = panel.drop(
    columns=[
        "surprise_group",
        "estimate_error",
        "signed_surprise_pct",
        "absolute_surprise_pct"
    ],
    errors="ignore"
)

panel = panel.merge(
    events[[
        "event_id",
        "surprise_group",
        "estimate_error",
        "signed_surprise_pct",
        "absolute_surprise_pct"
    ]],
    on="event_id",
    how="inner",
    validate="many_to_one"
)

# ======================================
# 5. 상대 거래일별 수익률
# ======================================

daily = (
    panel.groupby([
        "surprise_group", "event_day"
    ])
    .agg(
        events=("event_id", "nunique"),
        raw_mean=("daily_return_pct", "mean"),
        raw_median=("daily_return_pct", "median"),
        raw_cumulative=("relative_return_pct", "mean"),
        raw_median_cumulative=(
            "relative_return_pct", "median"
        ),
        market_mean=("market_AR", "mean"),
        market_median=("market_AR", "median"),
        market_CAR=("market_CAR_relative", "mean"),
        market_median_CAR=(
            "market_CAR_relative", "median"
        ),
        sector_mean=("sector_AR", "mean"),
        sector_median=("sector_AR", "median"),
        sector_CAR=("sector_CAR_relative", "mean"),
        sector_median_CAR=(
            "sector_CAR_relative", "median"
        )
    )
    .reset_index()
)

print("\n===== 주요 거래일별 누적수익률 =====")

print(
    daily.loc[
        daily["event_day"].isin(
            [-10, -5, -4, -3, -1, 0, 1, 3, 5, 10]
        ),
        [
            "surprise_group",
            "event_day",
            "events",
            "raw_cumulative",
            "market_CAR",
            "sector_CAR",
            "market_median_CAR",
            "sector_median_CAR"
        ]
    ].round(4).to_string(index=False)
)

# ======================================
# 6. 구간별 수익률 비교
# ======================================

windows = {
    "관측 이전 10일": (-10, -1),
    "관측 이전 5일": (-5, -1),
    "관측 당일": (0, 0),
    "관측일~1일": (0, 1),
    "관측일~3일": (0, 3),
    "관측일~5일": (0, 5),
    "관측일~10일": (0, 10),
    "관측 이후 1~3일": (1, 3),
    "관측 이후 4~10일": (4, 10)
}

window_rows = []

for label, (start, end) in windows.items():

    w = panel[
        panel["event_day"].between(start, end)
    ]

    result = (
        w.groupby([
            "event_id", "surprise_group"
        ])
        .agg(
            code=("code", "first"),
            name=("name", "first"),
            reaction_date=("reaction_date", "first"),
            gap_days=("gap_days", "first"),
            alignment_gap_days=(
                "alignment_gap_days", "first"
            ),
            signed_surprise_pct=(
                "signed_surprise_pct", "first"
            ),
            raw_return=(
                "daily_return_pct",
                lambda x: (
                    np.prod(1 + x / 100) - 1
                ) * 100
            ),
            market_CAR=("market_AR", "sum"),
            sector_CAR=("sector_AR", "sum")
        )
        .reset_index()
    )

    result["window"] = label
    window_rows.append(result)

window_events = pd.concat(
    window_rows,
    ignore_index=True
)

window_summary = (
    window_events.groupby([
        "window", "surprise_group"
    ])
    .agg(
        events=("event_id", "nunique"),
        raw_mean=("raw_return", "mean"),
        raw_median=("raw_return", "median"),
        raw_positive_pct=(
            "raw_return",
            lambda x: (x > 0).mean() * 100
        ),
        market_mean=("market_CAR", "mean"),
        market_median=("market_CAR", "median"),
        market_std=("market_CAR", "std"),
        market_positive_pct=(
            "market_CAR",
            lambda x: (x > 0).mean() * 100
        ),
        sector_mean=("sector_CAR", "mean"),
        sector_median=("sector_CAR", "median"),
        sector_std=("sector_CAR", "std"),
        sector_positive_pct=(
            "sector_CAR",
            lambda x: (x > 0).mean() * 100
        )
    )
    .reset_index()
)

window_summary["window"] = pd.Categorical(
    window_summary["window"],
    categories=list(windows),
    ordered=True
)

window_summary = window_summary.sort_values(
    ["window", "surprise_group"]
)

print("\n===== 구간별 집단 수익률 비교 =====")

print(
    window_summary.round(4).to_string(index=False)
)

# ======================================
# 7. 추정치 상회와 하회 집단의 격차
# ======================================

gap_rows = []

for label in windows:

    w = window_events[
        window_events["window"].eq(label)
    ]

    beat = w[
        w["surprise_group"].eq("추정치 상회")
    ]

    miss = w[
        w["surprise_group"].eq("추정치 하회")
    ]

    if beat.empty or miss.empty:
        continue

    row = {
        "window": label,
        "beat_events": len(beat),
        "miss_events": len(miss)
    }

    for col in [
        "raw_return",
        "market_CAR",
        "sector_CAR"
    ]:

        row[f"{col}_mean_gap"] = (
            beat[col].mean()
            - miss[col].mean()
        )

        row[f"{col}_median_gap"] = (
            beat[col].median()
            - miss[col].median()
        )

    gap_rows.append(row)

gaps = pd.DataFrame(gap_rows)

print("\n===== 추정치 상회 - 하회 수익률 격차 =====")

print(
    gaps.round(4).to_string(index=False)
)

# ======================================
# 8. 종목별 추정치 확보 현황
# ======================================

stock_summary = (
    events.groupby([
        "code", "surprise_group"
    ])
    .size()
    .unstack(fill_value=0)
)

stock_summary["전체"] = (
    stock_summary.sum(axis=1)
)

latest_names = (
    events.sort_values("reaction_date")
    .drop_duplicates("code", keep="last")
    .set_index("code")["name"]
)

stock_summary.insert(
    0,
    "name",
    stock_summary.index.map(latest_names)
)

stock_summary = (
    stock_summary.sort_values(
        "전체", ascending=False
    ).reset_index()
)

print("\n===== 종목별 실적 이벤트 분포 =====")

print(
    stock_summary.to_string(index=False)
)

# ======================================
# 9. 대표 사례 확인
# ======================================

case = window_events[
    window_events["window"].eq("관측일~10일")
].copy()

case = case.merge(
    events[[
        "event_id",
        "period",
        "estimated_profit",
        "operating_profit"
    ]],
    on="event_id",
    how="left",
    validate="one_to_one"
)

case_cols = [
    "code",
    "name",
    "period",
    "reaction_date",
    "surprise_group",
    "estimated_profit",
    "operating_profit",
    "signed_surprise_pct",
    "raw_return",
    "market_CAR",
    "sector_CAR"
]

print("\n===== 업종 CAR 상위 10건 =====")

print(
    case.nlargest(
        10, "sector_CAR"
    )[case_cols].round(4).to_string(index=False)
)

print("\n===== 업종 CAR 하위 10건 =====")

print(
    case.nsmallest(
        10, "sector_CAR"
    )[case_cols].round(4).to_string(index=False)
)

# ======================================
# 10. 결과 저장
# ======================================

events.to_parquet(
    OUT / "data/F2_3_surprise_events.parquet",
    index=False
)

panel.to_parquet(
    OUT / "data/F2_3_surprise_panel.parquet",
    index=False
)

for name, df in [
    ("group_summary", group_summary),
    ("daily_summary", daily),
    ("window_events", window_events),
    ("window_summary", window_summary),
    ("group_gaps", gaps),
    ("stock_summary", stock_summary),
    ("representative_cases", case)
]:

    df.to_csv(
        OUT / f"results/F2_3_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n===== F2-3 기초 분석 완료 =====")
