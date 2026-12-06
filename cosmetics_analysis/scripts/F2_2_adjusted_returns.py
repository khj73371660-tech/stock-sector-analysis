
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "cosmetics_analysis"

# ======================================
# 1. 기존 이벤트 패널 불러오기
# ======================================

panel = pd.read_parquet(
    OUT / "data/F2_2_event_panel.parquet"
)

panel["code"] = (
    panel["code"].astype(str).str.zfill(6)
)

panel["date"] = pd.to_datetime(
    panel["date"]
).dt.normalize()

print("기존 유효 이벤트:", panel["event_id"].nunique())


# ======================================
# 2. 전체 시장 주가 자료
# ======================================

price = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "code", "market", "sector",
        "close", "prev_close", "volume",
        "mktcap_100mn"
    ]
)

price["code"] = (
    price["code"].astype(str).str.zfill(6)
)

price["date"] = pd.to_datetime(
    price["date"]
).dt.normalize()

price["market"] = (
    price["market"].astype(str).str.strip()
)

price["sector"] = (
    price["sector"].astype(str).str.strip()
)

price = price[
    price["market"].isin(["코스피", "코스닥"])
].copy()

price = (
    price.sort_values(["code", "date"])
    .drop_duplicates(["code", "date"], keep="last")
)

for col in [
    "close", "prev_close",
    "volume", "mktcap_100mn"
]:
    price[col] = pd.to_numeric(
        price[col], errors="coerce"
    )

price["lag_cap"] = (
    price.groupby("code")["mktcap_100mn"]
    .shift(1)
)

price["lag_date"] = (
    price.groupby("code")["date"].shift(1)
)

calendar = pd.DatetimeIndex(
    price["date"].unique()
).sort_values()

previous_dates = pd.Series(
    calendar[:-1],
    index=calendar[1:]
)

price["previous_market_date"] = (
    price["date"].map(previous_dates)
)

price["daily_return"] = (
    price["close"] / price["prev_close"] - 1
)

valid = (
    np.isfinite(price["daily_return"])
    & (price["daily_return"].abs() <= 0.300001)
    & (price["close"] > 0)
    & (price["prev_close"] > 0)
    & (price["volume"] > 0)
    & np.isfinite(price["lag_cap"])
    & (price["lag_cap"] > 0)
    & price["lag_date"].eq(
        price["previous_market_date"]
    )
)

p = price.loc[valid].copy()

p["weighted_return"] = (
    p["daily_return"] * p["lag_cap"]
)

print("\n===== 시장수익률 구축 =====")
print("전체 시장 유효 자료:", len(p))


# ======================================
# 3. 시장별 수익률
# ======================================

market = (
    p.groupby(["date", "market"])
    .agg(
        market_weighted=("weighted_return", "sum"),
        market_cap=("lag_cap", "sum"),
        market_stocks=("code", "nunique")
    )
    .reset_index()
)

market["market_return_pct"] = (
    market["market_weighted"]
    / market["market_cap"] * 100
)

market.to_csv(
    OUT / "results/F2_2_market_daily_returns.csv",
    index=False,
    encoding="utf-8-sig"
)


# ======================================
# 4. 화장품 업종 수익률
# ======================================

preferred = [
    "002795", "00279K",
    "051905", "090435"
]

cos = p[
    p["sector"].eq("화장품")
    & ~p["code"].isin(preferred)
].copy()

sector = (
    cos.groupby("date")
    .agg(
        sector_weighted=("weighted_return", "sum"),
        sector_cap=("lag_cap", "sum"),
        sector_stocks=("code", "nunique")
    )
    .reset_index()
)

sector["sector_return_pct"] = (
    sector["sector_weighted"]
    / sector["sector_cap"] * 100
)

sector.to_csv(
    OUT / "results/F2_2_sector_daily_returns.csv",
    index=False,
    encoding="utf-8-sig"
)


# ======================================
# 5. 이벤트와 시장 자료 결합
# ======================================

stock_info = price[[
    "code", "date", "market", "sector"
]].copy()

panel = panel.merge(
    stock_info,
    on=["code", "date"],
    how="left",
    validate="many_to_one"
)

panel = panel.merge(
    market,
    on=["date", "market"],
    how="left",
    validate="many_to_one"
)

panel = panel.merge(
    sector,
    on="date",
    how="left",
    validate="many_to_one"
)

# 시장 및 업종 평균에서
# 분석 대상 종목 자신의 기여분 제외

own = p[[
    "code", "date",
    "lag_cap", "weighted_return"
]].rename(columns={
    "lag_cap": "own_cap",
    "weighted_return": "own_weighted"
})

panel = panel.merge(
    own,
    on=["code", "date"],
    how="left",
    validate="many_to_one"
)

own_cap = panel["own_cap"].fillna(0)
own_weighted = panel["own_weighted"].fillna(0)

market_denom = panel["market_cap"] - own_cap

panel["market_benchmark_pct"] = (
    (
        panel["market_weighted"] - own_weighted
    ) / market_denom * 100
).where(market_denom > 0)

in_cosmetics = panel["sector"].eq("화장품")

sector_own_cap = own_cap.where(
    in_cosmetics, 0
)

sector_own_weighted = own_weighted.where(
    in_cosmetics, 0
)

sector_denom = (
    panel["sector_cap"] - sector_own_cap
)

panel["sector_benchmark_pct"] = (
    (
        panel["sector_weighted"]
        - sector_own_weighted
    ) / sector_denom * 100
).where(sector_denom > 0)

panel["market_AR"] = (
    panel["daily_return_pct"]
    - panel["market_benchmark_pct"]
)

panel["sector_AR"] = (
    panel["daily_return_pct"]
    - panel["sector_benchmark_pct"]
)

panel["valid_benchmark"] = (
    np.isfinite(panel["market_AR"])
    & np.isfinite(panel["sector_AR"])
    & panel["sector"].eq("화장품")
)

# 전후 21거래일 모두 유효한 사례 유지

valid_events = (
    panel.groupby("event_id")["valid_benchmark"]
    .all()
)

keep = valid_events[valid_events].index

panel = panel[
    panel["event_id"].isin(keep)
].copy()

panel = panel.sort_values(
    ["event_id", "event_day"]
)

print("\n===== 시장 및 업종 보정 표본 =====")
print("최종 이벤트:", panel["event_id"].nunique())
print("최종 종목:", panel["code"].nunique())
print("패널 행 수:", len(panel))
print(
    "추정치 확보 이벤트:",
    panel.loc[
        panel["valid_surprise"].eq(True),
        "event_id"
    ].nunique()
)

if panel.empty:
    raise ValueError("유효한 비교수익률 표본이 없습니다.")


# ======================================
# 6. 초과수익률 및 누적초과수익률
# ======================================

for kind in ["market", "sector"]:

    ar = f"{kind}_AR"
    car = f"{kind}_CAR"

    panel[car] = (
        panel.groupby("event_id")[ar]
        .cumsum()
    )

    baseline = (
        panel.loc[
            panel["event_day"].eq(-1),
            ["event_id", car]
        ]
        .set_index("event_id")[car]
    )

    panel[f"{kind}_CAR_relative"] = (
        panel[car]
        - panel["event_id"].map(baseline)
    )

panel.to_parquet(
    OUT / "data/F2_2_adjusted_panel.parquet",
    index=False
)


# ======================================
# 7. 상대 거래일별 결과
# ======================================

daily = (
    panel.groupby("event_day")
    .agg(
        events=("event_id", "nunique"),
        raw_mean=("daily_return_pct", "mean"),
        raw_median=("daily_return_pct", "median"),
        raw_abs=(
            "daily_return_pct",
            lambda x: x.abs().mean()
        ),
        raw_cumulative=("relative_return_pct", "mean"),
        market_mean=("market_AR", "mean"),
        market_median=("market_AR", "median"),
        market_abs=(
            "market_AR",
            lambda x: x.abs().mean()
        ),
        market_CAR=("market_CAR_relative", "mean"),
        market_median_CAR=(
            "market_CAR_relative", "median"
        ),
        sector_mean=("sector_AR", "mean"),
        sector_median=("sector_AR", "median"),
        sector_abs=(
            "sector_AR",
            lambda x: x.abs().mean()
        ),
        sector_CAR=("sector_CAR_relative", "mean"),
        sector_median_CAR=(
            "sector_CAR_relative", "median"
        )
    )
    .reset_index()
)

print("\n===== 상대 거래일별 초과수익률 =====")

print(
    daily.round(4).to_string(index=False)
)


# ======================================
# 8. 구간별 누적초과수익률
# ======================================

windows = {
    "관측 이전 10일": (-10, -1),
    "관측 당일": (0, 0),
    "관측일~1일": (0, 1),
    "관측일~3일": (0, 3),
    "관측일~5일": (0, 5),
    "관측일~10일": (0, 10),
    "관측 이후 1~3일": (1, 3),
    "관측 이후 4~10일": (4, 10)
}

summary = []

samples = {
    "전체": panel,
    "관측 간격 1일": panel[
        panel["gap_days"].eq(1)
    ],
    "관측 간격 3일 이내": panel[
        panel["gap_days"].le(3)
    ],
    "관측일과 반응일 동일": panel[
        panel["alignment_gap_days"].eq(0)
    ]
}

for sample, g in samples.items():

    for label, (start, end) in windows.items():

        w = g[
            g["event_day"].between(start, end)
        ]

        if w.empty:
            continue

        result = w.groupby("event_id").agg(
            raw_return=(
                "daily_return_pct",
                lambda x: (
                    np.prod(1 + x / 100) - 1
                ) * 100
            ),
            market_CAR=("market_AR", "sum"),
            sector_CAR=("sector_AR", "sum")
        )

        summary.append({
            "sample": sample,
            "window": label,
            "events": len(result),
            "raw_mean": result["raw_return"].mean(),
            "raw_median": result["raw_return"].median(),
            "market_mean": result["market_CAR"].mean(),
            "market_median": result["market_CAR"].median(),
            "sector_mean": result["sector_CAR"].mean(),
            "sector_median": result["sector_CAR"].median(),
            "market_positive_pct": (
                result["market_CAR"] > 0
            ).mean() * 100,
            "sector_positive_pct": (
                result["sector_CAR"] > 0
            ).mean() * 100
        })

summary = pd.DataFrame(summary)

print("\n===== 구간별 누적초과수익률 =====")

print(
    summary.round(4).to_string(index=False)
)


# ======================================
# 9. 주가 반응 크기 비교
# ======================================

print("\n===== 시장 보정 후 절대 초과수익률 상위 =====")

print(
    daily.sort_values(
        "market_abs", ascending=False
    )[[
        "event_day", "raw_abs",
        "market_abs", "sector_abs"
    ]].head(10).round(4).to_string(index=False)
)

print("\n===== 업종 보정 후 절대 초과수익률 상위 =====")

print(
    daily.sort_values(
        "sector_abs", ascending=False
    )[[
        "event_day", "raw_abs",
        "market_abs", "sector_abs"
    ]].head(10).round(4).to_string(index=False)
)


# ======================================
# 10. 관측 이전과 이후 반응 크기
# ======================================

panel["phase"] = np.select(
    [
        panel["event_day"] < 0,
        panel["event_day"] == 0,
        panel["event_day"].between(1, 3),
        panel["event_day"].between(4, 10)
    ],
    [
        "관측 이전 10일",
        "관측 당일",
        "관측 이후 1~3일",
        "관측 이후 4~10일"
    ],
    default="기타"
)

phase = (
    panel.groupby("phase")
    .agg(
        events=("event_id", "nunique"),
        observations=("event_day", "size"),
        raw_abs=(
            "daily_return_pct",
            lambda x: x.abs().mean()
        ),
        market_abs=(
            "market_AR",
            lambda x: x.abs().mean()
        ),
        sector_abs=(
            "sector_AR",
            lambda x: x.abs().mean()
        )
    )
    .reset_index()
)

print("\n===== 관측 전후 평균 절대 수익률 비교 =====")

print(
    phase.round(4).to_string(index=False)
)


# ======================================
# 11. 결과 저장
# ======================================

for name, table in [
    ("adjusted_daily_summary", daily),
    ("adjusted_window_summary", summary),
    ("adjusted_phase_summary", phase)
]:

    table.to_csv(
        OUT / f"results/F2_2_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n===== F2-2 시장 및 업종 보정 분석 완료 =====")
