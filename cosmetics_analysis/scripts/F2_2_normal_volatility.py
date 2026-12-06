
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "cosmetics_analysis"

panel = pd.read_parquet(
    OUT / "data/F2_2_adjusted_panel.parquet"
)

events = pd.read_parquet(
    OUT / "data/F2_1_final_events.parquet"
)

price = pd.read_parquet(
    OUT / "data/cosmetics_price_history.parquet"
)

market = pd.read_csv(
    OUT / "results/F2_2_market_daily_returns.csv"
)

sector = pd.read_csv(
    OUT / "results/F2_2_sector_daily_returns.csv"
)

calendar = pd.DatetimeIndex(
    pd.to_datetime(
        pd.read_parquet(
            ROOT / "corrected/price_trading_days.parquet",
            columns=["date"]
        )["date"]
    ).dt.normalize().unique()
).sort_values()

for df in [panel, events, price]:
    df["code"] = df["code"].astype(str).str.zfill(6)

for df in [panel, price, market, sector]:
    df["date"] = pd.to_datetime(
        df["date"]
    ).dt.normalize()

for df in [panel, events]:
    df["reaction_date"] = pd.to_datetime(
        df["reaction_date"]
    ).dt.normalize()

price["folder_date"] = pd.to_datetime(
    price["folder_date"]
)

price = (
    price.sort_values(["code", "date", "folder_date"])
    .drop_duplicates(["code", "date"], keep="last")
    .copy()
)

for col in [
    "close", "prev_close", "volume", "mktcap_100mn"
]:
    price[col] = pd.to_numeric(
        price[col], errors="coerce"
    )

price["market"] = price["market"].astype(str).str.strip()
price["sector"] = price["sector"].astype(str).str.strip()

# ======================================
# 1. 평상시 수익률 계산
# ======================================

price["daily_return"] = (
    price["close"] / price["prev_close"] - 1
)

price["lag_cap"] = (
    price.groupby("code")["mktcap_100mn"].shift(1)
)

price["lag_date"] = (
    price.groupby("code")["date"].shift(1)
)

previous_dates = pd.Series(
    calendar[:-1],
    index=calendar[1:]
)

price["previous_market_date"] = (
    price["date"].map(previous_dates)
)

valid = (
    np.isfinite(price["daily_return"])
    & (price["daily_return"].abs() <= 0.300001)
    & (price["close"] > 0)
    & (price["prev_close"] > 0)
    & (price["volume"] > 0)
    & price["sector"].eq("화장품")
    & price["market"].isin(["코스피", "코스닥"])
)

price = price.loc[valid].copy()

price = price.merge(
    market,
    on=["date", "market"],
    how="left",
    validate="many_to_one"
)

price = price.merge(
    sector,
    on="date",
    how="left",
    validate="many_to_one"
)

# 비교수익률에서 자기 종목 기여분 제외

own_valid = (
    np.isfinite(price["lag_cap"])
    & (price["lag_cap"] > 0)
    & price["lag_date"].eq(
        price["previous_market_date"]
    )
)

own_cap = price["lag_cap"].where(own_valid, 0)
own_weighted = own_cap * price["daily_return"]

market_denom = price["market_cap"] - own_cap
sector_denom = price["sector_cap"] - own_cap

price["market_benchmark"] = (
    (price["market_weighted"] - own_weighted)
    / market_denom * 100
).where(market_denom > 0)

price["sector_benchmark"] = (
    (price["sector_weighted"] - own_weighted)
    / sector_denom * 100
).where(sector_denom > 0)

price["daily_return_pct"] = (
    price["daily_return"] * 100
)

price["market_AR"] = (
    price["daily_return_pct"]
    - price["market_benchmark"]
)

price["sector_AR"] = (
    price["daily_return_pct"]
    - price["sector_benchmark"]
)

price = price[
    np.isfinite(price["market_AR"])
    & np.isfinite(price["sector_AR"])
].copy()

# ======================================
# 2. 다른 실적 관측 주변 날짜 제외
# ======================================

excluded_dates = {}

for code, g in events.groupby("code"):

    dates = set()

    for d in g["reaction_date"].dropna():

        pos = calendar.searchsorted(d)

        if pos >= len(calendar):
            continue

        dates.update(
            calendar[
                max(0, pos - 10):
                min(len(calendar), pos + 11)
            ]
        )

    excluded_dates[code] = dates

price_groups = {
    code: g.copy()
    for code, g in price.groupby("code")
}

# ======================================
# 3. 이벤트별 평상시 변동 크기
# ======================================

baseline_rows = []

for event_id, g in panel.groupby("event_id"):

    first = g.iloc[0]

    code = first["code"]
    reaction_date = first["reaction_date"]

    pos = calendar.searchsorted(reaction_date)

    if pos < 60:
        continue

    normal_dates = calendar[pos-60:pos-20]

    if code not in price_groups:
        continue

    normal = price_groups[code]

    normal = normal[
        normal["date"].isin(normal_dates)
        & ~normal["date"].isin(
            excluded_dates.get(code, set())
        )
    ]

    if len(normal) < 20:
        continue

    baseline_rows.append({
        "event_id": event_id,
        "code": code,
        "name": first["name"],
        "normal_days": len(normal),
        "normal_raw_abs": (
            normal["daily_return_pct"].abs().mean()
        ),
        "normal_market_abs": (
            normal["market_AR"].abs().mean()
        ),
        "normal_sector_abs": (
            normal["sector_AR"].abs().mean()
        )
    })

baseline = pd.DataFrame(baseline_rows)

if baseline.empty:
    raise ValueError("평상시 비교 표본이 없습니다.")

matched = panel.merge(
    baseline.drop(columns=["code", "name"]),
    on="event_id",
    how="inner",
    validate="many_to_one"
)

print("===== 평상시 비교 표본 =====")
print("기존 이벤트:", panel["event_id"].nunique())
print("최종 비교 이벤트:", len(baseline))
print("최종 종목:", baseline["code"].nunique())
print("제외 이벤트:", panel["event_id"].nunique() - len(baseline))
print("평상시 평균 거래일:", baseline["normal_days"].mean())

print("\n===== 평상시 평균 절대 수익률 =====")

print(
    baseline[[
        "normal_raw_abs",
        "normal_market_abs",
        "normal_sector_abs"
    ]].mean().round(4).to_string()
)

# ======================================
# 4. 평상시 대비 주가 변동 크기
# ======================================

metrics = {
    "raw": "daily_return_pct",
    "market": "market_AR",
    "sector": "sector_AR"
}

for kind, col in metrics.items():

    matched[f"{kind}_abs"] = matched[col].abs()

    matched[f"{kind}_difference"] = (
        matched[f"{kind}_abs"]
        - matched[f"normal_{kind}_abs"]
    )

daily_rows = []

for day, g in matched.groupby("event_day"):

    row = {
        "event_day": day,
        "events": g["event_id"].nunique()
    }

    for kind in metrics:

        actual = g[f"{kind}_abs"].mean()
        normal = g[f"normal_{kind}_abs"].mean()

        row[f"{kind}_abs"] = actual
        row[f"{kind}_normal"] = normal

        row[f"{kind}_ratio"] = (
            actual / normal if normal > 0 else np.nan
        )

        row[f"{kind}_difference"] = actual - normal

    daily_rows.append(row)

daily = pd.DataFrame(daily_rows)

print("\n===== 상대 거래일별 평상시 대비 변동 =====")

print(
    daily.round(4).to_string(index=False)
)

# ======================================
# 5. 구간별 평상시 대비 변동
# ======================================

windows = {
    "관측 이전 10일": (-10, -1),
    "관측 당일": (0, 0),
    "관측 이후 1~3일": (1, 3),
    "관측 이후 4~10일": (4, 10)
}

phase_rows = []

for label, (start, end) in windows.items():

    g = matched[
        matched["event_day"].between(start, end)
    ]

    row = {
        "phase": label,
        "events": g["event_id"].nunique()
    }

    for kind in metrics:

        actual = g[f"{kind}_abs"].mean()
        normal = g[f"normal_{kind}_abs"].mean()

        row[f"{kind}_abs"] = actual
        row[f"{kind}_normal"] = normal
        row[f"{kind}_ratio"] = (
            actual / normal if normal > 0 else np.nan
        )

    phase_rows.append(row)

phase = pd.DataFrame(phase_rows)

print("\n===== 구간별 평상시 대비 변동 =====")

print(
    phase.round(4).to_string(index=False)
)

# ======================================
# 6. 결과 저장
# ======================================

for name, df in [
    ("normal_baseline", baseline),
    ("normal_daily_comparison", daily),
    ("normal_phase_comparison", phase)
]:

    df.to_csv(
        OUT / f"results/F2_2_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

matched.to_parquet(
    OUT / "data/F2_2_normal_matched_panel.parquet",
    index=False
)

print("\n===== F2-2 평상시 비교 분석 완료 =====")
