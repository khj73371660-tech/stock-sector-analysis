
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "cosmetics_analysis"

# ======================================
# 1. 기존 분석 자료 불러오기
# ======================================

events = pd.read_parquet(
    OUT / "data/F2_1_final_events.parquet"
)

price = pd.read_parquet(
    OUT / "data/cosmetics_price_history.parquet"
)

calendar_data = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=["date"]
)

for df in [events, price]:

    df["code"] = (
        df["code"].astype(str).str.zfill(6)
    )

events["folder_date"] = pd.to_datetime(
    events["folder_date"]
).dt.normalize()

events["reaction_date"] = pd.to_datetime(
    events["reaction_date"]
).dt.normalize()

price["date"] = pd.to_datetime(
    price["date"]
).dt.normalize()

price["folder_date"] = pd.to_datetime(
    price["folder_date"]
).dt.normalize()

calendar = pd.DatetimeIndex(
    pd.to_datetime(calendar_data["date"])
    .dt.normalize()
    .dropna()
    .unique()
).sort_values()

print("===== 분석 자료 =====")
print("실적 발표 후보:", len(events))
print("후보 종목:", events["code"].nunique())
print("화장품 주가 자료:", len(price))
print("전체 시장 거래일:", len(calendar))


# ======================================
# 2. 일별 수익률 계산
# ======================================

price = (
    price.sort_values(
        ["code", "date", "folder_date"]
    )
    .drop_duplicates(
        ["code", "date"],
        keep="last"
    )
    .copy()
)

for col in ["close", "prev_close", "volume"]:

    price[col] = pd.to_numeric(
        price[col],
        errors="coerce"
    )

price["daily_return"] = (
    price["close"] / price["prev_close"] - 1
)

price["valid_price"] = (
    np.isfinite(price["close"])
    & np.isfinite(price["prev_close"])
    & (price["close"] > 0)
    & (price["prev_close"] > 0)
)

price["valid_volume"] = (
    np.isfinite(price["volume"])
    & (price["volume"] > 0)
)

price["valid_return"] = (
    np.isfinite(price["daily_return"])
    & (price["daily_return"].abs() <= 0.300001)
)

price["valid_day"] = (
    price["valid_price"]
    & price["valid_volume"]
    & price["valid_return"]
)

price_lookup = price.set_index(
    ["code", "date"]
)

print("\n===== 주가 유효성 =====")
print("중복 정리 후:", len(price))
print("유효 거래 자료:", price["valid_day"].sum())
print(
    "30% 초과 수익률:",
    (price["daily_return"].abs() > 0.300001).sum()
)


# ======================================
# 3. 실적 발표 전후 거래일 결합
# ======================================

rows = []
audit = []

for idx, e in events.iterrows():

    event_id = (
        f'{e["code"]}_{e["period"]}_'
        f'{e["folder_date"]:%Y%m%d}'
    )

    reaction_date = e["reaction_date"]

    if pd.isna(reaction_date):

        audit.append({
            "event_id": event_id,
            "code": e["code"],
            "name": e["name"],
            "period": e["period"],
            "status": "반응일 없음"
        })

        continue

    pos = calendar.searchsorted(reaction_date)

    if (
        pos >= len(calendar)
        or calendar[pos] != reaction_date
    ):

        audit.append({
            "event_id": event_id,
            "code": e["code"],
            "name": e["name"],
            "period": e["period"],
            "status": "시장 거래일 불일치"
        })

        continue

    if pos < 10 or pos + 10 >= len(calendar):

        audit.append({
            "event_id": event_id,
            "code": e["code"],
            "name": e["name"],
            "period": e["period"],
            "status": "자료 기간 경계"
        })

        continue

    dates = calendar[pos-10:pos+11]

    keys = pd.MultiIndex.from_arrays(
        [
            [e["code"]] * len(dates),
            dates
        ],
        names=["code", "date"]
    )

    window = price_lookup.reindex(keys).copy()

    missing = int(window["close"].isna().sum())

    invalid_price = int(
        (~window["valid_price"].eq(True)).sum()
    )

    invalid_volume = int(
        (~window["valid_volume"].eq(True)).sum()
    )

    extreme = int(
        (window["daily_return"].abs() > 0.300001)
        .sum()
    )

    valid = window["valid_day"].eq(True)

    complete = bool(valid.all())

    if complete:
        status = "유효"
    elif missing > 0:
        status = "가격 자료 결측"
    elif invalid_price > 0:
        status = "가격 오류"
    elif invalid_volume > 0:
        status = "무거래일 포함"
    elif extreme > 0:
        status = "30% 초과 수익률"
    else:
        status = "기타 수익률 오류"

    audit.append({
        "event_id": event_id,
        "code": e["code"],
        "name": e["name"],
        "period": e["period"],
        "folder_date": e["folder_date"],
        "reaction_date": reaction_date,
        "gap_days": e["gap_days"],
        "valid_surprise": e["valid_surprise"],
        "missing_price_days": missing,
        "invalid_price_days": invalid_price,
        "invalid_volume_days": invalid_volume,
        "extreme_return_days": extreme,
        "valid_days": int(valid.sum()),
        "status": status
    })

    if not complete:
        continue

    returns = window["daily_return"].to_numpy(
        dtype=float
    )

    # Day -10의 직전 기준가격을 출발점으로 설정

    cumulative = (
        np.cumprod(1 + returns) - 1
    ) * 100

    # Day -1 종가 기준의 발표 이후 누적수익률

    base = np.prod(1 + returns[:10])

    relative = (
        np.cumprod(1 + returns) / base - 1
    ) * 100

    for j, day in enumerate(range(-10, 11)):

        rows.append({
            "event_id": event_id,
            "code": e["code"],
            "name": e["name"],
            "period": e["period"],
            "folder_date": e["folder_date"],
            "reaction_date": reaction_date,
            "date": dates[j],
            "event_day": day,
            "gap_days": e["gap_days"],
            "alignment_gap_days": e["alignment_gap_days"],
            "valid_surprise": e["valid_surprise"],
            "estimated_profit": e["estimated_profit"],
            "operating_profit": e["operating_profit"],
            "daily_return_pct": returns[j] * 100,
            "cumulative_return_pct": cumulative[j],
            "relative_return_pct": relative[j]
        })

audit = pd.DataFrame(audit)
panel = pd.DataFrame(rows)

audit.to_csv(
    OUT / "results/F2_2_event_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 실적 발표 후보 유효성 =====")
print(audit["status"].value_counts().to_string())

if panel.empty:
    raise ValueError("유효한 이벤트 표본이 없습니다.")

panel.to_parquet(
    OUT / "data/F2_2_event_panel.parquet",
    index=False
)

print("\n===== 최종 분석 표본 =====")
print("유효 이벤트:", panel["event_id"].nunique())
print("유효 종목:", panel["code"].nunique())
print("이벤트 패널 행 수:", len(panel))
print(
    "유효 사전 추정치 확보 이벤트:",
    panel.loc[
        panel["valid_surprise"].eq(True),
        "event_id"
    ].nunique()
)


# ======================================
# 4. 상대 거래일별 주가 반응
# ======================================

daily = (
    panel.groupby("event_day")
    .agg(
        events=("event_id", "nunique"),
        mean_daily=("daily_return_pct", "mean"),
        median_daily=("daily_return_pct", "median"),
        std_daily=("daily_return_pct", "std"),
        mean_absolute_daily=(
            "daily_return_pct",
            lambda x: x.abs().mean()
        ),
        positive_pct=(
            "daily_return_pct",
            lambda x: (x > 0).mean() * 100
        ),
        mean_cumulative=(
            "cumulative_return_pct", "mean"
        ),
        median_cumulative=(
            "cumulative_return_pct", "median"
        ),
        mean_relative=(
            "relative_return_pct", "mean"
        ),
        median_relative=(
            "relative_return_pct", "median"
        ),
        q25_relative=(
            "relative_return_pct",
            lambda x: x.quantile(0.25)
        ),
        q75_relative=(
            "relative_return_pct",
            lambda x: x.quantile(0.75)
        )
    )
    .reset_index()
)

print("\n===== 상대 거래일별 주가 반응 =====")

print(
    daily.round(4).to_string(index=False)
)


# ======================================
# 5. 구간별 누적수익률
# ======================================

periods = {
    "관측 이전 10일": (-10, -1),
    "관측 당일": (0, 0),
    "관측일~1일": (0, 1),
    "관측일~3일": (0, 3),
    "관측일~5일": (0, 5),
    "관측일~10일": (0, 10),
    "관측 이후 1~3일": (1, 3),
    "관측 이후 4~10일": (4, 10)
}

event_returns = []

for event_id, g in panel.groupby("event_id"):

    g = g.sort_values("event_day")
    first = g.iloc[0]

    result = {
        "event_id": event_id,
        "code": first["code"],
        "name": first["name"],
        "period": first["period"],
        "folder_date": first["folder_date"],
        "gap_days": first["gap_days"],
        "valid_surprise": first["valid_surprise"]
    }

    for label, (start, end) in periods.items():

        r = g.loc[
            g["event_day"].between(start, end),
            "daily_return_pct"
        ] / 100

        result[label] = (
            np.prod(1 + r) - 1
        ) * 100

    event_returns.append(result)

event_returns = pd.DataFrame(event_returns)

summary = []

for label in periods:

    r = event_returns[label]

    summary.append({
        "window": label,
        "events": len(r),
        "mean_return": r.mean(),
        "median_return": r.median(),
        "std_return": r.std(),
        "mean_absolute_return": r.abs().mean(),
        "positive_pct": (r > 0).mean() * 100
    })

summary = pd.DataFrame(summary)

print("\n===== 구간별 누적수익률 =====")

print(
    summary.round(4).to_string(index=False)
)


# ======================================
# 6. 관측 간격별 민감도 분석
# ======================================

samples = {
    "전체 표본": panel,
    "관측 간격 1일": panel[
        panel["gap_days"] == 1
    ],
    "관측 간격 3일 이내": panel[
        panel["gap_days"] <= 3
    ],
    "관측일과 반응일 동일": panel[
        panel["alignment_gap_days"] == 0
    ]
}

sensitivity = []

for label, g in samples.items():

    if g.empty:
        continue

    temp = (
        g.groupby("event_day")
        .agg(
            events=("event_id", "nunique"),
            mean_daily=("daily_return_pct", "mean"),
            median_daily=("daily_return_pct", "median"),
            mean_absolute_daily=(
                "daily_return_pct",
                lambda x: x.abs().mean()
            ),
            mean_relative=(
                "relative_return_pct", "mean"
            ),
            median_relative=(
                "relative_return_pct", "median"
            )
        )
        .reset_index()
    )

    temp["sample"] = label

    sensitivity.append(temp)

sensitivity = pd.concat(
    sensitivity,
    ignore_index=True
)

print("\n===== 관측 간격별 민감도 분석 =====")

print(
    sensitivity[
        sensitivity["event_day"].isin(
            [-10, -5, -1, 0, 1, 3, 5, 10]
        )
    ].round(4).to_string(index=False)
)


# ======================================
# 7. 주가 변동이 큰 시점 확인
# ======================================

print("\n===== 평균 절대 일별 수익률 상위 10일 =====")

print(
    daily.sort_values(
        "mean_absolute_daily",
        ascending=False
    )[
        [
            "event_day",
            "mean_daily",
            "median_daily",
            "mean_absolute_daily"
        ]
    ].head(10).round(4).to_string(index=False)
)


# ======================================
# 8. 결과 저장
# ======================================

for name, table in [
    ("daily_summary", daily),
    ("window_summary", summary),
    ("event_returns", event_returns),
    ("gap_sensitivity", sensitivity)
]:

    table.to_csv(
        OUT / f"results/F2_2_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n===== F2-2 주가 반응 기초 분석 완료 =====")
