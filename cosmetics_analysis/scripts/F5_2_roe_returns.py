
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

def save(df, name):
    df.to_csv(
        R / f"F5_2_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

def show(title, df):
    print("\n=====", title, "=====")
    print(df.round(4).to_string(index=False))

# ==========================================
# 1. 초기 저PBR 표본
# ==========================================

base = pd.read_parquet(
    D / "F5_1_low_pbr_stocks.parquet"
)

base["code"] = base.code.astype(str).str.zfill(6)

base = base.loc[
    base.pbr.gt(0)
    & base.pbr.lt(1)
].copy()

base["roe_group"] = np.select(
    [
        base.roe.gt(0),
        base.roe.lt(0),
        base.roe.eq(0)
    ],
    ["positive", "negative", "zero"],
    default="missing"
)

show(
    "초기 저PBR 표본",
    base[[
        "code", "name", "pbr", "roe",
        "roe_group", "operating_margin",
        "debt_ratio", "mktcap_100mn"
    ]]
)

# ==========================================
# 2. 주가 자료 및 일별 수익률
# ==========================================

price = pd.read_parquet(
    D / "cosmetics_price_history.parquet"
)

price["code"] = price.code.astype(str).str.zfill(6)
price["date"] = pd.to_datetime(price.date)

price = price.loc[
    price.code.isin(base.code)
    & price.date.between(BASE, END)
].copy()

price = price.sort_values(
    ["code", "date", "folder_date"]
).drop_duplicates(
    ["code", "date"], keep="last"
)

for col in [
    "close", "prev_close", "volume",
    "pbr", "mktcap_100mn"
]:
    price[col] = pd.to_numeric(
        price[col], errors="coerce"
    )

daily = price.loc[
    price.date.gt(BASE)
    & price.close.gt(0)
    & price.prev_close.gt(0)
    & price.volume.gt(0)
].copy()

daily["daily_return"] = (
    daily.close/daily.prev_close-1
)

extreme = daily.loc[
    daily.daily_return.abs().gt(.30 + 1e-8)
].copy()

daily = daily.loc[
    daily.daily_return.abs().le(.30 + 1e-8)
].copy()

save(extreme, "extreme_returns")

daily = daily.merge(
    base[["code", "roe", "roe_group"]],
    on="code", how="left"
)

daily = daily.sort_values(
    ["code", "date"]
)

daily["return_pct"] = (
    daily.daily_return*100
)

daily["cumulative_return"] = (
    daily.groupby("code").daily_return
    .transform(
        lambda x: ((1+x).cumprod()-1)*100
    )
)

daily.to_parquet(
    D / "F5_2_daily_returns.parquet",
    index=False
)

# ==========================================
# 3. 종목별 전체 기간 성과
# ==========================================

stock = daily.groupby("code").agg(
    trading_days=("date", "nunique"),
    first_return_date=("date", "min"),
    last_return_date=("date", "max"),
    cumulative_return=(
        "daily_return",
        lambda x: ((1+x).prod()-1)*100
    ),
    mean_daily_return=("return_pct", "mean"),
    annualized_volatility=(
        "return_pct",
        lambda x: x.std()*np.sqrt(252)
    ),
    positive_days_pct=(
        "daily_return",
        lambda x: x.gt(0).mean()*100
    ),
    worst_daily_return=("return_pct", "min"),
    best_daily_return=("return_pct", "max")
).reset_index()

last = price.groupby("code").tail(1)[[
    "code", "date", "close", "pbr", "volume"
]].rename(columns={
    "date": "last_observed_date",
    "close": "final_close",
    "pbr": "final_pbr",
    "volume": "final_volume"
})

panel = base.merge(
    stock, on="code", how="left"
).merge(
    last, on="code", how="left"
)

panel["trading_days"] = (
    panel.trading_days.fillna(0).astype(int)
)

panel["valid_return"] = (
    panel.trading_days.ge(60)
    & panel.cumulative_return.notna()
)

panel["end_date_matched"] = (
    panel.last_return_date.eq(END)
)

panel["partial_period"] = (
    panel.last_return_date.lt(END)
)

panel["positive_return"] = np.where(
    panel.cumulative_return.notna(),
    panel.cumulative_return.gt(0),
    np.nan
)

panel["days_from_last_trade"] = (
    END-panel.last_return_date
).dt.days

panel["extreme_return_days"] = (
    panel.code.map(
        extreme.groupby("code").size()
    ).fillna(0).astype(int)
)

save(panel, "stock_returns_all")

panel.to_parquet(
    D / "F5_2_stock_returns_all.parquet",
    index=False
)

valid = panel.loc[
    panel.valid_return
    & panel.roe_group.isin(
        ["positive", "negative"]
    )
].copy()

show(
    "종목별 수익률 및 관측 기간",
    panel[[
        "code", "name", "pbr", "roe",
        "roe_group", "trading_days",
        "cumulative_return",
        "annualized_volatility",
        "last_return_date",
        "end_date_matched",
        "extreme_return_days",
        "valid_return"
    ]].sort_values(
        ["roe_group", "cumulative_return"],
        ascending=[True, False]
    )
)

# ==========================================
# 4. ROE 양수·음수 집단 비교
# ==========================================

def summarize(d):
    rows = []

    for group in ["positive", "negative"]:

        g = d.loc[d.roe_group.eq(group)]
        x = g.cumulative_return.dropna()

        rows.append({
            "roe_group": group,
            "stocks": len(g),
            "mean_roe": g.roe.mean(),
            "median_roe": g.roe.median(),
            "mean_pbr": g.pbr.mean(),
            "median_pbr": g.pbr.median(),
            "mean_return": x.mean(),
            "median_return": x.median(),
            "std_return": x.std(),
            "min_return": x.min(),
            "max_return": x.max(),
            "positive_return_stocks": x.gt(0).sum(),
            "positive_return_pct": (
                x.gt(0).mean()*100
            ),
            "mean_volatility":
                g.annualized_volatility.mean(),
            "mean_trading_days":
                g.trading_days.mean(),
            "partial_period_stocks":
                g.partial_period.sum()
        })

    return pd.DataFrame(rows)

summary = summarize(valid)

show("ROE 부호별 수익률 비교", summary)
save(summary, "group_summary")

pos = summary.loc[
    summary.roe_group.eq("positive")
].iloc[0]

neg = summary.loc[
    summary.roe_group.eq("negative")
].iloc[0]

gap = pd.DataFrame([{
    "mean_return_gap":
        pos.mean_return-neg.mean_return,
    "median_return_gap":
        pos.median_return-neg.median_return,
    "positive_return_gap":
        pos.positive_return_pct
        - neg.positive_return_pct,
    "volatility_gap":
        pos.mean_volatility-neg.mean_volatility
}])

show("ROE 양수 - 음수 집단 차이", gap)
save(gap, "group_gaps")

# ==========================================
# 5. ROE 및 재무변수와 수익률 관계
# ==========================================

rows = []

for metric in [
    "roe", "pbr", "operating_margin",
    "debt_ratio", "mktcap_100mn"
]:

    d = valid[[
        metric, "cumulative_return"
    ]].dropna()

    if len(d) < 3:
        continue

    p = pearsonr(
        d[metric], d.cumulative_return
    )

    s = spearmanr(
        d[metric], d.cumulative_return
    )

    rows.append({
        "metric": metric,
        "stocks": len(d),
        "pearson": p[0],
        "pearson_p": p[1],
        "spearman": s[0],
        "spearman_p": s[1]
    })

corr = pd.DataFrame(rows)

show("재무변수와 누적수익률의 관계", corr)
save(corr, "correlations")

# ==========================================
# 6. 월별 누적수익률 추이
# ==========================================

monthly = daily.loc[
    daily.code.isin(valid.code)
].copy()

monthly["month"] = (
    monthly.date.dt.to_period("M").astype(str)
)

monthly = monthly.sort_values(
    ["code", "date"]
).groupby(
    ["code", "month"]
).tail(1)

monthly_stock = monthly[[
    "code", "name", "date", "month",
    "roe", "roe_group", "cumulative_return"
]].copy()

save(monthly_stock, "monthly_stock_returns")

monthly_group = monthly_stock.groupby(
    ["month", "roe_group"]
).agg(
    stocks=("code", "nunique"),
    mean_return=("cumulative_return", "mean"),
    median_return=("cumulative_return", "median"),
    positive_return_pct=(
        "cumulative_return",
        lambda x: x.gt(0).mean()*100
    )
).reset_index()

save(monthly_group, "monthly_group_returns")

show(
    "월별 ROE 집단 누적수익률",
    monthly_group
)

# ==========================================
# 7. 거래 기간 및 특이 기업 제외 비교
# ==========================================

scenarios = {
    "all_valid": valid,

    "end_date_matched": valid.loc[
        valid.end_date_matched
    ],

    "min_250_days": valid.loc[
        valid.trading_days.ge(250)
    ],

    "min_500_days": valid.loc[
        valid.trading_days.ge(500)
    ],

    "exclude_cosnine": valid.loc[
        valid.code.ne("082660")
    ],

    "exclude_chinese_companies": valid.loc[
        ~valid.code.isin(["900300", "900310"])
    ],

    "exclude_extreme_return_stocks": valid.loc[
        valid.extreme_return_days.eq(0)
    ],

    "financial_2023_only": valid.loc[
        valid.period.astype(str).eq("2023.12")
    ]
}

rows = []

for label, d in scenarios.items():

    a = d.loc[
        d.roe_group.eq("positive"),
        "cumulative_return"
    ]

    b = d.loc[
        d.roe_group.eq("negative"),
        "cumulative_return"
    ]

    rows.append({
        "scenario": label,
        "positive_n": len(a),
        "negative_n": len(b),
        "positive_mean": a.mean(),
        "negative_mean": b.mean(),
        "mean_gap": a.mean()-b.mean(),
        "positive_median": a.median(),
        "negative_median": b.median(),
        "median_gap": a.median()-b.median(),
        "positive_group_up_pct":
            a.gt(0).mean()*100,
        "negative_group_up_pct":
            b.gt(0).mean()*100
    })

sensitivity = pd.DataFrame(rows)

show("표본 조건별 수익률 비교", sensitivity)
save(sensitivity, "sample_sensitivity")

# ==========================================
# 8. 1차 발표 전체 시장 결과 비교
# ==========================================

market_comparison = pd.DataFrame([
    {
        "universe": "first_market",
        "positive_n": 880,
        "negative_n": 307,
        "positive_mean": 21.3946,
        "negative_mean": 1.5407,
        "mean_gap": 21.3946-1.5407,
        "positive_median": -.3701,
        "negative_median": -21.3895,
        "median_gap": -.3701-(-21.3895)
    },
    {
        "universe": "cosmetics",
        "positive_n": pos.stocks,
        "negative_n": neg.stocks,
        "positive_mean": pos.mean_return,
        "negative_mean": neg.mean_return,
        "mean_gap": pos.mean_return-neg.mean_return,
        "positive_median": pos.median_return,
        "negative_median": neg.median_return,
        "median_gap":
            pos.median_return-neg.median_return
    }
])

show(
    "1차 발표 전체 시장과 화장품 비교",
    market_comparison
)

save(
    market_comparison,
    "first_market_comparison"
)

# ==========================================
# 9. 최종 결과 저장
# ==========================================

valid.to_parquet(
    D / "F5_2_analysis_panel.parquet",
    index=False
)

save(valid, "stock_returns_valid")

print("\n===== F5-2 기본 분석 완료 =====")
print("초기 저PBR 기업:", len(base))
print("유효 수익률 기업:", len(valid))
print("ROE 양수:", int(pos.stocks))
print("ROE 음수:", int(neg.stocks))
print("유효 일별 수익률:", len(daily))
print("극단 수익률 제외:", len(extreme))
print("종료일 일치 기업:",
      int(valid.end_date_matched.sum()))
print("부분기간 기업:",
      int(valid.partial_period.sum()))

print("\n===== 저장 결과물 =====")

for folder in [D, R]:
    for path in sorted(folder.glob("F5_2_*")):
        print(
            path.name,
            f"({path.stat().st_size/1024:.2f} KB)"
        )
