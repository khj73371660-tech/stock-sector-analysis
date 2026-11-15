from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "stock_project"
OUT = ROOT / "debt_volatility_full_period"
OUT.mkdir(exist_ok=True)

START = pd.Timestamp("2024-03-27")
END = pd.Timestamp("2026-09-02")

# --------------------------------------------
# 1. 세부질문 1의 53개 업종
# --------------------------------------------
sector_index = pd.read_csv(
    ROOT / "sector_sensitivity/기본_업종지수.csv"
)

sector_set = {
    c for c in sector_index.columns
    if c not in ("date", "Unnamed: 0")
    and pd.to_numeric(
        sector_index[c], errors="coerce"
    ).notna().any()
}

print("기준 업종:", len(sector_set), flush=True)
assert len(sector_set) == 53, "업종 목록 확인 필요"

# --------------------------------------------
# 2. 주가 데이터
# --------------------------------------------
price = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "code", "sector",
        "close", "prev_close", "volume"
    ]
)

price["date"] = pd.to_datetime(price["date"])
price["code"] = price["code"].astype(str).str.zfill(6)

for c in ["close", "prev_close", "volume"]:
    price[c] = pd.to_numeric(price[c], errors="coerce")

price = price[
    price["date"].between(START, END)
    & price["sector"].isin(sector_set)
].copy()

price = price.sort_values(["code", "date"])
price = price.drop_duplicates(
    ["code", "date"], keep="last"
)

price["month"] = price["date"].dt.to_period("M")

# --------------------------------------------
# 3. 재무 데이터: 실제 확정 부채비율
# --------------------------------------------
fcols = ["date", "code"]

for i in range(1, 5):
    fcols += [
        f"annual_period_{i}",
        f"annual_estimate_{i}",
        f"annual_부채비율_{i}"
    ]

fin = pd.read_parquet(
    ROOT / "analysis/financial_all.parquet",
    columns=fcols
)

fin["date"] = pd.to_datetime(fin["date"])
fin["code"] = fin["code"].astype(str).str.zfill(6)

fin = fin[
    fin["date"].between(START, END)
].copy()

fin = fin.drop_duplicates(
    ["code", "date"], keep="last"
)

fin_dates = np.array(sorted(fin["date"].unique()))

# --------------------------------------------
# 4. 월별 부채비율과 변동성 결합
# --------------------------------------------
market_dates = (
    price[["date", "month"]]
    .drop_duplicates()
    .sort_values("date")
)

months = sorted(market_dates["month"].unique())

results = []
coverage_rows = []

print("\n===== 월별 분석 시작 =====", flush=True)

for month in months:
    mdays = market_dates.loc[
        market_dates["month"] == month, "date"
    ].sort_values()

    if len(mdays) < 10:
        print(month, "| 관측일 부족으로 제외", flush=True)
        continue

    anchor = mdays.iloc[0]
    last_day = mdays.iloc[-1]

    # 기준일에 이미 존재했던 재무 스냅샷
    available = fin_dates[
        fin_dates <= np.datetime64(anchor)
    ]

    if len(available) == 0:
        continue

    fin_day = pd.Timestamp(available[-1])
    snapshot = fin[fin["date"] == fin_day].copy()

    parts = []

    for i in range(1, 5):
        x = snapshot[[
            "code",
            f"annual_period_{i}",
            f"annual_estimate_{i}",
            f"annual_부채비율_{i}"
        ]].copy()

        x.columns = [
            "code", "period", "estimate", "debt_ratio"
        ]

        x["debt_ratio"] = pd.to_numeric(
            x["debt_ratio"], errors="coerce"
        )

        x["period_date"] = pd.to_datetime(
            x["period"].astype(str).str.extract(
                r"(\d{4}\.\d{2})"
            )[0],
            format="%Y.%m",
            errors="coerce"
        )

        x = x[
            x["estimate"].eq(False)
            & x["debt_ratio"].notna()
            & np.isfinite(x["debt_ratio"])
            & x["period_date"].notna()
            & (x["period_date"] < anchor)
        ]

        parts.append(x)

    fundamental = pd.concat(
        parts, ignore_index=True
    )

    fundamental = (
        fundamental.sort_values(
            ["code", "period_date"]
        )
        .drop_duplicates("code", keep="last")
    )

    fundamental = fundamental[
        fundamental["period_date"]
        >= anchor - pd.DateOffset(years=3)
    ]

    # 월초 실제 거래 종목
    base = price[
        (price["date"] == anchor)
        & (price["close"] > 0)
        & (price["volume"] > 0)
    ][["code", "sector"]].copy()

    # 기준일 이후 일별 수익률
    future = price[
        (price["date"] > anchor)
        & (price["date"] <= last_day)
    ].copy()

    future["daily_return_pct"] = (
        future["close"] / future["prev_close"] - 1
    ) * 100

    future = future[
        (future["close"] > 0)
        & (future["prev_close"] > 0)
        & (future["volume"] > 0)
        & np.isfinite(future["daily_return_pct"])
        & (future["daily_return_pct"] > -100)
    ]

    required = max(
        5, int(np.ceil((len(mdays) - 1) * 0.8))
    )

    vol = (
        future.groupby("code")
        .agg(
            volatility=(
                "daily_return_pct", "std"
            ),
            trading_days=("date", "nunique"),
            last_trade=("date", "max")
        )
        .reset_index()
    )

    vol = vol[
        (vol["trading_days"] >= required)
        & (vol["last_trade"] == last_day)
        & np.isfinite(vol["volatility"])
    ]

    merged = (
        base
        .merge(
            fundamental[
                ["code", "period", "debt_ratio"]
            ],
            on="code", how="inner"
        )
        .merge(
            vol[
                ["code", "volatility", "trading_days"]
            ],
            on="code", how="inner"
        )
    )

    merged["month"] = str(month)
    merged["financial_snapshot_date"] = fin_day

    results.append(merged)

    coverage_rows.append({
        "month": str(month),
        "companies": len(merged),
        "sectors": merged["sector"].nunique(),
        "financial_snapshot_date": fin_day
    })

    print(
        month,
        "| 기업:", len(merged),
        "| 업종:", merged["sector"].nunique(),
        flush=True
    )

if not results:
    raise SystemExit("분석 데이터가 없습니다.")

panel = pd.concat(results, ignore_index=True)

panel.to_csv(
    OUT / "monthly_company_debt_volatility.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(coverage_rows).to_csv(
    OUT / "monthly_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------
# 5. 업종별 중앙값
# --------------------------------------------
sector_month = (
    panel.groupby(["month", "sector"])
    .agg(
        companies=("code", "nunique"),
        debt_median=("debt_ratio", "median"),
        volatility_median=("volatility", "median"),
        volatility_mean=("volatility", "mean")
    )
    .reset_index()
)

sector_month = sector_month[
    sector_month["companies"] >= 5
].copy()

sector_month.to_csv(
    OUT / "monthly_sector_debt_volatility.csv",
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------
# 6. 월별 상관계수
# --------------------------------------------
rows = []

for month, g in sector_month.groupby("month"):
    if len(g) < 5:
        continue

    rows.append({
        "month": month,
        "sectors": len(g),
        "spearman": g["debt_median"].corr(
            g["volatility_median"],
            method="spearman"
        ),
        "pearson": g["debt_median"].corr(
            g["volatility_median"],
            method="pearson"
        )
    })

corr = pd.DataFrame(rows)

corr.to_csv(
    OUT / "monthly_debt_volatility_correlations.csv",
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------
# 7. 업종별 전체 기간 특징
# --------------------------------------------
sector_month["debt_rank_pct"] = (
    sector_month.groupby("month")["debt_median"]
    .rank(pct=True)
)

sector_month["vol_rank_pct"] = (
    sector_month.groupby("month")[
        "volatility_median"
    ].rank(pct=True)
)

sector_month["rank_difference"] = (
    sector_month["vol_rank_pct"]
    - sector_month["debt_rank_pct"]
)

summary = (
    sector_month.groupby("sector")
    .agg(
        observed_months=("month", "nunique"),
        avg_debt_ratio=("debt_median", "mean"),
        avg_daily_volatility=(
            "volatility_median", "mean"
        ),
        avg_rank_difference=(
            "rank_difference", "mean"
        )
    )
    .sort_values(
        "avg_rank_difference", ascending=False
    )
)

summary.to_csv(
    OUT / "sector_debt_volatility_summary.csv",
    encoding="utf-8-sig"
)

# --------------------------------------------
# 8. 시각화
# --------------------------------------------
plt.figure(figsize=(12, 5))
plt.plot(
    corr["month"],
    corr["spearman"],
    marker="o",
    markersize=4
)
plt.axhline(
    0, color="gray", linestyle="--"
)
plt.xticks(rotation=70)
plt.ylabel("Spearman Correlation")
plt.title(
    "Sector Debt Ratio vs Subsequent Volatility"
)
plt.tight_layout()
plt.savefig(
    OUT / "monthly_debt_volatility_correlation.png",
    dpi=200
)
plt.close()

plt.figure(figsize=(8, 7))
plt.scatter(
    sector_month["debt_rank_pct"],
    sector_month["vol_rank_pct"],
    alpha=0.2
)
plt.plot(
    [0, 1], [0, 1],
    color="gray", linestyle="--"
)
plt.xlabel("Debt Ratio Percentile")
plt.ylabel("Volatility Percentile")
plt.title(
    "Debt Ratio Rank vs Volatility Rank"
)
plt.tight_layout()
plt.savefig(
    OUT / "debt_volatility_rank_scatter.png",
    dpi=200
)
plt.close()

# --------------------------------------------
# 9. 결과 출력
# --------------------------------------------
print("\n===== 전체 기간 분석 요약 =====")
print("분석 월:", len(corr))
print("기업-월 관측치:", len(panel))
print("업종-월 관측치:", len(sector_month))
print("분석 업종:", sector_month["sector"].nunique())

print("\n===== 월별 상관관계 =====")
print(corr.round(3).to_string(index=False))

print("\n===== 상관관계 요약 =====")
print(
    "Spearman 평균:",
    round(corr["spearman"].mean(), 3)
)
print(
    "Spearman 중앙값:",
    round(corr["spearman"].median(), 3)
)
print(
    "양의 상관 월:",
    int((corr["spearman"] > 0).sum())
)
print(
    "음의 상관 월:",
    int((corr["spearman"] < 0).sum())
)

print("\n===== 부채비율 대비 변동성이 높은 업종 =====")
print(
    summary.head(10).round(2).to_string()
)

print("\n===== 부채비율 대비 변동성이 낮은 업종 =====")
print(
    summary.tail(10).round(2).to_string()
)

print("\n===== 저장 위치 =====")
print(OUT)
