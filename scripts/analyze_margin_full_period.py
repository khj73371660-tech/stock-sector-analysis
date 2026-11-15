from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "stock_project"
OUT = ROOT / "operating_margin_full_period"
OUT.mkdir(exist_ok=True)

START = pd.Timestamp("2024-03-27")
END = pd.Timestamp("2026-09-02")

# --------------------------------------------------
# 1. 필요한 컬럼만 읽기
# --------------------------------------------------
fcols = ["date", "code", "name"]
for i in range(1, 5):
    fcols += [
        f"annual_period_{i}",
        f"annual_estimate_{i}",
        f"annual_영업이익률_{i}"
    ]

fin = pd.read_parquet(
    ROOT / "analysis/financial_all.parquet",
    columns=fcols
)
price = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "code", "name", "sector",
        "close", "prev_close", "volume"
    ]
)

for df in [fin, price]:
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype(str).str.zfill(6)

for c in ["close", "prev_close", "volume"]:
    price[c] = pd.to_numeric(price[c], errors="coerce")

price = price[
    (price["date"] >= START) &
    (price["date"] <= END)
].copy()

fin = fin[
    (fin["date"] >= START) &
    (fin["date"] <= END)
].copy()

price = price.sort_values(["code", "date"])
price = price.drop_duplicates(["code", "date"], keep="last")
fin = fin.drop_duplicates(["code", "date"], keep="last")

price["month"] = price["date"].dt.to_period("M")
fin_dates = np.array(sorted(fin["date"].unique()))

# 전체 시장의 관측 날짜를 기준으로 월 구분
market_dates = (
    price[["date", "month"]]
    .drop_duplicates()
    .sort_values("date")
)

months = sorted(market_dates["month"].unique())
results = []
coverage_log = []

print("===== 전체 기간 월별 분석 시작 =====")
print("분석 기간:", START.date(), "~", END.date())
print("월 수:", len(months), flush=True)

# --------------------------------------------------
# 2. 월별 분석
# --------------------------------------------------
for month in months:
    mdays = market_dates.loc[
        market_dates["month"] == month, "date"
    ].sort_values()

    # 완전하지 않은 첫 달/마지막 달 등 제외
    if len(mdays) < 10:
        print(month, "| 관측일 부족으로 제외", flush=True)
        continue

    anchor = mdays.iloc[0]
    last_day = mdays.iloc[-1]

    # 기준일 당시 존재했던 가장 최근 재무 스냅샷
    available = fin_dates[fin_dates <= np.datetime64(anchor)]

    if len(available) == 0:
        continue

    fin_day = pd.Timestamp(available[-1])

    snapshot = fin[fin["date"] == fin_day].copy()

    # 연간 1~4번 중 실제 실적만 세로 형태로 변환
    parts = []
    for i in range(1, 5):
        x = snapshot[
            [
                "code",
                f"annual_period_{i}",
                f"annual_estimate_{i}",
                f"annual_영업이익률_{i}"
            ]
        ].copy()

        x.columns = ["code", "period", "estimate", "margin"]
        x["margin"] = pd.to_numeric(
            x["margin"], errors="coerce"
        )

        x["period_date"] = pd.to_datetime(
            x["period"].astype(str).str.extract(
                r"(\d{4}\.\d{2})"
            )[0],
            format="%Y.%m",
            errors="coerce"
        )

        x = x[
            x["estimate"].eq(False) &
            x["margin"].notna() &
            x["period_date"].notna() &
            (x["period_date"] < anchor)
        ]
        parts.append(x)

    if not parts:
        continue

    fundamental = pd.concat(parts, ignore_index=True)

    fundamental = (
        fundamental.sort_values(["code", "period_date"])
        .drop_duplicates("code", keep="last")
    )

    # 지나치게 오래된 재무정보 제외 (3년 초과)
    fundamental = fundamental[
        fundamental["period_date"] >=
        anchor - pd.DateOffset(years=3)
    ]

    # 해당 월의 첫 관측일에 거래된 종목
    anchor_price = price[
        (price["date"] == anchor) &
        (price["close"] > 0) &
        (price["volume"] > 0) &
        price["sector"].notna()
    ][["code", "name", "sector"]].copy()

    # 기준일 이후 해당 월 마지막 날까지의 수익률
    future = price[
        (price["date"] > anchor) &
        (price["date"] <= last_day)
    ].copy()

    future["daily_return"] = (
        future["close"] / future["prev_close"] - 1
    )

    future = future[
        (future["close"] > 0) &
        (future["prev_close"] > 0) &
        (future["volume"] > 0) &
        np.isfinite(future["daily_return"]) &
        (future["daily_return"] > -1)
    ]

    # 실제 관측된 시장 날짜의 80% 이상 거래
    required = int(np.ceil((len(mdays) - 1) * 0.8))

    returns = (
        future.groupby("code")
        .agg(
            log_return=(
                "daily_return",
                lambda x: np.log1p(x).sum()
            ),
            trading_days=("date", "nunique"),
            last_trade=("date", "max")
        )
        .reset_index()
    )

    returns = returns[
        (returns["trading_days"] >= required) &
        (returns["last_trade"] == last_day)
    ].copy()

    returns["return_pct"] = (
        np.expm1(returns["log_return"]) * 100
    )

    merged = (
        anchor_price
        .merge(fundamental[
            ["code", "period", "period_date", "margin"]
        ], on="code", how="inner")
        .merge(
            returns[["code", "return_pct", "trading_days"]],
            on="code",
            how="inner"
        )
    )

    merged = merged[
        np.isfinite(merged["margin"]) &
        np.isfinite(merged["return_pct"])
    ].copy()

    merged["month"] = str(month)
    merged["anchor_date"] = anchor
    merged["financial_snapshot_date"] = fin_day
    merged["return_end_date"] = last_day

    results.append(merged)

    coverage_log.append({
        "month": str(month),
        "anchor_date": anchor,
        "return_end_date": last_day,
        "market_days": len(mdays),
        "financial_snapshot_date": fin_day,
        "companies": len(merged),
        "sectors": merged["sector"].nunique()
    })

    print(
        month,
        "| 기업:", len(merged),
        "| 업종:", merged["sector"].nunique(),
        "| 재무기준:", fin_day.date(),
        flush=True
    )

if not results:
    raise SystemExit("결합된 분석 자료가 없습니다.")

panel = pd.concat(results, ignore_index=True)
coverage = pd.DataFrame(coverage_log)

panel.to_csv(
    OUT / "monthly_company_panel.csv",
    index=False,
    encoding="utf-8-sig"
)
coverage.to_csv(
    OUT / "monthly_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 3. 월별 업종 영업이익률 / 수익률 비교
# --------------------------------------------------
sector_month = (
    panel.groupby(["month", "sector"])
    .agg(
        companies=("code", "nunique"),
        margin_median=("margin", "median"),
        margin_mean=("margin", "mean"),
        return_median=("return_pct", "median"),
        return_mean=("return_pct", "mean"),
        rising_pct=(
            "return_pct",
            lambda x: (x > 0).mean() * 100
        )
    )
    .reset_index()
)

sector_month = sector_month[
    sector_month["companies"] >= 5
].copy()

sector_month.to_csv(
    OUT / "monthly_sector_panel.csv",
    index=False,
    encoding="utf-8-sig"
)

# 각 월의 업종 간 Spearman 상관계수
correlations = []

for month, g in sector_month.groupby("month"):
    if len(g) < 5:
        continue

    correlations.append({
        "month": month,
        "sectors": len(g),
        "spearman": g["margin_median"].corr(
            g["return_median"],
            method="spearman"
        ),
        "pearson": g["margin_median"].corr(
            g["return_median"],
            method="pearson"
        )
    })

corr = pd.DataFrame(correlations)
corr.to_csv(
    OUT / "monthly_correlations.csv",
    index=False,
    encoding="utf-8-sig"
)

# 각 월 내에서 영업이익률 및 수익률 순위 비교
sector_month["margin_rank_pct"] = (
    sector_month.groupby("month")["margin_median"]
    .rank(pct=True)
)
sector_month["return_rank_pct"] = (
    sector_month.groupby("month")["return_median"]
    .rank(pct=True)
)

sector_month["rank_difference"] = (
    sector_month["return_rank_pct"] -
    sector_month["margin_rank_pct"]
)

# 업종별 전체 기간 요약: 월별 성과의 평균
sector_summary = (
    sector_month.groupby("sector")
    .agg(
        observed_months=("month", "nunique"),
        avg_margin=("margin_median", "mean"),
        avg_monthly_return=("return_median", "mean"),
        avg_rising_pct=("rising_pct", "mean"),
        avg_rank_difference=("rank_difference", "mean")
    )
)

sector_summary = sector_summary.sort_values(
    "avg_rank_difference", ascending=False
)

sector_summary.to_csv(
    OUT / "sector_full_period_summary.csv",
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 4. 결과 출력
# --------------------------------------------------
print("\n===== 전체 기간 분석 요약 =====")
print("분석 월 수:", len(coverage))
print("기업-월 관측치:", len(panel))
print("업종-월 관측치:", len(sector_month))
print("분석된 업종 수:", sector_month["sector"].nunique())

print("\n===== 월별 상관계수 =====")
print(corr.round(3).to_string(index=False))

print("\n===== 상관계수 요약 =====")
print("Spearman 평균:", round(corr["spearman"].mean(), 3))
print("Spearman 중앙값:", round(corr["spearman"].median(), 3))
print("양의 상관 월 수:", int((corr["spearman"] > 0).sum()))
print("음의 상관 월 수:", int((corr["spearman"] < 0).sum()))

print("\n===== 수익성 대비 주가 성과가 높은 업종 =====")
print(
    sector_summary.head(10)
    .round(2).to_string()
)

print("\n===== 수익성 대비 주가 성과가 낮은 업종 =====")
print(
    sector_summary.tail(10)
    .round(2).to_string()
)

# --------------------------------------------------
# 5. 그림 저장
# --------------------------------------------------
plt.figure(figsize=(12, 5))
plt.plot(
    corr["month"],
    corr["spearman"],
    marker="o",
    markersize=3
)
plt.axhline(0, linestyle="--", color="gray")
plt.xticks(rotation=70)
plt.ylabel("Spearman Correlation")
plt.title(
    "Operating Margin vs Subsequent Monthly Returns"
)
plt.tight_layout()
plt.savefig(
    OUT / "monthly_margin_return_correlation.png",
    dpi=200
)
plt.close()

# 월별 업종 순위 관계 산점도
plt.figure(figsize=(8, 7))
plt.scatter(
    sector_month["margin_rank_pct"],
    sector_month["return_rank_pct"],
    alpha=0.18,
    s=18
)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("Operating Margin Percentile Within Month")
plt.ylabel("Stock Return Percentile Within Month")
plt.title("Profitability Rank vs Return Rank")
plt.tight_layout()
plt.savefig(
    OUT / "margin_return_rank_scatter.png",
    dpi=200
)
plt.close()

print("\n===== 저장 위치 =====")
print(OUT)
