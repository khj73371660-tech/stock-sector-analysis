from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "stock_project"
OUT = ROOT / "operating_margin_gap_period"
OUT.mkdir(exist_ok=True)

START = pd.Timestamp("2026-04-08")
END = pd.Timestamp("2026-05-22")

# 1. 53개 업종 목록
sector_file = (
    ROOT / "operating_margin_53sectors"
    / "monthly_sector_53.csv"
)
sector_set = set(
    pd.read_csv(sector_file)["sector"].unique()
)
print("분석 대상 업종:", len(sector_set))

# 2. 기준일 이전의 영업이익률
# 2026년 4월 월별 패널은 4월 1일 스냅샷 사용
panel = pd.read_csv(
    ROOT / "operating_margin_full_period"
    / "monthly_company_panel.csv",
    dtype={"code": str}
)

base = panel[
    (panel["month"] == "2026-04") &
    panel["sector"].isin(sector_set)
].copy()

base = base[
    pd.to_datetime(base["financial_snapshot_date"]) < START
]

base = base[
    ["code", "name", "sector", "margin", "period"]
].drop_duplicates("code")

print("기준일 이전 재무정보가 있는 기업:", len(base))

# 3. 주가 자료
price = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "code", "close",
        "prev_close", "volume"
    ]
)

price["date"] = pd.to_datetime(price["date"])
price["code"] = price["code"].astype(str).str.zfill(6)

price = price[
    (price["date"] >= START) &
    (price["date"] <= END)
].copy()

price = price.drop_duplicates(
    ["code", "date"], keep="last"
)

for c in ["close", "prev_close", "volume"]:
    price[c] = pd.to_numeric(price[c], errors="coerce")

# 4. 시작일과 종료일 모두 가격이 존재하는 기업
start_codes = set(
    price.loc[
        (price["date"] == START) &
        (price["close"] > 0),
        "code"
    ]
)

end_codes = set(
    price.loc[
        (price["date"] == END) &
        (price["close"] > 0),
        "code"
    ]
)

valid_codes = start_codes & end_codes

# 시작일 종가 이후부터 종료일까지 수익률 계산
future = price[
    (price["date"] > START) &
    price["code"].isin(valid_codes)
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
].copy()

# 분석 기간 관측일의 80% 이상 거래한 기업
market_days = sorted(
    price.loc[price["date"] > START, "date"].unique()
)
required = int(np.ceil(len(market_days) * 0.8))

stock_returns = (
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

stock_returns = stock_returns[
    (stock_returns["trading_days"] >= required) &
    (stock_returns["last_trade"] == END)
].copy()

stock_returns["return_pct"] = (
    np.expm1(stock_returns["log_return"]) * 100
)

# 5. 영업이익률과 기간 수익률 결합
merged = base.merge(
    stock_returns[
        ["code", "return_pct", "trading_days"]
    ],
    on="code",
    how="inner"
)

merged = merged[
    np.isfinite(merged["margin"]) &
    np.isfinite(merged["return_pct"])
].copy()

merged.to_csv(
    OUT / "company_margin_and_return.csv",
    index=False,
    encoding="utf-8-sig"
)

# 6. 업종별 집계
sector = (
    merged.groupby("sector")
    .agg(
        companies=("code", "nunique"),
        margin_median=("margin", "median"),
        return_median=("return_pct", "median"),
        return_mean=("return_pct", "mean"),
        rising_pct=(
            "return_pct",
            lambda x: (x > 0).mean() * 100
        )
    )
    .reset_index()
)

sector = sector[
    sector["companies"] >= 5
].copy()

# 순위: 1위가 가장 높음
sector["margin_rank"] = (
    sector["margin_median"]
    .rank(ascending=False, method="min")
    .astype(int)
)

sector["return_rank"] = (
    sector["return_median"]
    .rank(ascending=False, method="min")
    .astype(int)
)

# 양수면 수익성 순위보다 주가 순위가 높음
sector["rank_advantage"] = (
    sector["margin_rank"] - sector["return_rank"]
)

sector = sector.sort_values(
    "return_rank"
)

sector.to_csv(
    OUT / "sector_margin_return_ranks.csv",
    index=False,
    encoding="utf-8-sig"
)

# 7. 상관관계
spearman = sector["margin_median"].corr(
    sector["return_median"],
    method="spearman"
)
pearson = sector["margin_median"].corr(
    sector["return_median"],
    method="pearson"
)

print("\n===== 분석 기간 =====")
print("시작:", START.date())
print("종료:", END.date())
print("시작일 이후 관측 거래일:", len(market_days))
print("최소 요구 거래일:", required)

print("\n===== 분석 대상 =====")
print("기업 수:", len(merged))
print("업종 수:", len(sector))

print("\n===== 상관관계 =====")
print("Spearman:", round(spearman, 3))
print("Pearson:", round(pearson, 3))

print("\n===== 수익률 상위 15개 업종 =====")
print(
    sector[
        [
            "sector", "companies",
            "margin_median", "margin_rank",
            "return_median", "return_rank",
            "rising_pct"
        ]
    ].head(15).round(2).to_string(index=False)
)

print("\n===== 수익률 하위 15개 업종 =====")
print(
    sector[
        [
            "sector", "companies",
            "margin_median", "margin_rank",
            "return_median", "return_rank",
            "rising_pct"
        ]
    ].tail(15).round(2).to_string(index=False)
)

print("\n===== 수익성 대비 주가 순위 상승 업종 =====")
print(
    sector.sort_values(
        "rank_advantage", ascending=False
    )[
        [
            "sector", "margin_rank",
            "return_rank", "rank_advantage"
        ]
    ].head(10).to_string(index=False)
)

print("\n===== 수익성 대비 주가 순위 하락 업종 =====")
print(
    sector.sort_values(
        "rank_advantage"
    )[
        [
            "sector", "margin_rank",
            "return_rank", "rank_advantage"
        ]
    ].head(10).to_string(index=False)
)

# 8. 그림 1: 업종별 영업이익률 순위와 수익률 순위
plt.figure(figsize=(8, 7))

plt.scatter(
    sector["margin_rank"],
    sector["return_rank"],
    alpha=0.7
)

n = len(sector)
plt.plot(
    [1, n], [1, n],
    color="gray", linestyle="--"
)

plt.gca().invert_xaxis()
plt.gca().invert_yaxis()

plt.xlabel("Operating Margin Rank (1 = Highest)")
plt.ylabel("Stock Return Rank (1 = Highest)")
plt.title(
    "Sector Profitability vs Return Rank\n"
    "2026-04-08 to 2026-05-22"
)
plt.tight_layout()
plt.savefig(
    OUT / "sector_rank_comparison.png",
    dpi=200
)
plt.close()

# 9. 그림 2: 수익률 상위/하위 업종
top = sector.head(8)
bottom = sector.tail(8)

selected = pd.concat([top, bottom]).drop_duplicates(
    "sector"
)

fig, ax = plt.subplots(figsize=(11, 7))

positions = np.arange(len(selected))
ax.barh(
    positions,
    selected["return_median"]
)

ax.set_yticks(positions)
ax.set_yticklabels(selected["sector"])
ax.invert_yaxis()
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_xlabel("Median Stock Return (%)")
ax.set_title(
    "Sector Stock Returns: "
    "2026-04-08 to 2026-05-22"
)

plt.tight_layout()
plt.savefig(
    OUT / "sector_period_returns.png",
    dpi=200
)
plt.close()

print("\n===== 결과 저장 완료 =====")
print(OUT)
