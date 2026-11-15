from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = Path.home() / "stock_project"
SRC = BASE / "corrected" / "price_trading_days.parquet"
OUT = BASE / "sector_analysis_prevclose"
OUT.mkdir(exist_ok=True)

print("1. 주가 데이터 불러오는 중...")
df = pd.read_parquet(SRC)

for c in ["close", "prev_close", "volume"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["date"] = pd.to_datetime(df["date"])
df["code"] = df["code"].astype(str).str.zfill(6)
df = df.sort_values(["date", "code"])

dates = sorted(df["date"].dropna().unique())
first_date = dates[0]

# 실제 거래가 있고 기준 전일가와 종가가 모두 유효한 행만 사용
valid = (
    df["close"].gt(0)
    & df["prev_close"].gt(0)
    & df["volume"].gt(0)
    & df["sector"].notna()
)

df["daily_return"] = np.nan
df.loc[valid, "daily_return"] = (
    df.loc[valid, "close"] / df.loc[valid, "prev_close"] - 1
)

# 분석 시작일은 기준일로 삼고 수익률 계산에서 제외
df.loc[df["date"] == first_date, "daily_return"] = np.nan

print("2. 업종별 일간 수익률 계산 중...")
daily = (
    df.dropna(subset=["daily_return"])
      .groupby(["date", "sector"])["daily_return"]
      .agg(["mean", "count"])
      .reset_index()
)

# 하루 유효 종목이 10개 미만인 업종은 제외
daily.loc[daily["count"] < 10, "mean"] = np.nan

wide = daily.pivot(index="date", columns="sector", values="mean")
total_intervals = len(dates) - 1

# 전체 분석 기간의 95% 이상 관측된 업종만 사용
coverage = wide.notna().sum()
eligible = coverage[coverage >= total_intervals * 0.95].index.tolist()
wide = wide[eligible]

# 모든 분석 대상 업종이 관측된 날짜만 공통 사용
wide = wide.dropna(axis=0, how="any")

if wide.empty or len(eligible) < 2:
    raise ValueError("분석 가능한 업종 또는 공통 날짜가 부족합니다.")

print("3. 누적수익률과 업종 간 격차 계산 중...")
cumulative = (1 + wide).cumprod() * 100

spread = pd.DataFrame({
    "date": cumulative.index,
    "max_index": cumulative.max(axis=1).values,
    "min_index": cumulative.min(axis=1).values,
    "spread": (cumulative.max(axis=1) - cumulative.min(axis=1)).values
})

coverage_result = pd.DataFrame({
    "sector": coverage.index,
    "observed_days": coverage.values,
    "coverage_rate": coverage.values / total_intervals
}).sort_values("coverage_rate", ascending=False)

# 극단 수익률 현황
extreme = df.loc[
    df["daily_return"].abs() > 0.30,
    ["date", "code", "name", "sector", "prev_close", "close", "volume", "daily_return"]
].copy()

# 저장
daily.to_parquet(OUT / "sector_daily_returns.parquet", index=False)
cumulative.to_csv(OUT / "sector_cumulative_index.csv", encoding="utf-8-sig")
spread.to_csv(OUT / "sector_return_spread.csv", index=False, encoding="utf-8-sig")
coverage_result.to_csv(OUT / "sector_coverage.csv", index=False, encoding="utf-8-sig")
extreme.to_csv(OUT / "extreme_returns.csv", index=False, encoding="utf-8-sig")

# 그래프 1: 업종별 누적수익률
plt.figure(figsize=(15, 8))
for sector in cumulative.columns:
    plt.plot(cumulative.index, cumulative[sector], linewidth=1, label=sector)
plt.title("Sector Cumulative Return Index (Base=100)")
plt.xlabel("Date")
plt.ylabel("Cumulative Return Index")
plt.grid(alpha=0.3)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
plt.tight_layout()
plt.savefig(OUT / "sector_cumulative_index.png", dpi=200)
plt.close()

# 그래프 2: 업종 간 누적수익률 격차
plt.figure(figsize=(13, 6))
plt.plot(spread["date"], spread["spread"], linewidth=2)
plt.title("Spread Between Highest and Lowest Sector Index")
plt.xlabel("Date")
plt.ylabel("Index Point Spread")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "sector_return_spread.png", dpi=200)
plt.close()

print("\n===== 분석 결과 =====")
print(f"전체 거래일: {len(dates)}")
print(f"분석 대상 업종: {len(eligible)}개")
print(f"공통 분석일: {len(cumulative)}일")
print(f"분석 기간: {cumulative.index.min().date()} ~ {cumulative.index.max().date()}")
print(f"극단 수익률(|수익률|>30%): {len(extreme):,}건")
print(f"첫날 업종 간 격차: {spread.iloc[0]['spread']:.2f}")
print(f"마지막 날 업종 간 격차: {spread.iloc[-1]['spread']:.2f}")
print(f"최대 격차: {spread['spread'].max():.2f}")
print(f"최대 격차 발생일: {spread.loc[spread['spread'].idxmax(), 'date'].date()}")

print("\n===== 누적수익률 상위 10개 업종 =====")
print(cumulative.iloc[-1].sort_values(ascending=False).head(10).round(2))

print("\n===== 누적수익률 하위 10개 업종 =====")
print(cumulative.iloc[-1].sort_values().head(10).round(2))

print(f"\n결과 저장 위치: {OUT}")
