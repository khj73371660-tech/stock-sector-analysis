from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = Path.home() / "stock_project"
DATA = BASE / "corrected" / "price_trading_days.parquet"
OUT = BASE / "sector_analysis_v4"
OUT.mkdir(parents=True, exist_ok=True)

# 1. 확인된 기업 이벤트
events = pd.DataFrame([
    ["2026-02-09", "052670", "제일바이오", "주식병합"],
    ["2024-11-12", "102280", "쌍방울", "감자"],
    ["2024-09-30", "046070", "코다코", "자본감소"],
    ["2026-06-24", "900300", "오가닉티코스메틱", "주식병합"],
    ["2026-05-06", "002070", "비비안", "주식병합"],
    ["2024-05-17", "016670", "디모아", "자본감소"],
    ["2024-05-10", "031860", "에스유홀딩스", "10:1 무상감자"],
    ["2024-05-20", "192410", "휴림네트웍스", "20:1 무상감자"],
    ["2024-10-23", "014200", "광림", "자본감소"],
    ["2025-09-25", "900110", "이스트아시아홀딩스", "25:1 주식병합"],
    ["2026-04-30", "060900", "에이전트AI", "20:1 무상감자"],
], columns=["date", "code", "name", "reason"])

events["date"] = pd.to_datetime(events["date"])
events["code"] = events["code"].astype(str).str.zfill(6)
event_keys = set(zip(events["date"], events["code"]))

print("가격 데이터 읽는 중...")
df = pd.read_parquet(
    DATA,
    columns=["date", "code", "name", "close", "sector"]
)

df["date"] = pd.to_datetime(df["date"])
df["code"] = (
    df["code"].astype(str)
    .str.replace(r"\.0$", "", regex=True)
    .str.zfill(6)
)
df["close"] = pd.to_numeric(df["close"], errors="coerce")
df = df.dropna(subset=["date", "code", "close", "sector"])
df = df[df["close"] > 0].copy()

# 2. 종목별 일간 수익률 계산
market_dates = sorted(df["date"].unique())
date_order = {d: i for i, d in enumerate(market_dates)}

df = df.sort_values(["code", "date"]).copy()
g = df.groupby("code", sort=False)

df["prev_close"] = g["close"].shift(1)
df["prev_date"] = g["date"].shift(1)
df["daily_return_raw"] = df["close"] / df["prev_close"] - 1

current_order = df["date"].map(date_order)
previous_order = df["prev_date"].map(date_order)
consecutive = (current_order - previous_order) == 1

df.loc[~consecutive, "daily_return_raw"] = np.nan

# 3. 이벤트 날짜를 수익률 계산 전 기준으로 식별
df["known_event"] = [
    (d, c) in event_keys for d, c in zip(df["date"], df["code"])
]

event_rows = df[df["known_event"]].copy()
event_rows.to_csv(
    OUT / "corporate_event_rows.csv",
    index=False, encoding="utf-8-sig"
)

print("\n===== 기업 이벤트 확인 =====")
print("이벤트 목록:", len(events))
print("실제 데이터 매칭 행:", len(event_rows))
print(event_rows[["date", "code", "name", "close",
                  "prev_close", "daily_return_raw"]].to_string(index=False))

# 4. 극단 수익률은 이벤트 제외 전에 저장
extreme_before = df[
    df["daily_return_raw"].abs() > 0.30
].copy()

extreme_before.to_csv(
    OUT / "extreme_returns_before_exclusion.csv",
    index=False, encoding="utf-8-sig"
)

# 이벤트 당일 수익률만 제외
df["daily_return"] = df["daily_return_raw"]
df.loc[df["known_event"], "daily_return"] = np.nan

extreme_after = df[
    df["daily_return"].abs() > 0.30
].copy()

extreme_after.to_csv(
    OUT / "extreme_returns_after_exclusion.csv",
    index=False, encoding="utf-8-sig"
)

unverified = extreme_after[
    ~extreme_after["known_event"]
].copy()

unverified.to_csv(
    OUT / "extreme_returns_unverified.csv",
    index=False, encoding="utf-8-sig"
)

# 5. 업종별 일간 동일가중 평균 수익률
sector_daily = (
    df.groupby(["date", "sector"])["daily_return"]
      .agg(["mean", "count"])
      .reset_index()
)

# 하루 관측 종목 수가 10개 미만이면 제외
sector_daily.loc[
    sector_daily["count"] < 10, "mean"
] = np.nan

returns = sector_daily.pivot(
    index="date", columns="sector", values="mean"
)

counts = sector_daily.pivot(
    index="date", columns="sector", values="count"
)

# 6. 관측률 95% 이상인 업종만 분석
total_intervals = len(market_dates) - 1
coverage = returns.notna().sum() / total_intervals
eligible = coverage[coverage >= 0.95].index.tolist()

returns = returns[eligible]

# 모든 업종이 관측된 공통 거래일
common = returns.dropna(axis=0, how="any")

# 7. 누적수익률 지수
cumulative = (1 + common).cumprod() * 100

spread = pd.DataFrame({
    "max_index": cumulative.max(axis=1),
    "min_index": cumulative.min(axis=1),
})
spread["spread"] = spread["max_index"] - spread["min_index"]

# 8. 결과 저장
events.to_csv(
    OUT / "excluded_corporate_events.csv",
    index=False, encoding="utf-8-sig"
)

returns.to_parquet(OUT / "sector_daily_returns.parquet")
cumulative.to_parquet(OUT / "sector_cumulative_index.parquet")
spread.to_csv(
    OUT / "sector_return_spread.csv",
    encoding="utf-8-sig"
)
coverage.rename("coverage").to_csv(
    OUT / "sector_coverage.csv",
    encoding="utf-8-sig"
)

# 9. 누적수익률 그래프
plt.figure(figsize=(16, 8))
for col in cumulative.columns:
    plt.plot(cumulative.index, cumulative[col],
             linewidth=1, label=col)
plt.title("Sector Cumulative Return Index (Event Dates Excluded)")
plt.xlabel("Date")
plt.ylabel("Index (Start = 100)")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
plt.tight_layout()
plt.savefig(OUT / "sector_cumulative_index.png", dpi=200)
plt.close()

# 10. 업종 간 격차 그래프
plt.figure(figsize=(13, 6))
plt.plot(spread.index, spread["spread"])
plt.title("Spread Between Highest and Lowest Sector Index")
plt.xlabel("Date")
plt.ylabel("Index Point Spread")
plt.tight_layout()
plt.savefig(OUT / "sector_return_spread.png", dpi=200)
plt.close()

# 11. 최종 요약
print("\n===== 최종 분석 결과 =====")
print("전체 거래일:", len(market_dates))
print("분석 대상 업종:", len(eligible))
print("공통 비교 거래일:", len(common))

if len(common):
    print("비교 기간:",
          common.index.min().date(), "~",
          common.index.max().date())
    print("초기 업종 간 격차:",
          round(spread["spread"].iloc[0], 2))
    print("최종 업종 간 격차:",
          round(spread["spread"].iloc[-1], 2))
    print("최대 업종 간 격차:",
          round(spread["spread"].max(), 2))
    print("최대 격차 날짜:",
          spread["spread"].idxmax().date())

print("\n===== 극단 수익률 점검 =====")
print("이벤트 매칭 행:", len(event_rows))
print("이벤트 제외 전 30% 초과:", len(extreme_before))
print("이벤트 제외 후 30% 초과:", len(extreme_after))
print("추가 확인 필요:", len(unverified))

print("\n===== 누적수익률 상위 10개 업종 =====")
if len(cumulative):
    print(
        cumulative.iloc[-1]
        .sort_values(ascending=False)
        .head(10).round(2)
    )

print("\n저장 위치:", OUT)
