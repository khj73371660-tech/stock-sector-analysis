from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "stock_project"
OUT = ROOT / "electrical_equipment_analysis"
OUT.mkdir(exist_ok=True)

START = pd.Timestamp("2026-04-08")
END = pd.Timestamp("2026-05-22")
SECTOR = "전기장비"

df = pd.read_parquet(
    ROOT / "corrected" / "price_trading_days.parquet",
    columns=[
        "date", "code", "name", "sector",
        "close", "volume"
    ]
)

df["date"] = pd.to_datetime(df["date"])
df["code"] = df["code"].astype(str).str.zfill(6)

df = df[
    (df["sector"] == SECTOR) &
    (df["date"].isin([START, END]))
].copy()

df["close"] = pd.to_numeric(df["close"], errors="coerce")
df["volume"] = pd.to_numeric(df["volume"], errors="coerce")

df = df[
    (df["close"] > 0) &
    (df["volume"] > 0)
]

prices = df.pivot_table(
    index=["code", "name"],
    columns="date",
    values="close",
    aggfunc="last"
)

total_codes = prices.shape[0]

both = prices.dropna(subset=[START, END]).copy()

both["return_pct"] = (
    both[END] / both[START] - 1
) * 100

both = both.sort_values(
    "return_pct", ascending=False
)

n = len(both)

print("===== 전기장비 업종 분석 =====")
print("기간:", START.date(), "~", END.date())
print("시작 또는 종료일 거래 종목:", total_codes)
print("양쪽 날짜 모두 거래한 종목:", n)
print("한쪽 날짜만 거래한 종목:", total_codes - n)

if n == 0:
    raise SystemExit("비교 가능한 종목이 없습니다.")

returns = both["return_pct"]

print("\n===== 종목별 수익률 분포 =====")
print("상승 종목:", int((returns > 0).sum()))
print("하락 종목:", int((returns < 0).sum()))
print("변동 없음:", int((returns == 0).sum()))
print("상승 종목 비율:", round((returns > 0).mean() * 100, 2), "%")
print("평균 수익률:", round(returns.mean(), 2), "%")
print("중앙값 수익률:", round(returns.median(), 2), "%")

top_n = min(5, n)
remaining = returns.iloc[top_n:]

print("\n===== 상위 5개 종목 영향 =====")
print("상위 5개 평균:", round(returns.head(top_n).mean(), 2), "%")
print("전체 평균:", round(returns.mean(), 2), "%")
print(
    "상위 5개 제외 평균:",
    round(remaining.mean(), 2) if len(remaining) else "계산 불가",
    "%"
)

print("\n===== 상승률 상위 15개 종목 =====")
print(
    both[["return_pct"]]
    .head(15)
    .round(2)
    .to_string()
)

print("\n===== 상승률 하위 15개 종목 =====")
print(
    both[["return_pct"]]
    .tail(15)
    .round(2)
    .to_string()
)

both.to_csv(
    OUT / "electrical_stock_returns.csv",
    encoding="utf-8-sig"
)

# 분포 그래프
plt.figure(figsize=(10, 6))
plt.hist(returns, bins=25, edgecolor="black", alpha=0.75)
plt.axvline(
    returns.mean(),
    color="red",
    linestyle="--",
    label=f"Mean: {returns.mean():.1f}%"
)
plt.axvline(
    returns.median(),
    color="blue",
    linestyle="--",
    label=f"Median: {returns.median():.1f}%"
)
plt.xlabel("Stock Return (%)")
plt.ylabel("Number of Stocks")
plt.title("Electrical Equipment: Stock Return Distribution")
plt.legend()
plt.tight_layout()
plt.savefig(
    OUT / "electrical_return_distribution.png",
    dpi=200
)
plt.close()

print("\n저장 위치:", OUT)
