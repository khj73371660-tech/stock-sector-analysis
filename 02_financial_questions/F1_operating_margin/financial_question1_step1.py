from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question1"
OUT.mkdir(exist_ok=True)

START = pd.Timestamp("2024-03-27")
END = pd.Timestamp("2026-09-02")

FIN = ROOT / "analysis/financial_all.parquet"
PRICE = ROOT / "corrected/price_trading_days.parquet"

# 1. 분석 시작 시점에 관측된 재무제표
f = pd.read_parquet(FIN)
f["date"] = pd.to_datetime(f["date"])
f["code"] = f["code"].astype(str).str.zfill(6)

f = f[f["date"] <= START].copy()
f = f.sort_values(["code", "date", "folder_date"])
f = f.drop_duplicates("code", keep="last")

# 2. 연간 확정 영업이익률을 세로 형태로 변환
parts = []

for i in range(1, 5):
    cols = {
        f"annual_period_{i}": "period",
        f"annual_estimate_{i}": "estimate",
        f"annual_영업이익률_{i}": "margin",
    }

    x = f[["code", "name", *cols.keys()]].rename(
        columns=cols
    ).copy()
    parts.append(x)

m = pd.concat(parts, ignore_index=True)

m["period_clean"] = (
    m["period"].astype(str).str.extract(r"(\d{4}\.\d{2})")[0]
)

m["period_date"] = pd.to_datetime(
    m["period_clean"],
    format="%Y.%m",
    errors="coerce"
)

m["margin"] = pd.to_numeric(m["margin"], errors="coerce")

# 추정치 제외, 시작일 이전 확정 실적만 사용
m = m[
    m["estimate"].eq(False)
    & m["period_date"].notna()
    & (m["period_date"] < START)
    & np.isfinite(m["margin"])
].copy()

# 종목별 가장 최근 확정 연간 실적
m = m.sort_values(["code", "period_date"])
m = m.drop_duplicates("code", keep="last")

print("===== 재무제표 기준 =====")
print("시작일:", START.date())
print("확정 영업이익률 보유 종목:", len(m))
print("실적 연도별 종목 수:")
print(m["period_clean"].value_counts().sort_index().to_string())

# 3. 시작일과 종료일 주가
p = pd.read_parquet(
    PRICE,
    columns=["date", "code", "name", "close", "sector"]
)
p["date"] = pd.to_datetime(p["date"])
p["code"] = p["code"].astype(str).str.zfill(6)
p["close"] = pd.to_numeric(p["close"], errors="coerce")

p = p[
    p["date"].isin([START, END])
    & p["close"].gt(0)
].copy()

p = p.sort_values(["code", "date"])
p = p.drop_duplicates(["code", "date"], keep="last")

start = p[p["date"].eq(START)][
    ["code", "sector", "close"]
].rename(columns={"close": "start_close"})

end = p[p["date"].eq(END)][
    ["code", "close"]
].rename(columns={"close": "end_close"})

stocks = start.merge(end, on="code", how="inner")
stocks = stocks.merge(
    m[["code", "name", "period_clean", "margin"]],
    on="code",
    how="inner"
)

stocks = stocks[
    stocks["sector"].notna()
    & stocks["sector"].astype(str).str.strip().ne("")
].copy()

stocks["return_pct"] = (
    stocks["end_close"] / stocks["start_close"] - 1
) * 100

stocks = stocks.replace([np.inf, -np.inf], np.nan)
stocks = stocks.dropna(subset=["margin", "return_pct"])

# 4. 업종별 비교
sector = stocks.groupby("sector").agg(
    n_stocks=("code", "nunique"),
    mean_margin=("margin", "mean"),
    median_margin=("margin", "median"),
    mean_return=("return_pct", "mean"),
    median_return=("return_pct", "median"),
).reset_index()

# 소수 종목 업종의 영향을 줄이기 위한 최소 기준
sector = sector[sector["n_stocks"] >= 5].copy()

pearson = sector["mean_margin"].corr(
    sector["mean_return"], method="pearson"
)
spearman = sector["mean_margin"].corr(
    sector["mean_return"], method="spearman"
)

# 5. 결과 저장
stocks.to_csv(
    OUT / "step1_stock_data.csv",
    index=False, encoding="utf-8-sig"
)
sector.to_csv(
    OUT / "step1_sector_summary.csv",
    index=False, encoding="utf-8-sig"
)

# 6. 산점도
plt.rcParams["axes.unicode_minus"] = False
plt.figure(figsize=(10, 7))

plt.scatter(
    sector["mean_margin"],
    sector["mean_return"],
    s=35 + sector["n_stocks"] * 2,
    alpha=0.65
)

plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)

plt.xlabel("Sector mean operating margin (%)")
plt.ylabel("Mean stock cumulative return (%)")
plt.title(
    "Operating Margin vs Subsequent Stock Return\n"
    f"Pearson={pearson:.3f}, Spearman={spearman:.3f}"
)
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(OUT / "step1_margin_vs_return.png", dpi=200)
plt.close()

# 7. 결과 출력
print("\n===== 분석 표본 =====")
print("주가·재무제표 결합 종목:", len(stocks))
print("5개 이상 종목이 있는 업종:", len(sector))

print("\n===== 상관계수 =====")
print(f"Pearson:  {pearson:.4f}")
print(f"Spearman: {spearman:.4f}")

print("\n===== 영업이익률 상위 10개 업종 =====")
print(
    sector.nlargest(10, "mean_margin")[
        ["sector", "n_stocks", "mean_margin", "mean_return"]
    ].round(2).to_string(index=False)
)

print("\n===== 누적수익률 상위 10개 업종 =====")
print(
    sector.nlargest(10, "mean_return")[
        ["sector", "n_stocks", "mean_margin", "mean_return"]
    ].round(2).to_string(index=False)
)

print("\n===== 저장된 결과 =====")
for path in sorted(OUT.glob("step1_*")):
    print(path)
