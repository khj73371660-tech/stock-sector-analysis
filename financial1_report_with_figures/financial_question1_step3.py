from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question1"
START = pd.Timestamp("2024-03-27")

f = pd.read_parquet(ROOT / "analysis/financial_all.parquet")
f["date"] = pd.to_datetime(f["date"])
f["code"] = f["code"].astype(str).str.zfill(6)

f = (
    f[f["date"] <= START]
    .sort_values(["code", "date", "folder_date"])
    .drop_duplicates("code", keep="last")
)

parts = []
for i in range(1, 5):
    x = f[[
        "code",
        f"annual_period_{i}",
        f"annual_estimate_{i}",
        f"annual_영업이익률_{i}"
    ]].copy()

    x.columns = ["code", "period", "estimate", "margin"]
    parts.append(x)

m = pd.concat(parts, ignore_index=True)
m["period"] = m["period"].astype(str).str.extract(
    r"(\d{4}\.\d{2})"
)[0]
m["margin"] = pd.to_numeric(m["margin"], errors="coerce")

m = m[
    m["estimate"].eq(False)
    & m["period"].isin(["2022.12", "2023.12"])
    & np.isfinite(m["margin"])
].copy()

wide = m.pivot_table(
    index="code",
    columns="period",
    values="margin",
    aggfunc="first"
).dropna(subset=["2022.12", "2023.12"])

wide = wide.rename(columns={
    "2022.12": "margin_2022",
    "2023.12": "margin_2023"
}).reset_index()

wide["margin_change"] = (
    wide["margin_2023"] - wide["margin_2022"]
)

stocks = pd.read_csv(
    OUT / "step1_stock_data.csv",
    dtype={"code": str}
)

df = stocks.merge(wide, on="code", how="inner")

sector = df.groupby("sector").agg(
    n_stocks=("code", "nunique"),
    margin_level=("margin_2023", "mean"),
    margin_improvement=("margin_change", "mean"),
    mean_return=("return_pct", "mean")
).reset_index()

sector = sector[sector["n_stocks"] >= 5].copy()

# 영업이익률 수준과 개선 폭의 관계를 각각 비교
level_corr = sector["margin_level"].corr(
    sector["mean_return"], method="spearman"
)
change_corr = sector["margin_improvement"].corr(
    sector["mean_return"], method="spearman"
)

# 업종을 중앙값 기준으로 두 집단으로 나눔
level_median = sector["margin_level"].median()
change_median = sector["margin_improvement"].median()

sector["high_level"] = sector["margin_level"] > level_median
sector["improved_more"] = (
    sector["margin_improvement"] > change_median
)

level_high = sector.loc[
    sector["high_level"], "mean_return"
].mean()
level_low = sector.loc[
    ~sector["high_level"], "mean_return"
].mean()

change_high = sector.loc[
    sector["improved_more"], "mean_return"
].mean()
change_low = sector.loc[
    ~sector["improved_more"], "mean_return"
].mean()

df.to_csv(
    OUT / "step3_stock_data.csv",
    index=False, encoding="utf-8-sig"
)
sector.to_csv(
    OUT / "step3_sector_summary.csv",
    index=False, encoding="utf-8-sig"
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(
    sector["margin_level"], sector["mean_return"],
    alpha=0.7
)
axes[0].set_xlabel("2023 operating margin (%)")
axes[0].set_ylabel("Subsequent return (%)")
axes[0].set_title(f"Margin level: rho={level_corr:.3f}")

axes[1].scatter(
    sector["margin_improvement"], sector["mean_return"],
    alpha=0.7
)
axes[1].set_xlabel("Margin improvement (percentage points)")
axes[1].set_ylabel("Subsequent return (%)")
axes[1].set_title(f"Margin improvement: rho={change_corr:.3f}")

for ax in axes:
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(
    OUT / "step3_level_vs_improvement.png", dpi=200
)
plt.close()

print("===== 세부 질문 3 분석 =====")
print("두 연도 실적 보유 종목:", len(df))
print("분석 업종 수:", len(sector))

print("\n===== Spearman 상관계수 =====")
print(f"영업이익률 수준: {level_corr:.4f}")
print(f"영업이익률 개선 폭: {change_corr:.4f}")

print("\n===== 집단별 평균 누적수익률 =====")
print(f"영업이익률 높은 업종: {level_high:.2f}%")
print(f"영업이익률 낮은 업종: {level_low:.2f}%")
print(f"개선 폭 큰 업종: {change_high:.2f}%")
print(f"개선 폭 작은 업종: {change_low:.2f}%")

print("\n===== 영업이익률 개선 폭 상위 10개 업종 =====")
print(
    sector.nlargest(10, "margin_improvement")[
        ["sector", "n_stocks", "margin_level",
         "margin_improvement", "mean_return"]
    ].round(2).to_string(index=False)
)

print("\n===== 저장 완료 =====")
print(OUT / "step3_sector_summary.csv")
print(OUT / "step3_level_vs_improvement.png")
