from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "stock_project"
OUT = ROOT / "operating_margin_53sectors"
OUT.mkdir(exist_ok=True)

# 1. 세부질문 1에서 사용한 업종 목록
index_path = (
    ROOT / "sector_sensitivity" / "기본_업종지수.csv"
)

idx = pd.read_csv(index_path)

# 날짜 컬럼을 제외한 업종명 추출
sector_cols = [
    c for c in idx.columns
    if c not in ["date", "Unnamed: 0"]
]

# 숫자형 업종 지수 컬럼만 사용
sector_cols = [
    c for c in sector_cols
    if pd.to_numeric(idx[c], errors="coerce").notna().any()
]

sector_set = set(sector_cols)

print("===== 세부질문 1 업종 기준 =====")
print("업종 수:", len(sector_set))

# 2. 기존 기업-월 자료
panel = pd.read_csv(
    ROOT / "operating_margin_full_period"
    / "monthly_company_panel.csv",
    dtype={"code": str}
)

panel = panel[
    panel["sector"].isin(sector_set)
].copy()

print("\n===== 공통 업종 적용 =====")
print("기업-월 관측치:", len(panel))
print("실제 포함 업종:", panel["sector"].nunique())

# 3. 월별 업종 요약
sector_month = (
    panel.groupby(["month", "sector"])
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

sector_month = sector_month[
    sector_month["companies"] >= 5
].copy()

sector_month.to_csv(
    OUT / "monthly_sector_53.csv",
    index=False,
    encoding="utf-8-sig"
)

# 4. 월별 상관관계
corr_rows = []

for month, g in sector_month.groupby("month"):
    if len(g) < 5:
        continue

    corr_rows.append({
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

corr = pd.DataFrame(corr_rows)
corr.to_csv(
    OUT / "monthly_correlations_53.csv",
    index=False,
    encoding="utf-8-sig"
)

# 5. 월별 업종 순위 차이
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

summary = (
    sector_month.groupby("sector")
    .agg(
        observed_months=("month", "nunique"),
        avg_margin=("margin_median", "mean"),
        avg_monthly_return=("return_median", "mean"),
        avg_rising_pct=("rising_pct", "mean"),
        avg_rank_difference=("rank_difference", "mean")
    )
    .sort_values(
        "avg_rank_difference", ascending=False
    )
)

summary.to_csv(
    OUT / "sector_summary_53.csv",
    encoding="utf-8-sig"
)

# 6. 그림
plt.figure(figsize=(12, 5))
plt.plot(
    corr["month"],
    corr["spearman"],
    marker="o"
)
plt.axhline(0, color="gray", linestyle="--")
plt.xticks(rotation=70)
plt.ylabel("Spearman Correlation")
plt.title(
    "Operating Margin and Subsequent Returns: Common Sectors"
)
plt.tight_layout()
plt.savefig(
    OUT / "monthly_correlation_53.png",
    dpi=200
)
plt.close()

# 7. 출력
print("\n===== 공통 업종 분석 결과 =====")
print("분석 월:", corr["month"].nunique())
print("분석 업종:", sector_month["sector"].nunique())
print("업종-월 관측치:", len(sector_month))

print("\n===== 상관관계 요약 =====")
print("Spearman 평균:", round(corr["spearman"].mean(), 3))
print("Spearman 중앙값:", round(corr["spearman"].median(), 3))
print("양의 상관 월:", int((corr["spearman"] > 0).sum()))
print("음의 상관 월:", int((corr["spearman"] < 0).sum()))

print("\n===== 월별 상관관계 =====")
print(corr.round(3).to_string(index=False))

print("\n===== 수익성 대비 주가 성과 높은 업종 =====")
print(summary.head(10).round(2).to_string())

print("\n===== 수익성 대비 주가 성과 낮은 업종 =====")
print(summary.tail(10).round(2).to_string())

print("\n저장 위치:", OUT)
