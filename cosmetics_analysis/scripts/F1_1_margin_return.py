
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "cosmetics_analysis"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

# 1. 데이터 불러오기
price = pd.read_parquet(
    OUT / "data/cosmetics_price_history.parquet"
)

fin = pd.read_parquet(
    OUT / "data/cosmetics_financial.parquet"
)

for df in [price, fin]:
    df["date"] = pd.to_datetime(df["date"])
    df["folder_date"] = pd.to_datetime(df["folder_date"])
    df["code"] = df["code"].astype(str).str.zfill(6)

# 2. 기준일 화장품 종목 선정
base = price[
    (price["date"] == BASE) &
    (price["folder_date"] <= BASE) &
    (price["sector"].str.strip() == "화장품")
].copy()

base = base.sort_values("folder_date")
base = base.drop_duplicates("code", keep="last")

print("기준일 화장품 종목:", len(base))

# 우선주 제외
preferred = base["name"].str.contains(
    r"우(?:B|C)?$|[0-9]+우(?:B|C)?$",
    regex=True,
    na=False
)

print("\n제외 우선주:")
print(base.loc[preferred, ["code", "name"]].to_string(index=False))

base = base[~preferred].copy()

codes = set(base["code"])

print("\n우선주 제외 후:", len(base))

# 3. 기준일 이전 재무제표 추출
f = fin[
    (fin["date"] <= BASE) &
    (fin["folder_date"] <= BASE) &
    (fin["code"].isin(codes))
].copy()

f = f.sort_values(["code", "folder_date", "date"])

f = f.drop_duplicates("code", keep="last")

# 4. 연간 확정 영업이익률 추출
records = []

for _, row in f.iterrows():

    candidates = []

    for i in range(1, 5):

        period = row[f"annual_period_{i}"]
        basis = row[f"annual_basis_{i}"]
        estimate = row[f"annual_estimate_{i}"]

        margin = pd.to_numeric(
            row[f"annual_영업이익률_{i}"],
            errors="coerce"
        )

        if pd.isna(period) or pd.isna(margin):
            continue

        estimate_text = str(estimate).strip().lower()

        # 확정 실적으로 명확하게 확인되는 값만 사용
        if estimate_text not in [
            "false", "0", "0.0", "n", "no"
        ]:
            continue

        if "(E)" in str(period).upper():
            continue

        period_date = pd.to_datetime(
            str(period).replace("/", "-").replace(".", "-"),
            errors="coerce"
        )

        if pd.isna(period_date):
            continue

        period_date = period_date + pd.offsets.MonthEnd(0)

        if period_date > BASE:
            continue

        candidates.append({
            "code": row["code"],
            "name": row["name"],
            "financial_date": row["folder_date"],
            "period": period_date,
            "basis": basis,
            "operating_margin": margin
        })

    if candidates:

        candidates.sort(
            key=lambda x: (
                x["period"],
                "연결" in str(x["basis"])
            ),
            reverse=True
        )

        records.append(candidates[0])

margin_df = pd.DataFrame(
    records,
    columns=[
        "code", "name", "financial_date",
        "period", "basis", "operating_margin"
    ]
)

print("\n===== 영업이익률 추출 =====")
print("재무제표 확보 종목:", len(f))
print("확정 영업이익률 확보 종목:", len(margin_df))

if margin_df.empty:
    print("\n추정치 구분 실제 값:")
    for i in range(1, 5):
        print(
            f[f"annual_estimate_{i}"]
            .value_counts(dropna=False)
        )
    raise ValueError("확정 실적 구분 형식 확인 필요")

# 5. 종목별 일별 수익률 계산
p = price[
    (price["code"].isin(codes)) &
    (price["date"] > BASE) &
    (price["date"] <= END)
].copy()

p = p.sort_values(["code", "date", "folder_date"])

p = p.drop_duplicates(
    ["code", "date"], keep="last"
)

p["daily_return"] = (
    p["close"] / p["prev_close"] - 1
)

valid = (
    (p["close"] > 0) &
    (p["prev_close"] > 0) &
    (p["volume"] > 0) &
    (p["daily_return"].abs() <= 0.30)
)

print("\n극단 수익률 제외 건수:",
      (p["daily_return"].abs() > 0.30).sum())

p = p[valid].copy()

# 6. 종목별 복리 누적수익률
returns = p.groupby("code").agg(
    cumulative_return_pct=(
        "daily_return",
        lambda x: ((1 + x).prod() - 1) * 100
    ),
    valid_days=("date", "nunique"),
    last_valid_date=("date", "max")
).reset_index()

# 종료일에도 관측되는 종목
end_codes = set(
    price.loc[
        (price["date"] == END) &
        (price["close"] > 0),
        "code"
    ]
)

returns = returns[
    (returns["valid_days"] >= 60) &
    (returns["code"].isin(end_codes))
].copy()

# 7. 영업이익률과 수익률 결합
result = margin_df.merge(
    returns,
    on="code",
    how="inner"
)

result = result.replace(
    [np.inf, -np.inf], np.nan
).dropna(
    subset=[
        "operating_margin",
        "cumulative_return_pct"
    ]
)

if len(result) < 3:
    raise ValueError("상관분석 가능 종목 부족")

# 8. 상관분석
pearson = result["operating_margin"].corr(
    result["cumulative_return_pct"],
    method="pearson"
)

spearman = result["operating_margin"].corr(
    result["cumulative_return_pct"],
    method="spearman"
)

# 9. 영업이익률 중앙값 기준 집단 비교
median_margin = result["operating_margin"].median()

result["margin_group"] = np.where(
    result["operating_margin"] >= median_margin,
    "고영업이익률",
    "저영업이익률"
)

group_summary = result.groupby("margin_group").agg(
    n_stocks=("code", "nunique"),
    mean_margin=("operating_margin", "mean"),
    median_margin=("operating_margin", "median"),
    mean_return=("cumulative_return_pct", "mean"),
    median_return=("cumulative_return_pct", "median"),
    positive_return_pct=(
        "cumulative_return_pct",
        lambda x: (x > 0).mean() * 100
    )
)

# 10. 결과 저장
result.to_csv(
    OUT / "results/F1_1_stock_margin_return.csv",
    index=False,
    encoding="utf-8-sig"
)

group_summary.to_csv(
    OUT / "results/F1_1_group_comparison.csv",
    encoding="utf-8-sig"
)

pd.DataFrame([{
    "n_stocks": len(result),
    "pearson": pearson,
    "spearman": spearman,
    "median_margin": median_margin
}]).to_csv(
    OUT / "results/F1_1_correlation.csv",
    index=False,
    encoding="utf-8-sig"
)

# 11. 결과 출력
print("\n===== F1-1 분석 결과 =====")
print("최종 분석 종목:", len(result))
print(f"Pearson 상관계수: {pearson:.4f}")
print(f"Spearman 상관계수: {spearman:.4f}")
print(f"영업이익률 중앙값: {median_margin:.4f}%")

print("\n===== 영업이익률 집단별 비교 =====")
print(group_summary.round(4).to_string())

print("\n===== 종목별 분석 결과 =====")
print(
    result.sort_values(
        "operating_margin",
        ascending=False
    )[
        [
            "code", "name", "period",
            "operating_margin",
            "cumulative_return_pct",
            "valid_days"
        ]
    ].round(4).to_string(index=False)
)

print("\n===== 최종 분석 제외 종목 =====")
print(
    base.loc[
        ~base["code"].isin(result["code"]),
        ["code", "name"]
    ].to_string(index=False)
)

print("\n===== F1-1 결과 저장 완료 =====")
