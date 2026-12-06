
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path.home() / "stock_project/cosmetics_analysis"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

CUTOFF = 4.46

# ======================================
# 1. 기존 F1-1 분석 결과 불러오기
# ======================================

base = pd.read_csv(
    OUT / "results/F1_1_final_stock_results.csv",
    dtype={"code": str}
)

base = base.rename(columns={
    "operating_margin": "initial_margin",
    "period": "initial_period",
    "basis": "initial_basis",
    "financial_date": "initial_financial_date"
})

base["code"] = base["code"].str.zfill(6)

base["initial_period"] = pd.to_datetime(
    base["initial_period"], errors="coerce"
)

print("F1-1 기존 표본:", len(base))


# ======================================
# 2. 재무제표 불러오기
# ======================================

fin = pd.read_parquet(
    OUT / "data/cosmetics_financial.parquet"
)

fin["code"] = fin["code"].astype(str).str.zfill(6)

for col in ["date", "folder_date"]:
    fin[col] = pd.to_datetime(
        fin[col], errors="coerce"
    )

fin = fin[
    fin["code"].isin(base["code"])
    & (fin["date"] <= END)
    & (fin["folder_date"] <= END)
].copy()


# ======================================
# 3. 종료 시점 최근 재무제표 추출
# ======================================

latest = (
    fin.sort_values(
        ["code", "date", "folder_date"]
    )
    .drop_duplicates("code", keep="last")
)

rows = []

for _, r in latest.iterrows():

    for slot in range(1, 5):

        period = r.get(f"annual_period_{slot}")
        estimate = r.get(f"annual_estimate_{slot}")
        basis = r.get(f"annual_basis_{slot}")

        margin = r.get(
            f"annual_영업이익률_{slot}"
        )

        # 추정 실적 제외
        if str(estimate).strip().lower() not in [
            "false", "0", "0.0", "n", "no"
        ]:
            continue

        if "E" in str(period).upper():
            continue

        period = pd.to_datetime(
            period, errors="coerce"
        )

        margin = pd.to_numeric(
            margin, errors="coerce"
        )

        if pd.isna(period) or pd.isna(margin):
            continue

        if period > END:
            continue

        if not np.isfinite(margin):
            continue

        rows.append({
            "code": r["code"],
            "final_financial_date": r["date"],
            "final_period": period,
            "final_basis": basis,
            "final_margin": margin
        })

final = pd.DataFrame(rows)

if final.empty:
    raise ValueError("종료 시점 확정 실적이 추출되지 않았습니다.")

final["consolidated"] = (
    final["final_basis"]
    .astype(str)
    .str.contains("연결", na=False)
)

final = (
    final.sort_values(
        ["code", "final_period", "consolidated"],
        ascending=[True, False, False]
    )
    .drop_duplicates("code", keep="first")
    .drop(columns="consolidated")
)

print("종료 시점 재무제표 확보:", len(final))


# ======================================
# 4. 초기 및 최종 영업이익률 결합
# ======================================

df = base.merge(
    final,
    on="code",
    how="left",
    validate="one_to_one"
)

df["margin_change"] = (
    df["final_margin"] - df["initial_margin"]
)

df["basis_match"] = (
    df["initial_basis"] == df["final_basis"]
)

df["initial_year"] = df["initial_period"].dt.year
df["final_year"] = df["final_period"].dt.year

df["last_valid_date"] = pd.to_datetime(
    df["last_valid_date"], errors="coerce"
)

# 최종 실적 누락 종목 확인
missing = df[df["final_margin"].isna()]

print("\n===== 최종 영업이익률 누락 종목 =====")

print(
    missing[["code", "name"]].to_string(index=False)
)

# 서로 다른 시기의 확정 실적이 있는 종목만 사용
valid = df[
    df["initial_margin"].notna()
    & df["final_margin"].notna()
    & (df["final_period"] > df["initial_period"])
].copy()

print("\n===== 영업이익률 비교 가능 표본 =====")
print("종목 수:", len(valid))

print("\n===== 재무제표 기준 연도 조합 =====")

print(
    valid.groupby(
        ["initial_year", "final_year"]
    ).size().to_string()
)

print("\n===== 회계 기준 일치 여부 =====")

print(
    valid["basis_match"].value_counts().to_string()
)


# ======================================
# 5. 네 가지 집단 분류
# ======================================

valid["initial_group"] = np.where(
    valid["initial_margin"] >= CUTOFF,
    "고영업이익률",
    "저영업이익률"
)

valid["change_group"] = np.where(
    valid["margin_change"] > 0,
    "개선",
    "비개선"
)

valid["group"] = (
    valid["initial_group"]
    + "·"
    + valid["change_group"]
)

print("\n===== 집단별 종목 수 =====")

print(
    valid["group"].value_counts().to_string()
)


# ======================================
# 6. 종목별 영업이익률 변화
# ======================================

cols = [
    "code",
    "name",
    "initial_margin",
    "final_margin",
    "margin_change",
    "cumulative_return_pct",
    "initial_year",
    "final_year",
    "basis_match",
    "valid_days",
    "group"
]

print("\n===== 영업이익률 개선 상위 10개 =====")

print(
    valid.nlargest(10, "margin_change")[cols]
    .round(4)
    .to_string(index=False)
)

print("\n===== 영업이익률 변화 하위 10개 =====")

print(
    valid.nsmallest(10, "margin_change")[cols]
    .round(4)
    .to_string(index=False)
)


# ======================================
# 7. 주요 종목 변화 확인
# ======================================

targets = [
    "제닉",
    "컬러레이",
    "에이피알",
    "한국콜마",
    "씨앤씨인터내셔널",
    "올리패스"
]

print("\n===== F1-1 주요 종목의 수익성 변화 =====")

print(
    df[df["name"].isin(targets)][[
        "code",
        "name",
        "initial_margin",
        "final_margin",
        "margin_change",
        "cumulative_return_pct",
        "initial_year",
        "final_year",
        "basis_match"
    ]]
    .round(4)
    .to_string(index=False)
)


# ======================================
# 8. 초기 수준과 변화량의 상관관계
# ======================================

Y = "cumulative_return_pct"

correlations = pd.DataFrame([
    {
        "variable": x,
        "pearson": valid[x].corr(valid[Y]),
        "spearman": valid[x].corr(
            valid[Y], method="spearman"
        )
    }
    for x in ["initial_margin", "margin_change"]
])

print("\n===== 초기 수준과 개선 정도의 상관관계 =====")

print(
    correlations.round(4).to_string(index=False)
)


# ======================================
# 9. 네 집단의 투자 성과 비교
# ======================================

summary = valid.groupby("group").agg(
    stocks=("code", "size"),
    mean_initial_margin=("initial_margin", "mean"),
    mean_final_margin=("final_margin", "mean"),
    mean_margin_change=("margin_change", "mean"),
    mean_return=(Y, "mean"),
    median_return=(Y, "median"),
    std_return=(Y, "std"),
    positive_rate=(
        Y, lambda x: (x > 0).mean() * 100
    )
)

print("\n===== 네 집단별 누적수익률 비교 =====")

print(summary.round(4).to_string())


# ======================================
# 10. 결과 저장
# ======================================

df.to_csv(
    OUT / "results/F1_2_all_matched_stocks.csv",
    index=False,
    encoding="utf-8-sig"
)

valid.to_csv(
    OUT / "results/F1_2_stock_margin_change.csv",
    index=False,
    encoding="utf-8-sig"
)

correlations.to_csv(
    OUT / "results/F1_2_correlation.csv",
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    OUT / "results/F1_2_group_comparison.csv",
    encoding="utf-8-sig"
)

print("\n===== F1-2 기초 분석 저장 완료 =====")
