
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 100)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

# ==========================================
# 1. 기존 F2-1 데이터 불러오기
# ==========================================

df = pd.read_parquet(DATA / "F2_1_final_events.parquet")

df["code"] = df["code"].astype(str).str.zfill(6)

for col in ["estimated_profit", "operating_profit"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

valid = (
    df["valid_surprise"].eq(True)
    & np.isfinite(df["estimated_profit"])
    & np.isfinite(df["operating_profit"])
)

errors = df.loc[valid].copy()

print("===== 분석 표본 =====")
print("전체 실적 이벤트:", len(df))
print("유효 추정치:", len(errors))
print("추정치 미확보 및 무효:", len(df) - len(errors))
print("유효 추정치 확보 종목:", errors["code"].nunique())
print("추정치 확보 비율:",
      round(len(errors) / len(df) * 100, 4), "%")

# ==========================================
# 2. 추정 오차 계산
# ==========================================

actual = errors["operating_profit"]
forecast = errors["estimated_profit"]

errors["error"] = actual - forecast
errors["absolute_error"] = errors["error"].abs()

denominator = actual.abs() + forecast.abs()

errors["sAPE"] = np.divide(
    200 * errors["absolute_error"].to_numpy(),
    denominator.to_numpy(),
    out=np.zeros(len(errors), dtype=float),
    where=denominator.to_numpy() > 0
)

errors["signed_sPE"] = np.divide(
    200 * errors["error"].to_numpy(),
    denominator.to_numpy(),
    out=np.zeros(len(errors), dtype=float),
    where=denominator.to_numpy() > 0
)

errors["error_group"] = np.select(
    [
        errors["error"] > 0,
        errors["error"] < 0
    ],
    [
        "추정치 상회",
        "추정치 하회"
    ],
    default="추정치 일치"
)

errors["sign_crossing"] = (
    (actual > 0) & (forecast < 0)
) | (
    (actual < 0) & (forecast > 0)
)

errors["sAPE_200"] = np.isclose(
    errors["sAPE"], 200
)

# ==========================================
# 3. 전체 추정 오차 분포
# ==========================================

overall = pd.DataFrame([{
    "events": len(errors),
    "stocks": errors["code"].nunique(),
    "mean_error": errors["error"].mean(),
    "MAE": errors["absolute_error"].mean(),
    "median_AE": errors["absolute_error"].median(),
    "mean_sAPE": errors["sAPE"].mean(),
    "median_sAPE": errors["sAPE"].median(),
    "std_sAPE": errors["sAPE"].std(),
    "q25_sAPE": errors["sAPE"].quantile(0.25),
    "q75_sAPE": errors["sAPE"].quantile(0.75),
    "min_sAPE": errors["sAPE"].min(),
    "max_sAPE": errors["sAPE"].max(),
    "sAPE_200_count": errors["sAPE_200"].sum(),
    "sign_crossing_count": errors["sign_crossing"].sum()
}])

print("\n===== 전체 추정 오차 분포 =====")
print(overall.T)

print("\n===== sAPE 분위수 =====")
print(
    errors["sAPE"].quantile(
        [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1]
    )
)

# ==========================================
# 4. 종목별 추정 오차 분포
# ==========================================

name_col = (
    "latest_name"
    if "latest_name" in errors.columns
    else "name"
)

names = (
    errors.sort_values("folder_date")
    .drop_duplicates("code", keep="last")
    .set_index("code")[name_col]
)

stock_summary = (
    errors.groupby("code")
    .agg(
        events=("sAPE", "size"),
        mean_actual=("operating_profit", "mean"),
        mean_forecast=("estimated_profit", "mean"),
        mean_error=("error", "mean"),
        MAE=("absolute_error", "mean"),
        median_AE=("absolute_error", "median"),
        mean_sAPE=("sAPE", "mean"),
        median_sAPE=("sAPE", "median"),
        std_sAPE=("sAPE", "std"),
        q25_sAPE=("sAPE", lambda x: x.quantile(0.25)),
        q75_sAPE=("sAPE", lambda x: x.quantile(0.75)),
        min_sAPE=("sAPE", "min"),
        max_sAPE=("sAPE", "max"),
        sAPE_200_count=("sAPE_200", "sum"),
        sign_crossing_count=("sign_crossing", "sum")
    )
    .reset_index()
)

stock_summary.insert(
    1, "name", stock_summary["code"].map(names)
)

stock_summary["IQR_sAPE"] = (
    stock_summary["q75_sAPE"]
    - stock_summary["q25_sAPE"]
)

stock_summary = stock_summary.sort_values(
    "mean_sAPE", ascending=False
)

print("\n===== 전체 종목별 추정 오차 =====")

show_cols = [
    "code", "name", "events",
    "MAE", "mean_sAPE", "median_sAPE",
    "std_sAPE", "IQR_sAPE", "sAPE_200_count"
]

print(
    stock_summary[show_cols]
    .to_string(index=False)
)

# ==========================================
# 5. 최소 5건 이상 종목 순위
# ==========================================

ranked = stock_summary.loc[
    stock_summary["events"] >= 5
].copy()

ranked["mean_sAPE_rank"] = (
    ranked["mean_sAPE"]
    .rank(method="min", ascending=False)
    .astype(int)
)

ranked["median_sAPE_rank"] = (
    ranked["median_sAPE"]
    .rank(method="min", ascending=False)
    .astype(int)
)

ranked["MAE_rank"] = (
    ranked["MAE"]
    .rank(method="min", ascending=False)
    .astype(int)
)

ranked = ranked.sort_values("mean_sAPE_rank")

print("\n===== 5건 이상 종목 비교 =====")
print("비교 종목 수:", len(ranked))
print("비교 이벤트 수:", ranked["events"].sum())

print(
    ranked[
        [
            "mean_sAPE_rank",
            "name",
            "events",
            "MAE",
            "mean_sAPE",
            "median_sAPE",
            "median_sAPE_rank",
            "MAE_rank"
        ]
    ].to_string(index=False)
)

print("\n===== 평균 sAPE가 가장 큰 5개 종목 =====")
print(ranked[show_cols].head(5).to_string(index=False))

print("\n===== 평균 sAPE가 가장 작은 5개 종목 =====")
print(
    ranked.sort_values("mean_sAPE")
    [show_cols].head(5).to_string(index=False)
)

# ==========================================
# 6. 추정 오차가 큰 개별 실적 사례
# ==========================================

case_cols = [
    "code",
    name_col,
    "period",
    "folder_date",
    "estimated_profit",
    "operating_profit",
    "error",
    "absolute_error",
    "sAPE"
]

largest_relative = errors.sort_values(
    ["sAPE", "absolute_error"],
    ascending=False
).head(20)

largest_absolute = errors.sort_values(
    "absolute_error", ascending=False
).head(20)

print("\n===== 상대 추정 오차 상위 20건 =====")
print(
    largest_relative[case_cols]
    .to_string(index=False)
)

print("\n===== 금액 기준 절대오차 상위 20건 =====")
print(
    largest_absolute[case_cols]
    .to_string(index=False)
)

# ==========================================
# 7. 추정 오차 구간별 분포
# ==========================================

errors["sAPE_group"] = pd.cut(
    errors["sAPE"],
    bins=[0, 10, 25, 50, 100, 200],
    labels=[
        "0~10%",
        "10~25%",
        "25~50%",
        "50~100%",
        "100~200%"
    ],
    include_lowest=True
)

distribution = (
    errors["sAPE_group"]
    .value_counts(sort=False)
    .rename("events")
    .reset_index()
)

distribution["share_pct"] = (
    distribution["events"] / len(errors) * 100
)

print("\n===== 추정 오차 구간별 분포 =====")
print(distribution.to_string(index=False))

# ==========================================
# 8. 분석 결과 저장
# ==========================================

errors.to_parquet(
    DATA / "F3_1_estimation_errors.parquet",
    index=False
)

overall.to_csv(
    RESULTS / "F3_1_overall_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

stock_summary.to_csv(
    RESULTS / "F3_1_stock_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

ranked.to_csv(
    RESULTS / "F3_1_stock_ranking.csv",
    index=False,
    encoding="utf-8-sig"
)

largest_relative[case_cols].to_csv(
    RESULTS / "F3_1_largest_relative_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

largest_absolute[case_cols].to_csv(
    RESULTS / "F3_1_largest_absolute_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

distribution.to_csv(
    RESULTS / "F3_1_error_distribution.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== F3-1 기초 분석 저장 완료 =====")
