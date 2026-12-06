
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 100)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

df = pd.read_parquet(
    DATA / "F3_1_estimation_errors.parquet"
)

df["code"] = df["code"].astype(str).str.zfill(6)

name_col = (
    "latest_name"
    if "latest_name" in df.columns
    else "name"
)

names = (
    df.sort_values("folder_date")
    .drop_duplicates("code", keep="last")
    .set_index("code")[name_col]
)

def summarize(data):
    result = (
        data.groupby("code")
        .agg(
            events=("sAPE", "size"),
            mean_sAPE=("sAPE", "mean"),
            median_sAPE=("sAPE", "median"),
            std_sAPE=("sAPE", "std"),
            MAE=("absolute_error", "mean")
        )
        .reset_index()
    )

    result.insert(
        1, "name", result["code"].map(names)
    )

    return result

base = summarize(df)

main_codes = base.loc[
    base["events"] >= 5, "code"
]

# ==========================================
# 1. 최소 관측 횟수별 순위 비교
# ==========================================

threshold_results = []

print("===== 최소 관측 횟수별 비교 =====")

for threshold in [1, 3, 5, 7, 9, 10]:

    temp = base.loc[
        base["events"] >= threshold
    ].copy()

    temp["min_events"] = threshold

    temp["rank"] = temp["mean_sAPE"].rank(
        ascending=False, method="min"
    )

    temp = temp.sort_values("rank")

    threshold_results.append(temp)

    print(f"\n--- 최소 {threshold}건 ---")
    print("종목 수:", len(temp))
    print("이벤트 수:", temp["events"].sum())

    print(
        temp[
            ["rank", "name", "events",
             "mean_sAPE", "median_sAPE"]
        ].head(5).to_string(index=False)
    )

threshold_results = pd.concat(
    threshold_results, ignore_index=True
)

# ==========================================
# 2. 반복적으로 발생하는 큰 오차
# ==========================================

df["error_over_25"] = df["sAPE"] > 25
df["error_over_50"] = df["sAPE"] > 50
df["error_over_100"] = df["sAPE"] > 100

persistence = (
    df.groupby("code")
    .agg(
        events=("sAPE", "size"),
        mean_sAPE=("sAPE", "mean"),
        median_sAPE=("sAPE", "median"),
        std_sAPE=("sAPE", "std"),
        over_25_count=("error_over_25", "sum"),
        over_50_count=("error_over_50", "sum"),
        over_100_count=("error_over_100", "sum")
    )
    .reset_index()
)

persistence.insert(
    1, "name", persistence["code"].map(names)
)

for threshold in [25, 50, 100]:
    persistence[f"over_{threshold}_pct"] = (
        persistence[f"over_{threshold}_count"]
        / persistence["events"] * 100
    )

persistence = persistence.sort_values(
    "mean_sAPE", ascending=False
)

print("\n===== 큰 추정 오차 반복 발생 =====")

print(
    persistence.loc[
        persistence["code"].isin(main_codes),
        [
            "name", "events", "mean_sAPE",
            "median_sAPE", "std_sAPE",
            "over_25_pct", "over_50_pct",
            "over_100_pct"
        ]
    ].to_string(index=False)
)

# ==========================================
# 3. 종목별 최대 오차 1건 제외
# ==========================================

largest_indices = (
    df.groupby("code")["sAPE"].idxmax()
)

trimmed = df.drop(index=largest_indices)

trim_summary = summarize(trimmed)

comparison = base.merge(
    trim_summary[
        ["code", "events", "mean_sAPE"]
    ].rename(columns={
        "events": "remaining_events",
        "mean_sAPE": "mean_sAPE_without_max"
    }),
    on="code",
    how="left"
)

comparison["mean_reduction"] = (
    comparison["mean_sAPE"]
    - comparison["mean_sAPE_without_max"]
)

comparison = comparison.loc[
    comparison["code"].isin(main_codes)
].copy()

comparison["original_rank"] = (
    comparison["mean_sAPE"]
    .rank(ascending=False, method="min")
)

comparison["trimmed_rank"] = (
    comparison["mean_sAPE_without_max"]
    .rank(ascending=False, method="min")
)

comparison["rank_change"] = (
    comparison["trimmed_rank"]
    - comparison["original_rank"]
)

comparison = comparison.sort_values(
    "original_rank"
)

print("\n===== 최대 오차 1건 제외 비교 =====")

print(
    comparison[
        [
            "name", "events", "remaining_events",
            "mean_sAPE", "mean_sAPE_without_max",
            "mean_reduction",
            "original_rank", "trimmed_rank"
        ]
    ].to_string(index=False)
)

# ==========================================
# 4. 극단 오차 제외 민감도 분석
# ==========================================

actual = df["operating_profit"]
forecast = df["estimated_profit"]

same_sign = (
    ((actual > 0) & (forecast > 0))
    | ((actual < 0) & (forecast < 0))
    | ((actual == 0) & (forecast == 0))
)

conditions = {
    "전체": pd.Series(True, index=df.index),
    "sAPE_200_제외": ~np.isclose(df["sAPE"], 200),
    "부호반전_제외": ~df["sign_crossing"],
    "동일부호만": same_sign,
    "최대오차1건제외": ~df.index.isin(largest_indices)
}

sensitivity = []
sensitivity_stocks = []

for label, condition in conditions.items():

    sub = df.loc[condition].copy()

    sensitivity.append({
        "condition": label,
        "events": len(sub),
        "stocks": sub["code"].nunique(),
        "mean_sAPE": sub["sAPE"].mean(),
        "median_sAPE": sub["sAPE"].median(),
        "MAE": sub["absolute_error"].mean()
    })

    temp = summarize(sub)

    # 기존 5건 이상 종목을 고정하여 비교
    temp = temp.loc[
        temp["code"].isin(main_codes)
    ].copy()

    temp["condition"] = label

    temp["rank"] = temp["mean_sAPE"].rank(
        ascending=False, method="min"
    )

    sensitivity_stocks.append(temp)

sensitivity = pd.DataFrame(sensitivity)

sensitivity_stocks = pd.concat(
    sensitivity_stocks, ignore_index=True
)

print("\n===== 전체 오차 민감도 =====")
print(sensitivity.to_string(index=False))

rank_table = sensitivity_stocks.pivot(
    index="code",
    columns="condition",
    values="rank"
)

rank_table.insert(
    0, "name", rank_table.index.map(names)
)

rank_table = rank_table.sort_values("전체")

print("\n===== 분석 조건별 종목 순위 =====")
print(rank_table.to_string())

# ==========================================
# 5. 순위 안정성
# ==========================================

rank_stability = []

original = (
    sensitivity_stocks.loc[
        sensitivity_stocks["condition"] == "전체"
    ]
    .set_index("code")["mean_sAPE"]
)

for label in conditions:

    other = (
        sensitivity_stocks.loc[
            sensitivity_stocks["condition"] == label
        ]
        .set_index("code")["mean_sAPE"]
    )

    matched = pd.concat(
        [original, other],
        axis=1,
        keys=["original", "alternative"]
    ).dropna()

    rho = (
        matched["original"].rank()
        .corr(matched["alternative"].rank())
    )

    rank_stability.append({
        "condition": label,
        "matched_stocks": len(matched),
        "spearman": rho
    })

rank_stability = pd.DataFrame(rank_stability)

print("\n===== 순위 안정성 =====")
print(rank_stability.to_string(index=False))

# ==========================================
# 6. 분기별 추정 오차
# ==========================================

quarter_summary = (
    df.groupby("period")
    .agg(
        events=("sAPE", "size"),
        stocks=("code", "nunique"),
        mean_sAPE=("sAPE", "mean"),
        median_sAPE=("sAPE", "median"),
        MAE=("absolute_error", "mean")
    )
    .reset_index()
    .sort_values("period")
)

print("\n===== 분기별 추정 오차 =====")
print(quarter_summary.to_string(index=False))

# ==========================================
# 7. 주요 종목의 분기별 오차
# ==========================================

selected_names = [
    "클리오",
    "애경산업",
    "씨앤씨인터내셔널",
    "토니모리",
    "잉글우드랩",
    "LG생활건강",
    "네오팜",
    "코스맥스",
    "에이피알"
]

selected = df.loc[
    df[name_col].isin(selected_names)
].copy()

quarter_matrix = selected.pivot_table(
    index=name_col,
    columns="period",
    values="sAPE",
    aggfunc="mean"
)

print("\n===== 주요 종목 분기별 sAPE =====")
print(quarter_matrix.to_string())

# ==========================================
# 8. 결과 저장
# ==========================================

outputs = {
    "threshold_sensitivity": threshold_results,
    "error_persistence": persistence,
    "largest_error_exclusion": comparison,
    "sensitivity": sensitivity,
    "stock_sensitivity": sensitivity_stocks,
    "rank_stability": rank_stability,
    "quarter_summary": quarter_summary
}

for name, table in outputs.items():
    table.to_csv(
        RESULTS / f"F3_1_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

quarter_matrix.to_csv(
    RESULTS / "F3_1_quarter_matrix.csv",
    encoding="utf-8-sig"
)

print("\n===== F3-1 추가 분석 저장 완료 =====")
