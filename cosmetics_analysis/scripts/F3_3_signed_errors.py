
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 250)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

# ==========================================
# 1. 기존 F3-1 분석 자료 불러오기
# ==========================================

df = pd.read_parquet(
    DATA / "F3_1_estimation_errors.parquet"
).copy()

df["code"] = df["code"].astype(str).str.zfill(6)

df = df.loc[
    np.isfinite(df["error"])
    & np.isfinite(df["sAPE"])
].copy()

# 기존 오차 정의:
# error = 실제 영업이익 - 추정 영업이익

df["signed_sPE"] = (
    np.sign(df["error"]) * df["sAPE"]
)

df["bias_group"] = np.select(
    [
        df["error"] < 0,
        df["error"] > 0
    ],
    [
        "과대추정",
        "과소추정"
    ],
    default="일치"
)

df["overestimate"] = df["error"] < 0
df["underestimate"] = df["error"] > 0
df["exact"] = df["error"] == 0

print("===== 분석 대상 =====")
print("전체 이벤트:", len(df))
print("전체 기업:", df["code"].nunique())

# ==========================================
# 2. 전체 추정 편향
# ==========================================

def summarize(g):

    n = len(g)

    return pd.Series({

        "events": n,

        "stocks": g["code"].nunique(),

        "overestimated": int(
            g["overestimate"].sum()
        ),

        "underestimated": int(
            g["underestimate"].sum()
        ),

        "exact": int(
            g["exact"].sum()
        ),

        "overestimate_pct": (
            g["overestimate"].mean() * 100
        ),

        "underestimate_pct": (
            g["underestimate"].mean() * 100
        ),

        "exact_pct": (
            g["exact"].mean() * 100
        ),

        "mean_error": g["error"].mean(),

        "median_error": g["error"].median(),

        "MAE": g["error"].abs().mean(),

        "mean_signed_sPE": (
            g["signed_sPE"].mean()
        ),

        "median_signed_sPE": (
            g["signed_sPE"].median()
        ),

        "mean_sAPE": g["sAPE"].mean(),

        "median_sAPE": g["sAPE"].median(),

        "std_signed_sPE": (
            g["signed_sPE"].std()
        )

    })

overall = summarize(df).to_frame().T

print("\n===== 전체 추정 편향 =====")
print(overall.T)

# ==========================================
# 3. 과대추정과 과소추정의 오차 크기
# ==========================================

group_summary = (
    df.groupby("bias_group")
    .apply(summarize, include_groups=False)
    .reset_index()
)

print("\n===== 추정 방향별 오차 크기 =====")
print(group_summary.to_string(index=False))

# ==========================================
# 4. 기업별 추정 편향
# ==========================================

name_col = (
    "name" if "name" in df.columns
    else "stock_name"
)

stock_summary = (
    df.groupby(["code", name_col])
    .apply(
        lambda g: summarize(
            g.assign(code=g.name[0])
        ),
        include_groups=False
    )
    .reset_index()
)

stock_summary = stock_summary.rename(
    columns={name_col: "name"}
)

stock_summary["net_overestimate_pct"] = (
    stock_summary["overestimate_pct"]
    - stock_summary["underestimate_pct"]
)

stock_summary = stock_summary.sort_values(
    "mean_signed_sPE"
)

# 최소 5개 이벤트 기업 별도 비교
ranking = stock_summary.loc[
    stock_summary["events"] >= 5
].copy()

ranking["bias_direction"] = np.select(
    [
        ranking["mean_signed_sPE"] < 0,
        ranking["mean_signed_sPE"] > 0
    ],
    [
        "평균 과대추정",
        "평균 과소추정"
    ],
    default="평균 오차 0"
)

ranking["persistent_overestimate"] = (
    ranking["overestimate_pct"] >= 80
)

ranking["persistent_underestimate"] = (
    ranking["underestimate_pct"] >= 80
)

display_cols = [
    "name",
    "events",
    "overestimated",
    "underestimated",
    "exact",
    "overestimate_pct",
    "underestimate_pct",
    "mean_signed_sPE",
    "median_signed_sPE",
    "mean_sAPE"
]

print("\n===== 기업별 추정 편향: 전체 =====")
print(
    stock_summary[display_cols]
    .to_string(index=False)
)

print("\n===== 기업별 추정 편향: 5건 이상 =====")
print(
    ranking[display_cols]
    .to_string(index=False)
)

print("\n===== 과대추정 비율 80% 이상 =====")
print(
    ranking.loc[
        ranking["persistent_overestimate"],
        display_cols
    ].to_string(index=False)
)

print("\n===== 과소추정 비율 80% 이상 =====")
print(
    ranking.loc[
        ranking["persistent_underestimate"],
        display_cols
    ].to_string(index=False)
)

# ==========================================
# 5. 분기별 추정 편향
# ==========================================

quarter_summary = (
    df.groupby("period")
    .apply(summarize, include_groups=False)
    .reset_index()
    .sort_values("period")
)

print("\n===== 분기별 추정 편향 =====")

print(
    quarter_summary[[
        "period",
        "events",
        "stocks",
        "overestimated",
        "underestimated",
        "exact",
        "overestimate_pct",
        "underestimate_pct",
        "mean_signed_sPE",
        "median_signed_sPE",
        "mean_error"
    ]].to_string(index=False)
)

# ==========================================
# 6. 부호 포함 오차 분포
# ==========================================

bins = [
    -np.inf,
    -100,
    -50,
    -25,
    -10,
    0,
    10,
    25,
    50,
    100,
    np.inf
]

labels = [
    "-200~-100",
    "-100~-50",
    "-50~-25",
    "-25~-10",
    "-10~0",
    "0~10",
    "10~25",
    "25~50",
    "50~100",
    "100~200"
]

nonzero = df.loc[
    df["signed_sPE"] != 0
].copy()

nonzero["signed_error_range"] = pd.cut(
    nonzero["signed_sPE"],
    bins=bins,
    labels=labels,
    right=True
)

distribution = (
    nonzero["signed_error_range"]
    .value_counts(sort=False)
    .rename_axis("signed_error_range")
    .reset_index(name="events")
)

distribution["signed_error_range"] = (
    distribution["signed_error_range"]
    .astype(str)
)

distribution = pd.concat(
    [
        distribution.iloc[:5],
        pd.DataFrame({
            "signed_error_range": ["정확히 0"],
            "events": [int(df["exact"].sum())]
        }),
        distribution.iloc[5:]
    ],
    ignore_index=True
)

distribution["pct"] = (
    distribution["events"] / len(df) * 100
)

print("\n===== 부호 포함 오차 분포 =====")
print(distribution.to_string(index=False))

# ==========================================
# 7. 대표 과대추정 및 과소추정 사례
# ==========================================

over = (
    df.loc[df["overestimate"]]
    .sort_values(
        ["signed_sPE", "error"],
        ascending=[True, True]
    )
    .head(15)
)

under = (
    df.loc[df["underestimate"]]
    .sort_values(
        ["signed_sPE", "error"],
        ascending=[False, False]
    )
    .head(15)
)

case_cols = [
    "code",
    name_col,
    "period",
    "error",
    "signed_sPE",
    "sAPE"
]

print("\n===== 과대추정 상위 15건 =====")
print(over[case_cols].to_string(index=False))

print("\n===== 과소추정 상위 15건 =====")
print(under[case_cols].to_string(index=False))

# ==========================================
# 8. 1차 전체 시장 결과와 비교
# ==========================================

market_comparison = pd.DataFrame([

    {
        "sample": "전체 시장",
        "events": 5831,
        "overestimated": 3347,
        "underestimated": 2430,
        "exact": 54
    },

    {
        "sample": "화장품",
        "events": len(df),
        "overestimated": int(
            df["overestimate"].sum()
        ),
        "underestimated": int(
            df["underestimate"].sum()
        ),
        "exact": int(
            df["exact"].sum()
        )
    }

])

for col in [
    "overestimated",
    "underestimated",
    "exact"
]:

    market_comparison[f"{col}_pct"] = (
        market_comparison[col]
        / market_comparison["events"]
        * 100
    )

print("\n===== 전체 시장과 화장품 비교 =====")
print(market_comparison.to_string(index=False))

# ==========================================
# 9. 결과 저장
# ==========================================

df.to_parquet(
    DATA / "F3_3_signed_errors.parquet",
    index=False
)

outputs = {

    "overall_summary": overall,
    "direction_summary": group_summary,
    "stock_summary": stock_summary,
    "stock_ranking": ranking,
    "quarter_summary": quarter_summary,
    "signed_error_distribution": distribution,
    "largest_overestimates": over,
    "largest_underestimates": under,
    "market_comparison": market_comparison

}

for name, table in outputs.items():

    path = RESULTS / f"F3_3_{name}.csv"

    table.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print("저장:", path.name)

print("\n===== F3-3 기본 분석 완료 =====")
