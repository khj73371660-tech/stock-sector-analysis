
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path.home() / "stock_project/cosmetics_analysis"
END = pd.Timestamp("2026-09-02")
CUTOFF = 4.46

df = pd.read_csv(
    OUT / "results/F1_2_stock_margin_change.csv",
    dtype={"code": str}
)

df["last_valid_date"] = pd.to_datetime(
    df["last_valid_date"], errors="coerce"
)

Y = "cumulative_return_pct"

# ======================================
# 1. 민감도 분석 표본 설정
# ======================================

same_year = (
    (df["initial_year"] == 2023)
    & (df["final_year"] == 2025)
)

same_basis = df["basis_match"]

same_end = df["last_valid_date"] == END

extreme_margin = df["code"].isin([
    "244460",  # 올리패스
    "048410"   # 현대바이오
])

extreme_return = df["code"].isin([
    "278470",  # 에이피알
    "123330"   # 제닉
])

samples = {
    "전체 표본": df,

    "올리패스·현대바이오 제외":
        df[~extreme_margin],

    "에이피알 제외":
        df[df["code"] != "278470"],

    "제닉 제외":
        df[df["code"] != "123330"],

    "에이피알·제닉 제외":
        df[~extreme_return],

    "극단값 4개 종목 제외":
        df[~extreme_margin & ~extreme_return],

    "2023년→2025년 동일 연도":
        df[same_year],

    "동일 회계 기준":
        df[same_basis],

    "종료일까지 관측":
        df[same_end],

    "동일 연도·회계 기준·종료일":
        df[same_year & same_basis & same_end],

    "동일 조건·극단값 제외":
        df[
            same_year
            & same_basis
            & same_end
            & ~extreme_margin
            & ~extreme_return
        ]
}


# ======================================
# 2. 상관관계 및 집단별 민감도 분석
# ======================================

results = []
group_results = []

for label, sample in samples.items():

    sample = sample.copy()

    sample["initial_group"] = np.where(
        sample["initial_margin"] >= CUTOFF,
        "고영업이익률",
        "저영업이익률"
    )

    sample["change_group"] = np.where(
        sample["margin_change"] > 0,
        "개선",
        "비개선"
    )

    sample["group"] = (
        sample["initial_group"]
        + "·"
        + sample["change_group"]
    )

    improved = sample[sample["margin_change"] > 0]
    not_improved = sample[sample["margin_change"] <= 0]

    low_improved = sample[
        sample["group"] == "저영업이익률·개선"
    ]

    high_not_improved = sample[
        sample["group"] == "고영업이익률·비개선"
    ]

    results.append({
        "sample": label,
        "stocks": len(sample),

        "initial_pearson":
            sample["initial_margin"].corr(sample[Y]),

        "change_pearson":
            sample["margin_change"].corr(sample[Y]),

        "initial_spearman":
            sample["initial_margin"].corr(
                sample[Y], method="spearman"
            ),

        "change_spearman":
            sample["margin_change"].corr(
                sample[Y], method="spearman"
            ),

        "improved_stocks": len(improved),
        "not_improved_stocks": len(not_improved),

        "improved_mean": improved[Y].mean(),
        "not_improved_mean": not_improved[Y].mean(),

        "improved_median": improved[Y].median(),
        "not_improved_median": not_improved[Y].median(),

        "improvement_mean_gap":
            improved[Y].mean()
            - not_improved[Y].mean(),

        "improvement_median_gap":
            improved[Y].median()
            - not_improved[Y].median(),

        "low_improved_stocks": len(low_improved),

        "high_not_improved_stocks":
            len(high_not_improved),

        "low_improved_mean": low_improved[Y].mean(),

        "high_not_improved_mean":
            high_not_improved[Y].mean(),

        "low_improved_median":
            low_improved[Y].median(),

        "high_not_improved_median":
            high_not_improved[Y].median(),

        "cross_mean_gap":
            low_improved[Y].mean()
            - high_not_improved[Y].mean(),

        "cross_median_gap":
            low_improved[Y].median()
            - high_not_improved[Y].median()
    })

    grouped = sample.groupby("group").agg(
        stocks=("code", "size"),
        mean_return=(Y, "mean"),
        median_return=(Y, "median"),
        positive_rate=(
            Y, lambda x: (x > 0).mean() * 100
        )
    ).reset_index()

    grouped.insert(0, "sample", label)

    group_results.append(grouped)

sens = pd.DataFrame(results)

group_sens = pd.concat(
    group_results, ignore_index=True
)


# ======================================
# 3. 개선 여부에 따른 전체 집단 비교
# ======================================

df["change_group"] = np.where(
    df["margin_change"] > 0,
    "개선",
    "비개선"
)

improvement_summary = df.groupby(
    "change_group"
).agg(
    stocks=("code", "size"),
    mean_margin_change=("margin_change", "mean"),
    median_margin_change=("margin_change", "median"),
    mean_return=(Y, "mean"),
    median_return=(Y, "median"),
    positive_rate=(
        Y, lambda x: (x > 0).mean() * 100
    )
)

print("===== 개선 여부에 따른 전체 집단 비교 =====")

print(
    improvement_summary.round(4).to_string()
)


# ======================================
# 4. 상관계수 민감도 분석 출력
# ======================================

print("\n===== 상관계수 민감도 분석 =====")

print(
    sens[[
        "sample",
        "stocks",
        "initial_pearson",
        "change_pearson",
        "initial_spearman",
        "change_spearman"
    ]]
    .round(4)
    .to_string(index=False)
)


# ======================================
# 5. 교수님 질문에 대한 직접 비교
# ======================================

print("\n===== 저수익성·개선 vs 고수익성·비개선 =====")

print(
    sens[[
        "sample",
        "low_improved_stocks",
        "high_not_improved_stocks",
        "low_improved_mean",
        "high_not_improved_mean",
        "cross_mean_gap",
        "low_improved_median",
        "high_not_improved_median",
        "cross_median_gap"
    ]]
    .round(4)
    .to_string(index=False)
)

print("\n===== 전체 개선·비개선 집단 수익률 격차 =====")

print(
    sens[[
        "sample",
        "improved_stocks",
        "not_improved_stocks",
        "improvement_mean_gap",
        "improvement_median_gap"
    ]]
    .round(4)
    .to_string(index=False)
)


# ======================================
# 6. 결과 저장
# ======================================

sens.to_csv(
    OUT / "results/F1_2_sensitivity.csv",
    index=False,
    encoding="utf-8-sig"
)

group_sens.to_csv(
    OUT / "results/F1_2_group_sensitivity.csv",
    index=False,
    encoding="utf-8-sig"
)

improvement_summary.to_csv(
    OUT / "results/F1_2_improvement_comparison.csv",
    encoding="utf-8-sig"
)

print("\n===== F1-2 민감도 분석 저장 완료 =====")
