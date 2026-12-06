
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 250)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

df = pd.read_parquet(
    DATA / "F3_3_signed_errors.parquet"
).copy()

balanced = pd.read_parquet(
    DATA / "F3_2_balanced_forecasts.parquet"
).copy()

history = pd.read_parquet(
    DATA / "F3_2_forecast_history.parquet"
).copy()

for g in [df, balanced, history]:
    g["code"] = g["code"].astype(str).str.zfill(6)

name_col = "name" if "name" in df.columns else "stock_name"

df["period"] = df["period"].astype(str)

# 동일 종목코드의 기업명 통합
names = (
    df.sort_values("period")
    .drop_duplicates("code", keep="last")
    .set_index("code")[name_col]
)

df["unified_name"] = df["code"].map(names)

rng = np.random.default_rng(42)

B = 10000

# ==========================================
# 1. 기업 단위 클러스터 부트스트랩
# ==========================================

def cluster_ci(g, col):

    clusters = (
        g.groupby("code")[col]
        .agg(["sum", "count"])
    )

    sums = clusters["sum"].to_numpy()
    counts = clusters["count"].to_numpy()

    k = len(clusters)

    indices = rng.integers(
        0, k, size=(B, k)
    )

    estimates = (
        sums[indices].sum(axis=1)
        / counts[indices].sum(axis=1)
    )

    return np.quantile(
        estimates, [0.025, 0.975]
    )


def summarize(g):

    nonzero = g.loc[g["error"] != 0].copy()

    over = int((g["error"] < 0).sum())
    under = int((g["error"] > 0).sum())
    exact = int((g["error"] == 0).sum())

    nonzero["over_indicator"] = (
        nonzero["error"] < 0
    ).astype(float)

    if len(nonzero):

        p = binomtest(
            over,
            len(nonzero),
            p=0.5
        ).pvalue

        over_ci = cluster_ci(
            nonzero, "over_indicator"
        ) * 100

    else:
        p = np.nan
        over_ci = [np.nan, np.nan]

    spe_ci = cluster_ci(
        g, "signed_sPE"
    )

    error_ci = cluster_ci(
        g, "error"
    )

    return {

        "events": len(g),
        "stocks": g["code"].nunique(),

        "overestimated": over,
        "underestimated": under,
        "exact": exact,

        "overestimate_pct": (
            over / len(g) * 100
        ),

        "overestimate_nonzero_pct": (
            over / len(nonzero) * 100
            if len(nonzero) else np.nan
        ),

        "mean_error": g["error"].mean(),

        "median_error": g["error"].median(),

        "mean_signed_sPE": (
            g["signed_sPE"].mean()
        ),

        "median_signed_sPE": (
            g["signed_sPE"].median()
        ),

        "binomial_p": p,

        "over_ci_low": over_ci[0],
        "over_ci_high": over_ci[1],

        "spe_ci_low": spe_ci[0],
        "spe_ci_high": spe_ci[1],

        "error_ci_low": error_ci[0],
        "error_ci_high": error_ci[1]

    }


overall = pd.DataFrame([
    summarize(df)
])

print("===== 전체 추정 편향 통계적 검증 =====")
print(overall.T)

# ==========================================
# 2. 극단값 제외 민감도 분석
# ==========================================

largest = (
    df["error"].abs()
    .sort_values(ascending=False)
    .index
)

scenarios = {

    "전체": df,

    "sAPE_200_제외": df.loc[
        df["sAPE"] < 200 - 1e-9
    ],

    "sAPE_100이상_제외": df.loc[
        df["sAPE"] < 100
    ],

    "금액오차_상위1건_제외": df.drop(
        index=largest[:1]
    ),

    "금액오차_상위5건_제외": df.drop(
        index=largest[:5]
    ),

    "금액오차_상위10건_제외": df.drop(
        index=largest[:10]
    ),

    "2023년4분기_제외": df.loc[
        df["period"] != "2023.12"
    ]

}

rows = []

for label, g in scenarios.items():

    rows.append({
        "scenario": label,
        **summarize(g)
    })

sensitivity = pd.DataFrame(rows)

print("\n===== 극단값 제외 민감도 =====")
print(sensitivity.to_string(index=False))

# ==========================================
# 3. 기업 동일 가중치 분석
# ==========================================

firm_equal = (
    df.groupby("code")
    .agg(
        events=("error", "size"),
        overestimate_pct=("overestimate", "mean"),
        mean_signed_sPE=("signed_sPE", "mean"),
        mean_error=("error", "mean")
    )
    .reset_index()
)

firm_equal["overestimate_pct"] *= 100

firm_equal["name"] = (
    firm_equal["code"].map(names)
)

equal_summary = pd.DataFrame([{

    "stocks": len(firm_equal),

    "equal_weight_overestimate_pct": (
        firm_equal["overestimate_pct"].mean()
    ),

    "equal_weight_signed_sPE": (
        firm_equal["mean_signed_sPE"].mean()
    ),

    "equal_weight_error": (
        firm_equal["mean_error"].mean()
    ),

    "negative_mean_sPE_stocks": int(
        (firm_equal["mean_signed_sPE"] < 0).sum()
    ),

    "positive_mean_sPE_stocks": int(
        (firm_equal["mean_signed_sPE"] > 0).sum()
    )

}])

print("\n===== 기업 동일 가중치 결과 =====")
print(equal_summary.T)

# ==========================================
# 4. 기업별 편향 검정
# ==========================================

rows = []

for code, g in df.groupby("code"):

    over = int((g["error"] < 0).sum())
    under = int((g["error"] > 0).sum())
    exact = int((g["error"] == 0).sum())

    n = over + under

    p = (
        binomtest(over, n, 0.5).pvalue
        if n > 0 else np.nan
    )

    rows.append({

        "code": code,
        "name": names.loc[code],

        "events": len(g),

        "overestimated": over,
        "underestimated": under,
        "exact": exact,

        "overestimate_pct": (
            over / len(g) * 100
        ),

        "underestimate_pct": (
            under / len(g) * 100
        ),

        "mean_signed_sPE": (
            g["signed_sPE"].mean()
        ),

        "median_signed_sPE": (
            g["signed_sPE"].median()
        ),

        "mean_sAPE": g["sAPE"].mean(),

        "binomial_p": p

    })

stock_tests = pd.DataFrame(rows)

stock_tests["holm_p"] = np.nan

eligible = (
    (stock_tests["events"] >= 5)
    & stock_tests["binomial_p"].notna()
)

if eligible.any():

    stock_tests.loc[eligible, "holm_p"] = (
        multipletests(
            stock_tests.loc[
                eligible, "binomial_p"
            ],
            method="holm"
        )[1]
    )

stock_tests = stock_tests.sort_values(
    "mean_signed_sPE"
)

print("\n===== 종목코드 통합 기업별 편향 =====")
print(stock_tests.to_string(index=False))

print("\n===== 기업별 검정: 5건 이상 =====")
print(
    stock_tests.loc[eligible]
    .to_string(index=False)
)

# ==========================================
# 5. 분기별 편향 검정
# ==========================================

rows = []

for period, g in df.groupby("period"):

    rows.append({

        "period": period,
        **summarize(g)

    })

quarter_tests = pd.DataFrame(rows)

quarter_tests["holm_p"] = np.nan

valid = quarter_tests["binomial_p"].notna()

quarter_tests.loc[valid, "holm_p"] = (
    multipletests(
        quarter_tests.loc[
            valid, "binomial_p"
        ],
        method="holm"
    )[1]
)

print("\n===== 분기별 추정 편향 검정 =====")
print(quarter_tests.to_string(index=False))

# ==========================================
# 6. 동일 기업의 분기별 편향 변화
# ==========================================

comparisons = [
    ("2024.09", "2026.06"),
    ("2024.12", "2026.06"),
    ("2025.12", "2026.06")
]

rows = []
details = []

for start, end in comparisons:

    a = df.loc[
        df["period"] == start,
        ["code", "signed_sPE", "error"]
    ]

    b = df.loc[
        df["period"] == end,
        ["code", "signed_sPE", "error"]
    ]

    matched = a.merge(
        b,
        on="code",
        suffixes=("_start", "_end"),
        validate="one_to_one"
    )

    if matched.empty:
        continue

    matched["name"] = (
        matched["code"].map(names)
    )

    matched["start_period"] = start
    matched["end_period"] = end

    matched["spe_change"] = (
        matched["signed_sPE_end"]
        - matched["signed_sPE_start"]
    )

    matched["over_to_under"] = (
        (matched["error_start"] < 0)
        & (matched["error_end"] > 0)
    )

    matched["under_to_over"] = (
        (matched["error_start"] > 0)
        & (matched["error_end"] < 0)
    )

    change = matched["spe_change"]

    ci = cluster_ci(
        matched, "spe_change"
    )

    p = (
        wilcoxon(change).pvalue
        if (change != 0).any()
        else 1.0
    )

    rows.append({

        "start_period": start,
        "end_period": end,

        "common_stocks": len(matched),

        "start_overestimate_pct": (
            (matched["error_start"] < 0)
            .mean() * 100
        ),

        "end_overestimate_pct": (
            (matched["error_end"] < 0)
            .mean() * 100
        ),

        "start_mean_sPE": (
            matched["signed_sPE_start"].mean()
        ),

        "end_mean_sPE": (
            matched["signed_sPE_end"].mean()
        ),

        "mean_sPE_change": change.mean(),

        "median_sPE_change": change.median(),

        "over_to_under": int(
            matched["over_to_under"].sum()
        ),

        "under_to_over": int(
            matched["under_to_over"].sum()
        ),

        "wilcoxon_p": p,

        "change_ci_low": ci[0],
        "change_ci_high": ci[1]

    })

    details.append(matched)

quarter_matched = pd.DataFrame(rows)

quarter_matched["holm_p"] = (
    multipletests(
        quarter_matched["wilcoxon_p"],
        method="holm"
    )[1]
)

quarter_details = pd.concat(
    details, ignore_index=True
)

print("\n===== 동일 기업 분기 비교 =====")
print(quarter_matched.to_string(index=False))

print("\n===== 동일 기업별 방향 변화 =====")
print(
    quarter_details.sort_values(
        ["start_period", "spe_change"],
        ascending=[True, False]
    ).to_string(index=False)
)

# ==========================================
# 7. 균형 표본 시점별 편향 변화
# ==========================================

balanced["error"] = (
    balanced["actual_profit"]
    - balanced["forecast_profit"]
)

balanced["signed_sPE"] = (
    np.sign(balanced["error"])
    * balanced["sAPE"]
)

rows = []

for h in [90, 60, 30, 14, 7, 0]:

    g = balanced.loc[
        balanced["horizon"] == h
    ]

    rows.append({
        "horizon": h,
        **summarize(g)
    })

horizon_bias = pd.DataFrame(rows)

print("\n===== 균형 표본 시점별 편향 =====")
print(horizon_bias.to_string(index=False))

# ==========================================
# 8. 90일 전과 직전의 편향 방향 전환
# ==========================================

a = balanced.loc[
    balanced["horizon"] == 90
].copy()

b = balanced.loc[
    balanced["horizon"] == 0
].copy()

paired = a[[
    "forecast_event_id",
    "code",
    "error",
    "signed_sPE"
]].merge(

    b[[
        "forecast_event_id",
        "error",
        "signed_sPE"
    ]],

    on="forecast_event_id",

    suffixes=("_90", "_final"),

    validate="one_to_one"

)

def direction(x):

    return np.select(
        [x < 0, x > 0],
        ["과대추정", "과소추정"],
        default="일치"
    )

paired["direction_90"] = direction(
    paired["error_90"]
)

paired["direction_final"] = direction(
    paired["error_final"]
)

paired["signed_sPE_change"] = (
    paired["signed_sPE_final"]
    - paired["signed_sPE_90"]
)

transition = pd.crosstab(
    paired["direction_90"],
    paired["direction_final"]
).reindex(

    index=["과대추정", "과소추정", "일치"],
    columns=["과대추정", "과소추정", "일치"],

    fill_value=0

)

change_ci = cluster_ci(
    paired, "signed_sPE_change"
)

paired_summary = pd.DataFrame([{

    "events": len(paired),

    "stocks": paired["code"].nunique(),

    "initial_mean_sPE": (
        paired["signed_sPE_90"].mean()
    ),

    "final_mean_sPE": (
        paired["signed_sPE_final"].mean()
    ),

    "mean_sPE_change": (
        paired["signed_sPE_change"].mean()
    ),

    "change_ci_low": change_ci[0],
    "change_ci_high": change_ci[1]

}])

print("\n===== 90일 전 → 직전 편향 방향 전환 =====")
print(transition)

print("\n===== 균형 표본 편향 변화 요약 =====")
print(paired_summary.T)

# ==========================================
# 9. 전체 수정 이력의 최초·최종 편향
# ==========================================

history["forecast_date"] = pd.to_datetime(
    history["forecast_date"]
)

history = history.sort_values(
    "forecast_date"
)

first = history.drop_duplicates(
    "forecast_event_id", keep="first"
).copy()

last = history.drop_duplicates(
    "forecast_event_id", keep="last"
).copy()

rows = []

for label, g in [
    ("최초 관측 추정치", first),
    ("최종 관측 추정치", last)
]:

    g["error"] = (
        g["actual_profit"]
        - g["forecast_profit"]
    )

    g["signed_sPE"] = (
        np.sign(g["error"]) * g["sAPE"]
    )

    rows.append({

        "stage": label,
        **summarize(g)

    })

first_last = pd.DataFrame(rows)

print("\n===== 전체 182건 최초·최종 편향 =====")
print(first_last.to_string(index=False))

# ==========================================
# 10. 특정 기업 제외 민감도
# ==========================================

rows = []

for code in df["code"].unique():

    g = df.loc[
        df["code"] != code
    ]

    rows.append({

        "excluded_code": code,

        "excluded_name": names.loc[code],

        "events": len(g),

        "overestimate_pct": (
            (g["error"] < 0).mean() * 100
        ),

        "mean_signed_sPE": (
            g["signed_sPE"].mean()
        )

    })

loo = pd.DataFrame(rows).sort_values(
    "mean_signed_sPE"
)

print("\n===== 기업별 제외 민감도 =====")
print(loo.to_string(index=False))

# ==========================================
# 11. 결과 저장
# ==========================================

outputs = {

    "statistical_tests": overall,
    "sensitivity": sensitivity,

    "firm_equal_weight": firm_equal,
    "firm_equal_weight_summary": equal_summary,

    "stock_tests": stock_tests,
    "quarter_tests": quarter_tests,

    "quarter_matched_comparison": quarter_matched,
    "quarter_matched_details": quarter_details,

    "horizon_bias": horizon_bias,

    "bias_transition": transition.reset_index(),

    "paired_bias_details": paired,
    "paired_bias_summary": paired_summary,

    "first_last_bias": first_last,

    "leave_one_stock_out": loo

}

for name, table in outputs.items():

    path = RESULTS / f"F3_3_{name}.csv"

    table.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print("저장:", path.name)

print("\n===== F3-3 추가 분석 완료 =====")
