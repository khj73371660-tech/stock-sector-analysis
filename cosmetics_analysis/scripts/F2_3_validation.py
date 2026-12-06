
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

ROOT = Path.home() / "stock_project"
OUT = ROOT / "cosmetics_analysis"
RES = OUT / "results"

rng = np.random.default_rng(42)
B = 10000

# ======================================
# 1. 기존 분석 결과 불러오기
# ======================================

w = pd.read_csv(
    RES / "F2_3_window_events.csv",
    dtype={"code": str}
)

w["code"] = w["code"].str.zfill(6)

w = w[
    w["surprise_group"].isin([
        "추정치 상회",
        "추정치 하회"
    ])
].copy()

BEAT = "추정치 상회"
MISS = "추정치 하회"

metrics = [
    "raw_return",
    "market_CAR",
    "sector_CAR"
]

windows = [
    "관측 이전 10일",
    "관측 이전 5일",
    "관측 당일",
    "관측일~1일",
    "관측일~3일",
    "관측일~5일",
    "관측일~10일",
    "관측 이후 1~3일",
    "관측 이후 4~10일"
]

print("상회·하회 이벤트:", w["event_id"].nunique())
print("분석 종목:", w["code"].nunique())

# ======================================
# 2. 종목 단위 군집 부트스트랩
# ======================================

def cluster_bootstrap(g, col):

    table = (
        g.groupby(["code", "surprise_group"])[col]
        .agg(["sum", "count"])
        .unstack(fill_value=0)
    )

    codes = table.index
    n = len(codes)

    beat_sum = table[("sum", BEAT)].to_numpy()
    miss_sum = table[("sum", MISS)].to_numpy()

    beat_n = table[("count", BEAT)].to_numpy()
    miss_n = table[("count", MISS)].to_numpy()

    idx = rng.integers(
        0, n, size=(B, n)
    )

    bs = beat_sum[idx].sum(axis=1)
    ms = miss_sum[idx].sum(axis=1)

    bn = beat_n[idx].sum(axis=1)
    mn = miss_n[idx].sum(axis=1)

    valid = (bn > 0) & (mn > 0)

    boot = (
        bs[valid] / bn[valid]
        - ms[valid] / mn[valid]
    )

    if len(boot) == 0:
        return np.nan, np.nan, 0

    lower, upper = np.percentile(
        boot, [2.5, 97.5]
    )

    return lower, upper, len(boot)

# ======================================
# 3. 평균 차이 검정
# ======================================

test_rows = []

for window in windows:

    g = w[w["window"].eq(window)]

    for col in metrics:

        beat = g.loc[
            g["surprise_group"].eq(BEAT),
            col
        ].dropna()

        miss = g.loc[
            g["surprise_group"].eq(MISS),
            col
        ].dropna()

        t, p = stats.ttest_ind(
            beat, miss,
            equal_var=False
        )

        lo, hi, n_boot = cluster_bootstrap(
            g, col
        )

        test_rows.append({
            "window": window,
            "metric": col,
            "beat_events": len(beat),
            "miss_events": len(miss),
            "stocks": g["code"].nunique(),
            "beat_mean": beat.mean(),
            "miss_mean": miss.mean(),
            "mean_gap": beat.mean() - miss.mean(),
            "median_gap": beat.median() - miss.median(),
            "welch_t": t,
            "welch_p": p,
            "cluster_ci_lower": lo,
            "cluster_ci_upper": hi,
            "cluster_ci_excludes_zero": (
                lo > 0 or hi < 0
            ),
            "bootstrap_samples": n_boot
        })

tests = pd.DataFrame(test_rows)

# Holm 보정: 전체 27개 Welch 검정

pvals = tests["welch_p"].to_numpy()
order = np.argsort(pvals)

adjusted = np.maximum.accumulate(
    pvals[order]
    * (len(pvals) - np.arange(len(pvals)))
)

holm = np.empty(len(pvals))
holm[order] = np.minimum(adjusted, 1)

tests["welch_holm_p"] = holm

print("\n===== 집단 간 수익률 차이 검정 =====")

print(
    tests[[
        "window",
        "metric",
        "mean_gap",
        "welch_p",
        "welch_holm_p",
        "cluster_ci_lower",
        "cluster_ci_upper",
        "cluster_ci_excludes_zero"
    ]].round(4).to_string(index=False)
)

# ======================================
# 4. 동일 기업 내 상회·하회 비교
# ======================================

within_rows = []
within_details = []

for window in windows:

    g = w[w["window"].eq(window)]

    for col in metrics:

        table = (
            g.groupby([
                "code",
                "surprise_group"
            ])[col]
            .mean()
            .unstack()
            .dropna(subset=[BEAT, MISS])
        )

        diff = table[BEAT] - table[MISS]

        if len(diff) < 2:
            continue

        t, p = stats.ttest_1samp(
            diff, popmean=0
        )

        arr = diff.to_numpy()

        idx = rng.integers(
            0, len(arr),
            size=(B, len(arr))
        )

        boot = arr[idx].mean(axis=1)

        lo, hi = np.percentile(
            boot, [2.5, 97.5]
        )

        within_rows.append({
            "window": window,
            "metric": col,
            "stocks": len(diff),
            "mean_within_gap": diff.mean(),
            "median_within_gap": diff.median(),
            "positive_stock_pct": (
                diff > 0
            ).mean() * 100,
            "paired_p": p,
            "bootstrap_ci_lower": lo,
            "bootstrap_ci_upper": hi
        })

        for code, value in diff.items():

            within_details.append({
                "window": window,
                "metric": col,
                "code": code,
                "beat_mean": table.loc[code, BEAT],
                "miss_mean": table.loc[code, MISS],
                "within_gap": value
            })

within = pd.DataFrame(within_rows)
within_detail = pd.DataFrame(within_details)

print("\n===== 동일 기업 내 상회·하회 비교 =====")

print(
    within.round(4).to_string(index=False)
)

# ======================================
# 5. 민감도 분석
# ======================================

focus_windows = [
    "관측 이전 10일",
    "관측 이전 5일",
    "관측 당일",
    "관측일~10일"
]

sensitivity_rows = []

for window in focus_windows:

    g = w[w["window"].eq(window)].copy()

    samples = {
        "전체": g,

        "관측 간격 1일":
            g[g["gap_days"].eq(1)],

        "관측 간격 3일 이내":
            g[g["gap_days"].le(3)],

        "관측일과 반응일 동일":
            g[g["alignment_gap_days"].eq(0)],

        "극단 실적 오차 제외":
            g[g["signed_surprise_pct"].abs() < 200]
    }

    for col in metrics:

        q01 = g[col].quantile(0.01)
        q99 = g[col].quantile(0.99)

        local_samples = samples.copy()

        local_samples["수익률 상하위 1% 제외"] = (
            g[g[col].between(q01, q99)]
        )

        for label, sample in local_samples.items():

            beat = sample.loc[
                sample["surprise_group"].eq(BEAT),
                col
            ]

            miss = sample.loc[
                sample["surprise_group"].eq(MISS),
                col
            ]

            if beat.empty or miss.empty:
                continue

            sensitivity_rows.append({
                "window": window,
                "metric": col,
                "sample": label,
                "beat_events": len(beat),
                "miss_events": len(miss),
                "stocks": sample["code"].nunique(),
                "beat_mean": beat.mean(),
                "miss_mean": miss.mean(),
                "mean_gap": beat.mean() - miss.mean(),
                "median_gap": beat.median() - miss.median()
            })

sensitivity = pd.DataFrame(sensitivity_rows)

print("\n===== 민감도 분석: 시장·업종 CAR =====")

print(
    sensitivity[
        sensitivity["metric"].isin([
            "market_CAR",
            "sector_CAR"
        ])
    ].round(4).to_string(index=False)
)

# ======================================
# 6. 개별 기업 제외 민감도
# ======================================

loo_rows = []

for window in focus_windows:

    g = w[w["window"].eq(window)]

    for col in metrics:

        for code in g["code"].unique():

            sample = g[g["code"].ne(code)]

            beat = sample.loc[
                sample["surprise_group"].eq(BEAT),
                col
            ]

            miss = sample.loc[
                sample["surprise_group"].eq(MISS),
                col
            ]

            if beat.empty or miss.empty:
                continue

            name = g.loc[
                g["code"].eq(code),
                "name"
            ].iloc[-1]

            loo_rows.append({
                "window": window,
                "metric": col,
                "excluded_code": code,
                "excluded_name": name,
                "mean_gap": beat.mean() - miss.mean(),
                "median_gap": beat.median() - miss.median()
            })

loo = pd.DataFrame(loo_rows)

loo_summary = (
    loo.groupby(["window", "metric"])
    .agg(
        exclusions=("excluded_code", "nunique"),
        min_mean_gap=("mean_gap", "min"),
        max_mean_gap=("mean_gap", "max"),
        min_median_gap=("median_gap", "min"),
        max_median_gap=("median_gap", "max"),
        positive_gap_pct=(
            "mean_gap",
            lambda x: (x > 0).mean() * 100
        )
    )
    .reset_index()
)

print("\n===== 개별 기업 제외 민감도 =====")

print(
    loo_summary.round(4).to_string(index=False)
)

# ======================================
# 7. 결과 저장
# ======================================

for name, df in [
    ("statistical_tests", tests),
    ("within_stock_comparison", within),
    ("within_stock_details", within_detail),
    ("sensitivity", sensitivity),
    ("leave_one_stock_out", loo),
    ("leave_one_stock_out_summary", loo_summary)
]:

    df.to_csv(
        RES / f"F2_3_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n===== F2-3 통계 검정 및 민감도 분석 완료 =====")
