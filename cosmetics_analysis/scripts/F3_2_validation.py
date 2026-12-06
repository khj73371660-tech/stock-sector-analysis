
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr, binomtest

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)
pd.set_option("display.max_rows", 100)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

history = pd.read_parquet(
    DATA / "F3_2_forecast_history.parquet"
)

balanced = pd.read_parquet(
    DATA / "F3_2_balanced_forecasts.parquet"
)

revision = pd.read_csv(
    RESULTS / "F3_2_revision_summary.csv",
    dtype={"code": str, "period": str}
)

comparison = pd.read_csv(
    RESULTS / "F3_2_event_improvement.csv",
    dtype={"code": str, "period": str}
)

for df in [history, balanced, revision, comparison]:
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["period"] = df["period"].astype(str)

for col in ["forecast_date", "actual_date"]:
    history[col] = pd.to_datetime(history[col])
    balanced[col] = pd.to_datetime(balanced[col])

HORIZONS = [90, 60, 30, 14, 7, 0]

# ==========================================
# 1. 추정치 자체의 변화 여부
# ==========================================

forecast_matrix = balanced.pivot(
    index="forecast_event_id",
    columns="horizon",
    values="forecast_profit"
).reindex(columns=HORIZONS)

error_matrix = balanced.pivot(
    index="forecast_event_id",
    columns="horizon",
    values="sAPE"
).reindex(columns=HORIZONS)

date_matrix = balanced.pivot(
    index="forecast_event_id",
    columns="horizon",
    values="forecast_date"
).reindex(columns=HORIZONS)

pairs = [
    (90, 60),
    (60, 30),
    (30, 14),
    (14, 7),
    (7, 0),
    (90, 0)
]

interval_rows = []

for start, end in pairs:

    forecast_change = (
        forecast_matrix[end] - forecast_matrix[start]
    )

    error_change = (
        error_matrix[start] - error_matrix[end]
    )

    changed = forecast_change.abs() > 1e-9
    error_same = error_change.abs() <= 1e-9

    same_date = (
        date_matrix[start] == date_matrix[end]
    )

    interval_rows.append({
        "start_horizon": start,
        "end_horizon": end,
        "events": len(forecast_change),
        "forecast_changed": changed.sum(),
        "forecast_unchanged": (~changed).sum(),
        "upward": (forecast_change > 1e-9).sum(),
        "downward": (forecast_change < -1e-9).sum(),
        "changed_but_error_same": (
            changed & error_same
        ).sum(),
        "same_observation_date": same_date.sum(),
        "forecast_changed_pct": changed.mean() * 100,
        "mean_absolute_revision": (
            forecast_change.abs().mean()
        )
    })

interval_summary = pd.DataFrame(interval_rows)

print("===== 구간별 실제 추정치 변화 =====")
print(interval_summary.to_string(index=False))

# ==========================================
# 2. 마지막 일주일의 전체 수정 이력
# ==========================================

late = history.loc[
    history["days_before"].between(1, 7)
].copy()

late_summary = (
    late.groupby("forecast_event_id")
    .agg(
        code=("code", "first"),
        name=("stock_name", "first"),
        period=("period", "first"),
        observations=("forecast_profit", "size"),
        revisions=("is_revision", "sum"),
        first_forecast=("forecast_profit", "first"),
        last_forecast=("forecast_profit", "last")
    )
    .reset_index()
)

late_summary["balanced_sample"] = (
    late_summary["forecast_event_id"].isin(
        forecast_matrix.index
    )
)

print("\n===== 마지막 일주일 실제 수정 이력 =====")
print("관측 가능 이벤트:", len(late_summary))
print("전체 수정 횟수:", late_summary["revisions"].sum())
print(
    "수정 발생 이벤트:",
    late_summary["revisions"].gt(0).sum()
)

print(
    "균형 표본 수정 횟수:",
    late_summary.loc[
        late_summary["balanced_sample"],
        "revisions"
    ].sum()
)

print(
    late_summary.loc[
        late_summary["revisions"] > 0
    ].to_string(index=False)
)

# ==========================================
# 3. 90일 전과 직전의 통계적 비교
# ==========================================

change = comparison["sAPE_improvement"].to_numpy()

nonzero = change[np.abs(change) > 1e-9]

if len(nonzero) > 0:
    wilcoxon_result = wilcoxon(nonzero)

    sign_result = binomtest(
        int((nonzero > 0).sum()),
        len(nonzero),
        p=0.5,
        alternative="two-sided"
    )

    wilcoxon_p = wilcoxon_result.pvalue
    sign_p = sign_result.pvalue
else:
    wilcoxon_p = np.nan
    sign_p = np.nan

# 동일 기업 내 반복 관측을 고려한
# 종목 단위 클러스터 부트스트랩

rng = np.random.default_rng(42)
B = 10000

clusters = [
    group["sAPE_improvement"].to_numpy()
    for _, group in comparison.groupby("code")
]

cluster_count = len(clusters)

bootstrap_means = np.empty(B)

for b in range(B):

    sampled = rng.integers(
        0, cluster_count, size=cluster_count
    )

    values = np.concatenate([
        clusters[i] for i in sampled
    ])

    bootstrap_means[b] = values.mean()

ci_low, ci_high = np.percentile(
    bootstrap_means, [2.5, 97.5]
)

test_summary = pd.DataFrame([{
    "events": len(change),
    "stocks": cluster_count,
    "mean_improvement": change.mean(),
    "median_improvement": np.median(change),
    "wilcoxon_p_unadjusted": wilcoxon_p,
    "sign_test_p_unadjusted": sign_p,
    "cluster_bootstrap_ci_low": ci_low,
    "cluster_bootstrap_ci_high": ci_high
}])

print("\n===== 추정 정확성 개선 통계 검증 =====")
print(test_summary.to_string(index=False))

# ==========================================
# 4. 수정 횟수와 추정 정확성의 관계
# ==========================================

# 균형 표본의 90일 시점 이후부터
# 직전 시점까지의 수정 횟수만 계산

revision_rows = []

for event_id, group in balanced.groupby(
    "forecast_event_id"
):

    first_date = group.loc[
        group["horizon"] == 90,
        "forecast_date"
    ].iloc[0]

    last_date = group.loc[
        group["horizon"] == 0,
        "forecast_date"
    ].iloc[0]

    revision_rows.append({
        "forecast_event_id": event_id,
        "start_date": first_date,
        "end_date": last_date
    })

windows = pd.DataFrame(revision_rows)

window_history = history.merge(
    windows,
    on="forecast_event_id",
    how="inner"
)

window_history = window_history.loc[
    (
        window_history["forecast_date"]
        > window_history["start_date"]
    )
    & (
        window_history["forecast_date"]
        <= window_history["end_date"]
    )
].copy()

window_revisions = (
    window_history.groupby("forecast_event_id")
    .agg(
        revisions_90=("is_revision", "sum"),
        upward_90=("upward_revision", "sum"),
        downward_90=("downward_revision", "sum")
    )
    .reset_index()
)

relation = comparison.merge(
    window_revisions,
    on="forecast_event_id",
    how="left"
)

for col in [
    "revisions_90",
    "upward_90",
    "downward_90"
]:
    relation[col] = (
        relation[col].fillna(0).astype(int)
    )

relation["revision_group"] = pd.cut(
    relation["revisions_90"],
    bins=[-1, 0, 3, 6, np.inf],
    labels=["0회", "1~3회", "4~6회", "7회 이상"]
)

relation["improved"] = (
    relation["sAPE_improvement"] > 1e-9
)

relation_summary = (
    relation.groupby(
        "revision_group", observed=True
    )
    .agg(
        events=("forecast_event_id", "size"),
        stocks=("code", "nunique"),
        mean_revisions=("revisions_90", "mean"),
        mean_initial_sAPE=("sAPE_90", "mean"),
        mean_final_sAPE=("sAPE_final", "mean"),
        mean_improvement=("sAPE_improvement", "mean"),
        median_improvement=("sAPE_improvement", "median"),
        improved_pct=("improved", "mean")
    )
    .reset_index()
)

relation_summary["improved_pct"] *= 100

rho, rho_p = spearmanr(
    relation["revisions_90"],
    relation["sAPE_improvement"]
)

correlation_summary = pd.DataFrame([{
    "events": len(relation),
    "spearman": rho,
    "p_value_unadjusted": rho_p
}])

print("\n===== 수정 횟수별 정확성 개선 =====")
print(relation_summary.to_string(index=False))

print("\n===== 수정 횟수와 오차 개선 상관관계 =====")
print(correlation_summary.to_string(index=False))

# ==========================================
# 5. 종목별 추정치 수정 빈도
# ==========================================

revision["revisions_per_30_days"] = (
    revision["revisions"]
    / revision["history_days"] * 30
)

stock_revision = (
    revision.groupby("code")
    .agg(
        name=("name", "last"),
        events=("forecast_event_id", "size"),
        mean_history_days=("history_days", "mean"),
        mean_revisions=("revisions", "mean"),
        total_revisions=("revisions", "sum"),
        mean_revisions_per_30_days=(
            "revisions_per_30_days", "mean"
        ),
        mean_first_sAPE=("first_sAPE", "mean"),
        mean_last_sAPE=("last_sAPE", "mean"),
        mean_improvement=("sAPE_improvement", "mean")
    )
    .reset_index()
    .sort_values(
        "mean_revisions_per_30_days",
        ascending=False
    )
)

print("\n===== 종목별 추정치 수정 빈도 =====")
print(stock_revision.to_string(index=False))

# ==========================================
# 6. 공식 실적 발표일과 관측일 비교
# ==========================================

# F3-1 외부 조사에서 기록한 발표일
# 잠정실적과 확정실적의 차이 및 날짜 재검증 필요

official_dates = pd.DataFrame([
    ("051900", "2025.12", "2026-01-28"),
    ("051900", "2025.06", "2025-07-31"),
    ("090430", "2024.06", "2024-08-06"),
    ("002790", "2024.06", "2024-08-06"),
    ("237880", "2024.12", "2025-02-21"),
    ("237880", "2025.03", "2025-05-14"),
    ("018250", "2025.12", "2026-01-26"),
    ("018250", "2026.03", "2026-05-11"),
    ("352480", "2024.12", "2025-02-14")
], columns=[
    "code", "period", "official_date"
])

official_dates["official_date"] = pd.to_datetime(
    official_dates["official_date"]
)

official_history = history.merge(
    official_dates,
    on=["code", "period"],
    how="inner"
)

official_rows = []

for event_id, group in official_history.groupby(
    "forecast_event_id"
):

    group = group.sort_values("forecast_date")

    official_date = group["official_date"].iloc[0]
    actual_date = group["actual_date"].iloc[0]

    # 발표 당일은 발표 시각이 불명확하므로
    # 발표 전 표본에서 제외

    before = group.loc[
        group["forecast_date"] < official_date
    ]

    same_day = group.loc[
        group["forecast_date"] == official_date
    ]

    after = group.loc[
        group["forecast_date"] > official_date
    ]

    last = group.iloc[-1]

    if before.empty:
        pre_date = pd.NaT
        pre_forecast = np.nan
        pre_sAPE = np.nan
    else:
        pre = before.iloc[-1]
        pre_date = pre["forecast_date"]
        pre_forecast = pre["forecast_profit"]
        pre_sAPE = pre["sAPE"]

    official_rows.append({
        "forecast_event_id": event_id,
        "code": last["code"],
        "name": last["stock_name"],
        "period": last["period"],
        "official_date": official_date,
        "archive_actual_date": actual_date,
        "announcement_lag_days": (
            actual_date - official_date
        ).days,
        "actual_profit": last["actual_profit"],
        "pre_announcement_date": pre_date,
        "pre_announcement_forecast": pre_forecast,
        "pre_announcement_sAPE": pre_sAPE,
        "archive_final_date": last["forecast_date"],
        "archive_final_forecast": last["forecast_profit"],
        "archive_final_sAPE": last["sAPE"],
        "same_day_observations": len(same_day),
        "post_announcement_observations": len(after),
        "post_announcement_revisions": (
            after["is_revision"].sum()
        ),
        "sAPE_improvement_after_pre_announcement": (
            pre_sAPE - last["sAPE"]
        )
    })

official_comparison = pd.DataFrame(official_rows)

print("\n===== 공식 발표일 기준 비교 =====")
print(official_comparison.to_string(index=False))

print(
    "\n공식 발표 이후 추정치 관측 이벤트:",
    official_comparison[
        "post_announcement_observations"
    ].gt(0).sum()
)

print(
    "공식 발표 이후 추정치 수정 이벤트:",
    official_comparison[
        "post_announcement_revisions"
    ].gt(0).sum()
)

# ==========================================
# 7. 대표 사례의 수정 날짜 추출
# ==========================================

selected_cases = pd.DataFrame([
    ("090430", "2024.09"),
    ("090430", "2025.12"),
    ("483650", "2025.09"),
    ("051900", "2025.09"),
    ("237880", "2025.12"),
    ("214420", "2025.12"),
    ("092730", "2025.09"),
    ("278470", "2025.12"),
    ("161890", "2026.06")
], columns=["code", "period"])

case_history = history.merge(
    selected_cases,
    on=["code", "period"],
    how="inner"
)

case_history = case_history.sort_values(
    ["forecast_event_id", "forecast_date"]
)

case_history = case_history.loc[
    case_history["is_revision"]
    | case_history["previous_forecast"].isna()
].copy()

case_columns = [
    "code", "stock_name", "period",
    "forecast_date", "days_before",
    "actual_profit", "previous_forecast",
    "forecast_profit", "revision",
    "previous_sAPE", "sAPE", "sAPE_change"
]

print("\n===== 대표 사례별 추정치 수정 날짜 =====")

for (name, period), group in case_history.groupby(
    ["stock_name", "period"]
):

    print(f"\n--- {name} / {period} ---")

    print(
        group[case_columns].to_string(index=False)
    )

# ==========================================
# 8. 결과 저장
# ==========================================

outputs = {
    "interval_revision": interval_summary,
    "late_revision": late_summary,
    "statistical_tests": test_summary,
    "revision_accuracy_details": relation,
    "revision_accuracy_summary": relation_summary,
    "revision_accuracy_correlation": correlation_summary,
    "stock_revision_frequency": stock_revision,
    "official_date_comparison": official_comparison,
    "representative_revision_history": (
        case_history[case_columns]
    )
}

for name, table in outputs.items():

    table.to_csv(
        RESULTS / f"F3_2_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n===== F3-2 추가 분석 저장 완료 =====")
