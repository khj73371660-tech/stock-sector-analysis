
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

# ==========================================
# 1. 기존 분석 자료 불러오기
# ==========================================

events = pd.read_parquet(
    DATA / "F3_1_estimation_errors.parquet"
)

history = pd.read_parquet(
    DATA / "cosmetics_quarter_financial.parquet"
)

for df in [events, history]:
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["period"] = df["period"].astype(str)
    df["folder_date"] = pd.to_datetime(df["folder_date"])

history["operating_profit"] = pd.to_numeric(
    history["operating_profit"], errors="coerce"
)

history = history.loc[
    history["is_estimate"].eq(True)
    & np.isfinite(history["operating_profit"])
].copy()

history = history.sort_values(
    ["code", "period", "basis", "folder_date", "slot"]
)

history = history.drop_duplicates(
    ["code", "period", "basis", "folder_date"],
    keep="first"
)

events = events.reset_index(drop=True)
events["forecast_event_id"] = np.arange(len(events))

name_col = (
    "latest_name"
    if "latest_name" in events.columns
    else "name"
)

print("===== 분석 자료 =====")
print("실적 이벤트:", len(events))
print("종목 수:", events["code"].nunique())
print("전체 유효 추정치 관측 행:", len(history))

# ==========================================
# 2. 동일 기업·분기·회계기준 매칭
# ==========================================

event_columns = [
    "forecast_event_id",
    "code",
    "period",
    "basis",
    "folder_date",
    "operating_profit",
    "estimated_profit",
    name_col
]

event_info = events[event_columns].rename(columns={
    "folder_date": "actual_date",
    "operating_profit": "actual_profit",
    "estimated_profit": "final_forecast",
    name_col: "stock_name"
})

forecast_history = history[
    ["code", "period", "basis",
     "folder_date", "operating_profit"]
].rename(columns={
    "folder_date": "forecast_date",
    "operating_profit": "forecast_profit"
})

matched = event_info.merge(
    forecast_history,
    on=["code", "period", "basis"],
    how="inner"
)

matched = matched.loc[
    matched["forecast_date"] < matched["actual_date"]
].copy()

matched["days_before"] = (
    matched["actual_date"]
    - matched["forecast_date"]
).dt.days

matched = matched.sort_values(
    ["forecast_event_id", "forecast_date"]
)

# ==========================================
# 3. 시점별 추정 오차 계산
# ==========================================

matched["error"] = (
    matched["actual_profit"]
    - matched["forecast_profit"]
)

matched["absolute_error"] = matched["error"].abs()

denominator = (
    matched["actual_profit"].abs()
    + matched["forecast_profit"].abs()
)

matched["sAPE"] = (
    200 * matched["absolute_error"]
    / denominator.replace(0, np.nan)
).fillna(0)

# ==========================================
# 4. 실제 추정치 수정 횟수
# ==========================================

matched["previous_forecast"] = (
    matched.groupby("forecast_event_id")[
        "forecast_profit"
    ].shift()
)

matched["revision"] = (
    matched["forecast_profit"]
    - matched["previous_forecast"]
)

matched["is_revision"] = (
    matched["previous_forecast"].notna()
    & matched["revision"].ne(0)
)

matched["upward_revision"] = matched["revision"] > 0
matched["downward_revision"] = matched["revision"] < 0

matched["previous_sAPE"] = (
    matched.groupby("forecast_event_id")[
        "sAPE"
    ].shift()
)

matched["sAPE_change"] = (
    matched["sAPE"] - matched["previous_sAPE"]
)

matched["improving_revision"] = (
    matched["is_revision"]
    & matched["sAPE_change"].lt(-1e-9)
)

matched["worsening_revision"] = (
    matched["is_revision"]
    & matched["sAPE_change"].gt(1e-9)
)

matched["unchanged_error_revision"] = (
    matched["is_revision"]
    & matched["sAPE_change"].abs().le(1e-9)
)

# ==========================================
# 5. 이벤트별 추정치 수정 이력 요약
# ==========================================

summary = (
    matched.groupby("forecast_event_id")
    .agg(
        code=("code", "first"),
        name=("stock_name", "first"),
        period=("period", "first"),
        basis=("basis", "first"),
        actual_date=("actual_date", "first"),
        actual_profit=("actual_profit", "first"),
        first_forecast_date=("forecast_date", "first"),
        last_forecast_date=("forecast_date", "last"),
        observations=("forecast_profit", "size"),
        first_forecast=("forecast_profit", "first"),
        last_forecast=("forecast_profit", "last"),
        first_sAPE=("sAPE", "first"),
        last_sAPE=("sAPE", "last"),
        revisions=("is_revision", "sum"),
        upward_revisions=("upward_revision", "sum"),
        downward_revisions=("downward_revision", "sum"),
        improving_revisions=("improving_revision", "sum"),
        worsening_revisions=("worsening_revision", "sum"),
        unchanged_error_revisions=(
            "unchanged_error_revision", "sum"
        ),
        final_forecast=("final_forecast", "first")
    )
    .reset_index()
)

summary["history_days"] = (
    summary["actual_date"]
    - summary["first_forecast_date"]
).dt.days

summary["last_forecast_gap"] = (
    summary["actual_date"]
    - summary["last_forecast_date"]
).dt.days

summary["sAPE_improvement"] = (
    summary["first_sAPE"] - summary["last_sAPE"]
)

summary["final_forecast_match"] = np.isclose(
    summary["last_forecast"],
    summary["final_forecast"],
    rtol=0,
    atol=1e-8
)

print("\n===== 추정치 수정 이력 구축 결과 =====")
print("매칭 이벤트:", len(summary))
print("매칭 종목:", summary["code"].nunique())
print("매칭 추정치 관측 행:", len(matched))
print("미매칭 이벤트:", len(events) - len(summary))

print("\n===== 추정치 관측 기간 =====")
print(summary["history_days"].describe())

print("\n===== 추정치 수정 횟수 =====")
print(summary["revisions"].describe())

print("\n===== 최종 추정치 일치 여부 =====")
print(summary["final_forecast_match"].value_counts())

print("\n===== 추정치 수정 방향 =====")
print("전체 수정:", summary["revisions"].sum())
print("상향 수정:", summary["upward_revisions"].sum())
print("하향 수정:", summary["downward_revisions"].sum())

print("\n===== 수정 후 오차 변화 =====")
print("오차 감소:", summary["improving_revisions"].sum())
print("오차 증가:", summary["worsening_revisions"].sum())
print("오차 동일:", summary["unchanged_error_revisions"].sum())

print("\n===== 추정치 수정 횟수 상위 20건 =====")

print(
    summary.sort_values(
        "revisions", ascending=False
    )[
        [
            "name", "period", "actual_profit",
            "first_forecast", "last_forecast",
            "history_days", "observations",
            "revisions", "first_sAPE", "last_sAPE"
        ]
    ].head(20).to_string(index=False)
)

# ==========================================
# 6. 결과 저장
# ==========================================

matched.to_parquet(
    DATA / "F3_2_forecast_history.parquet",
    index=False
)

summary.to_csv(
    RESULTS / "F3_2_revision_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== F3-2 추정치 수정 이력 저장 완료 =====")
