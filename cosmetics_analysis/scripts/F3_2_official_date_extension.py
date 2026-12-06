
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

history = pd.read_parquet(
    DATA / "F3_2_forecast_history.parquet"
)

history["code"] = history["code"].astype(str).str.zfill(6)
history["period"] = history["period"].astype(str)

for col in ["forecast_date", "actual_date"]:
    history[col] = pd.to_datetime(history[col])

# ==========================================
# 1. 기존 발표일 + 추가 조사 발표일
# ==========================================

official = pd.DataFrame([
    ("051900", "2025.12", "2026-01-28", "기존"),
    ("051900", "2025.06", "2025-07-31", "기존"),
    ("090430", "2024.06", "2024-08-06", "기존"),
    ("002790", "2024.06", "2024-08-06", "기존"),
    ("237880", "2024.12", "2025-02-21", "기존"),
    ("237880", "2025.03", "2025-05-14", "기존"),
    ("018250", "2025.12", "2026-01-26", "기존"),
    ("018250", "2026.03", "2026-05-11", "기존"),
    ("352480", "2024.12", "2025-02-14", "기존"),

    ("090430", "2024.09", "2024-10-31", "추가"),
    ("090430", "2025.12", "2026-02-06", "추가"),
    ("051900", "2025.09", "2025-11-10", "추가"),
    ("483650", "2025.09", "2025-11-05", "추가"),
    ("278470", "2025.12", "2026-02-04", "추가"),
    ("161890", "2026.06", "2026-08-12", "추가"),
    ("237880", "2025.12", "2026-02-13", "추가"),

    ("214420", "2025.12", "2026-03-23", "사업보고서_참고")

], columns=[
    "code", "period", "official_date", "source_group"
])

official["official_date"] = pd.to_datetime(
    official["official_date"]
)

official["verification_status"] = (
    "발표일 원문 최종 검증 필요"
)

matched = history.merge(
    official,
    on=["code", "period"],
    how="inner"
)

# ==========================================
# 2. 발표 이전과 이후 추정치 비교
# ==========================================

rows = []

for event_id, g in matched.groupby("forecast_event_id"):

    g = g.sort_values("forecast_date")

    announcement = g["official_date"].iloc[0]
    actual_date = g["actual_date"].iloc[0]

    before = g.loc[
        g["forecast_date"] < announcement
    ]

    same_day = g.loc[
        g["forecast_date"] == announcement
    ]

    after = g.loc[
        g["forecast_date"] > announcement
    ]

    final = g.iloc[-1]
    actual = final["actual_profit"]

    if before.empty:

        pre_date = pd.NaT
        pre_forecast = np.nan
        pre_sape = np.nan
        pre_ae = np.nan

    else:

        pre = before.iloc[-1]

        pre_date = pre["forecast_date"]
        pre_forecast = pre["forecast_profit"]
        pre_sape = pre["sAPE"]
        pre_ae = abs(actual - pre_forecast)

    final_ae = abs(
        actual - final["forecast_profit"]
    )

    rows.append({

        "forecast_event_id": event_id,
        "code": final["code"],
        "name": final["stock_name"],
        "period": final["period"],
        "source_group": final["source_group"],

        "official_date": announcement,
        "archive_actual_date": actual_date,

        "lag_days": (
            actual_date - announcement
        ).days,

        "actual_profit": actual,

        "pre_forecast_date": pre_date,
        "pre_forecast": pre_forecast,
        "pre_sAPE": pre_sape,
        "pre_AE": pre_ae,

        "archive_final_date": final["forecast_date"],
        "archive_final_forecast": final["forecast_profit"],
        "archive_final_sAPE": final["sAPE"],
        "archive_final_AE": final_ae,

        "same_day_observations": len(same_day),
        "post_observations": len(after),

        "same_day_revisions": int(
            same_day["is_revision"].sum()
        ),

        "post_revisions": int(
            after["is_revision"].sum()
        ),

        "forecast_change": (
            final["forecast_profit"] - pre_forecast
        ),

        "sAPE_improvement": (
            pre_sape - final["sAPE"]
        ),

        "AE_improvement": (
            pre_ae - final_ae
        )

    })

comparison = pd.DataFrame(rows)

comparison = comparison.sort_values(
    ["source_group", "name", "period"]
)

main = comparison.loc[
    comparison["source_group"] != "사업보고서_참고"
].copy()

paired = main.dropna(
    subset=["pre_sAPE", "pre_AE"]
).copy()

# ==========================================
# 3. 발표일 시차 요약
# ==========================================

summary = pd.DataFrame([{

    "events": len(main),
    "stocks": main["code"].nunique(),

    "mean_lag_days": main["lag_days"].mean(),
    "median_lag_days": main["lag_days"].median(),
    "min_lag_days": main["lag_days"].min(),
    "max_lag_days": main["lag_days"].max(),

    "post_observed_events": (
        main["post_observations"] > 0
    ).sum(),

    "post_revision_events": (
        main["post_revisions"] > 0
    ).sum(),

    "total_post_revisions": (
        main["post_revisions"].sum()
    ),

    "paired_events": len(paired),

    "mean_pre_sAPE": paired["pre_sAPE"].mean(),

    "mean_archive_final_sAPE": (
        paired["archive_final_sAPE"].mean()
    ),

    "mean_pre_AE": paired["pre_AE"].mean(),

    "mean_archive_final_AE": (
        paired["archive_final_AE"].mean()
    ),

    "mean_sAPE_improvement": (
        paired["sAPE_improvement"].mean()
    ),

    "mean_AE_improvement": (
        paired["AE_improvement"].mean()
    )

}])

print("===== 공식 발표일 확장 비교 =====")
print(comparison.to_string(index=False))

print("\n===== 발표일 시차 요약 =====")
print(summary.T)

# ==========================================
# 4. 공식 발표 이후 수정 사례
# ==========================================

post_history = matched.loc[
    (matched["forecast_date"] > matched["official_date"])
    & matched["is_revision"]
].copy()

post_history["days_after_announcement"] = (
    post_history["forecast_date"]
    - post_history["official_date"]
).dt.days

post_history["previous_AE"] = (
    post_history["actual_profit"]
    - post_history["previous_forecast"]
).abs()

post_history["current_AE"] = (
    post_history["actual_profit"]
    - post_history["forecast_profit"]
).abs()

post_history["AE_change"] = (
    post_history["current_AE"]
    - post_history["previous_AE"]
)

post_columns = [
    "code",
    "stock_name",
    "period",
    "source_group",
    "official_date",
    "forecast_date",
    "days_after_announcement",
    "actual_profit",
    "previous_forecast",
    "forecast_profit",
    "revision",
    "previous_sAPE",
    "sAPE",
    "sAPE_change",
    "previous_AE",
    "current_AE",
    "AE_change"
]

print("\n===== 공식 발표 이후 실제 수정 사례 =====")

print(
    post_history[post_columns]
    .sort_values(["stock_name", "forecast_date"])
    .to_string(index=False)
)

# ==========================================
# 5. 결과 저장
# ==========================================

outputs = {
    "official_dates_extended": official,
    "official_date_comparison_extended": comparison,
    "official_date_summary_extended": summary,
    "post_announcement_revisions": post_history[post_columns]
}

for name, df in outputs.items():

    path = RESULTS / f"F3_2_{name}.csv"

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print("저장:", path.name)

print("\n===== F3-2 공식 발표일 보충 분석 완료 =====")
