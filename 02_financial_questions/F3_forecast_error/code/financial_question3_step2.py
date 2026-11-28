from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question3"

# 1. 세부질문 3-1 분석 대상
events = pd.read_parquet(
    OUT / "step1_estimation_errors.parquet"
)

events = events[
    ["code", "name", "period", "basis", "sector",
     "folder_date", "operating_profit",
     "estimated_profit", "estimate_date"]
].copy()

events = events.rename(columns={
    "folder_date": "actual_date",
    "operating_profit": "actual_profit"
})

keys = ["code", "period", "basis"]

for c in keys:
    events[c] = events[c].astype(str).str.strip()

events["actual_date"] = pd.to_datetime(
    events["actual_date"]
).astype("datetime64[ns]")

events["estimate_date"] = pd.to_datetime(
    events["estimate_date"]
).astype("datetime64[ns]")

events["event_id"] = np.arange(len(events))

print("기존 분석 대상:", len(events), flush=True)

# 2. 전체 재무제표에서 과거 추정치 추출
files = sorted(
    (ROOT / "full_data" / "financial").glob("*.parquet")
)

target_codes = set(events["code"])

columns = ["folder_date", "code"]

for j in range(1, 7):
    columns.extend([
        f"quarter_period_{j}",
        f"quarter_basis_{j}",
        f"quarter_estimate_{j}",
        f"quarter_영업이익_{j}"
    ])

history_parts = []

for i, path in enumerate(files, 1):

    try:
        raw = pd.read_parquet(path, columns=columns)
    except Exception:
        raw = pd.read_parquet(path)
        if raw.empty:
            continue
        raise

    if raw.empty:
        continue

    raw["code"] = raw["code"].astype(str).str.strip()
    raw = raw[raw["code"].isin(target_codes)]

    for j in range(1, 7):

        temp = raw[[
            "folder_date", "code",
            f"quarter_period_{j}",
            f"quarter_basis_{j}",
            f"quarter_estimate_{j}",
            f"quarter_영업이익_{j}"
        ]].copy()

        temp.columns = [
            "snapshot_date", "code", "period",
            "basis", "is_estimate", "forecast"
        ]

        flag = (
            temp["is_estimate"]
            .astype(str).str.lower()
            .isin(["true", "1", "1.0"])
        )

        temp = temp[flag].copy()

        temp["forecast"] = pd.to_numeric(
            temp["forecast"], errors="coerce"
        )

        temp = temp.dropna(
            subset=["period", "basis", "forecast"]
        )

        for c in keys:
            temp[c] = temp[c].astype(str).str.strip()

        temp["period"] = temp["period"].str.replace(
            r"\s*\(E\)\s*$", "", regex=True
        )

        history_parts.append(
            temp.drop(columns="is_estimate")
        )

    if i % 50 == 0 or i == len(files):
        print(
            f"[{i}/{len(files)}] 추정치 추출 중",
            flush=True
        )

history = pd.concat(
    history_parts, ignore_index=True
)

history["snapshot_date"] = pd.to_datetime(
    history["snapshot_date"]
).astype("datetime64[ns]")

# 기존 분석 대상과 동일 종목·분기·회계 기준만 유지
history = history.merge(
    events[keys + ["event_id", "actual_date"]],
    on=keys,
    how="inner"
)

# 확정 실적 관측 이후의 추정치는 제외
history = history[
    history["snapshot_date"] < history["actual_date"]
].copy()

history = history.sort_values(
    ["event_id", "snapshot_date"]
)

# 동일 날짜에 서로 다른 추정치가 있으면 제외
conflict = history.groupby(
    ["event_id", "snapshot_date"]
)["forecast"].transform("nunique") > 1

print("동일 날짜 추정치 충돌 행:", conflict.sum())

history = history[~conflict].drop_duplicates(
    ["event_id", "snapshot_date"]
)

print("추정치 이력 건수:", len(history))
print("추정치 이력 보유 사건 수:",
      history["event_id"].nunique())

history.to_parquet(
    OUT / "step2_forecast_history.parquet",
    index=False
)

# 3. 시점별 추정치 선정
horizons = [90, 60, 30, 14, 7, 0]

parts = []

for days in horizons:

    base = events.copy()

    if days == 0:
        # 확정 관측일 당일 자료는 사용하지 않음
        base["target_date"] = (
            base["actual_date"] - pd.Timedelta(days=1)
        )
    else:
        base["target_date"] = (
            base["actual_date"]
            - pd.Timedelta(days=days)
        )

    matched = pd.merge_asof(
        base.sort_values("target_date"),
        history[
            ["event_id", "snapshot_date", "forecast"]
        ].sort_values("snapshot_date"),
        left_on="target_date",
        right_on="snapshot_date",
        by="event_id",
        direction="backward",
        tolerance=pd.Timedelta(days=14)
    )

    matched = matched.dropna(
        subset=["forecast"]
    ).copy()

    matched["days_before"] = days

    matched["error"] = (
        matched["actual_profit"] - matched["forecast"]
    )

    matched["absolute_error"] = matched["error"].abs()

    denom = (
        matched["actual_profit"].abs()
        + matched["forecast"].abs()
    )

    matched["sape"] = np.divide(
        200 * matched["absolute_error"],
        denom,
        out=np.zeros(len(matched)),
        where=denom.to_numpy() > 0
    )

    parts.append(matched)

panel = pd.concat(parts, ignore_index=True)

print("\n===== 시점별 추정치 확보 건수 =====")

print(
    panel.groupby("days_before")
    .size()
    .reindex(horizons)
    .to_string()
)

# 4. 동일 기업·분기를 모든 시점에서 비교
counts = panel.groupby(
    "event_id"
)["days_before"].nunique()

complete_ids = counts[
    counts == len(horizons)
].index

balanced = panel[
    panel["event_id"].isin(complete_ids)
].copy()

print("\n===== 균형 표본 =====")
print("기업·분기 수:", len(complete_ids))
print("종목 수:", balanced["code"].nunique())
print("업종 수:", balanced["sector"].nunique())

if balanced.empty:
    raise ValueError("모든 시점의 추정치를 보유한 표본 없음")

# 5. 시점별 추정 오차
summary = balanced.groupby("days_before").agg(
    n_events=("event_id", "nunique"),
    mae=("absolute_error", "mean"),
    mean_sape=("sape", "mean"),
    median_sape=("sape", "median"),
    q1_sape=("sape", lambda x: x.quantile(0.25)),
    q3_sape=("sape", lambda x: x.quantile(0.75))
).reindex(horizons)

print("\n===== 시점별 추정 오차 =====")
print(summary.round(3).to_string())

# 6. 추정치 수정 방향 및 크기
wide = balanced.pivot(
    index="event_id",
    columns="days_before",
    values="forecast"
)

errors = balanced.pivot(
    index="event_id",
    columns="days_before",
    values="sape"
)

revision_rows = []

for before, after in zip(horizons[:-1], horizons[1:]):

    revision = wide[after] - wide[before]

    revision_rows.append({
        "from_days": before,
        "to_days": after,
        "upward_pct": (revision > 0).mean() * 100,
        "downward_pct": (revision < 0).mean() * 100,
        "unchanged_pct": (revision == 0).mean() * 100,
        "median_abs_revision": revision.abs().median(),
        "improved_pct": (
            errors[after] < errors[before]
        ).mean() * 100,
        "worsened_pct": (
            errors[after] > errors[before]
        ).mean() * 100
    })

revisions = pd.DataFrame(revision_rows)

print("\n===== 시점 구간별 추정치 수정 =====")
print(revisions.round(3).to_string(index=False))

print("\n===== 90일 전 대비 확정 직전 =====")

print("오차 감소 비율:",
      round((errors[0] < errors[90]).mean() * 100, 3))

print("오차 증가 비율:",
      round((errors[0] > errors[90]).mean() * 100, 3))

print("오차 동일 비율:",
      round((errors[0] == errors[90]).mean() * 100, 3))

# 7. 업종별 추정 오차 변화
sector_summary = balanced.groupby(
    ["sector", "days_before"]
).agg(
    n_events=("event_id", "nunique"),
    n_stocks=("code", "nunique"),
    median_sape=("sape", "median"),
    mean_sape=("sape", "mean")
).reset_index()

sector_wide = sector_summary.pivot(
    index="sector",
    columns="days_before",
    values="median_sape"
)

sector_counts = (
    balanced.groupby("sector")
    .agg(
        n_events=("event_id", "nunique"),
        n_stocks=("code", "nunique")
    )
)

sector_wide = sector_wide.join(sector_counts)

sector_wide = sector_wide[
    (sector_wide["n_events"] >= 20)
    & (sector_wide["n_stocks"] >= 5)
].copy()

sector_wide["improvement_pp"] = (
    sector_wide[90] - sector_wide[0]
)

sector_wide = sector_wide.sort_values(
    "improvement_pp", ascending=False
)

print("\n===== 업종별 sAPE 중앙값 변화 =====")
print(sector_wide.round(3).to_string())

# 8. 결과 저장
panel.to_parquet(
    OUT / "step2_all_matched_forecasts.parquet",
    index=False
)

balanced.to_parquet(
    OUT / "step2_balanced_forecasts.parquet",
    index=False
)

summary.to_csv(
    OUT / "step2_horizon_summary.csv",
    encoding="utf-8-sig"
)

revisions.to_csv(
    OUT / "step2_revision_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

sector_wide.to_csv(
    OUT / "step2_sector_revision.csv",
    encoding="utf-8-sig"
)

# 9. 시점별 추정 오차 변화 그래프
labels = [
    "90일 전", "60일 전", "30일 전",
    "14일 전", "7일 전", "확정 직전"
]

x = np.arange(len(horizons))

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    x, summary["median_sape"],
    marker="o", linewidth=2.3,
    label="sAPE 중앙값"
)

ax.plot(
    x, summary["mean_sape"],
    marker="s", linestyle="--",
    label="sAPE 평균"
)

ax.fill_between(
    x,
    summary["q1_sape"].to_numpy(),
    summary["q3_sape"].to_numpy(),
    alpha=0.15,
    label="제1~제3사분위수"
)

ax.set_xticks(x, labels)
ax.set_ylabel("sAPE (%)")
ax.set_title("실적 확정 관측 전 분기 영업이익 추정 오차 변화")
ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(
    OUT / "step2_forecast_error_trend.png",
    dpi=200
)
plt.close()

# 10. 추정치 수정 방향 그래프
fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(revisions))

up = revisions["upward_pct"].to_numpy()
down = revisions["downward_pct"].to_numpy()
same = revisions["unchanged_pct"].to_numpy()

ax.bar(x, up, label="상향 수정", color="#C96B62")
ax.bar(x, down, bottom=up,
       label="하향 수정", color="#527FA8")
ax.bar(x, same, bottom=up + down,
       label="변화 없음", color="#BDBDBD")

ax.set_xticks(x, [
    "90→60일", "60→30일", "30→14일",
    "14→7일", "7일→직전"
])

ax.set_ylim(0, 100)
ax.set_ylabel("관측 비율 (%)")
ax.set_title("실적 확정 관측 전 영업이익 추정치 수정 방향")
ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(
    OUT / "step2_revision_direction.png",
    dpi=200
)
plt.close()

# 11. 업종별 추정 오차 개선폭 그래프
if not sector_wide.empty:

    plot_df = sector_wide.sort_values("improvement_pp")

    fig, ax = plt.subplots(
        figsize=(12, max(7, len(plot_df) * 0.4))
    )

    colors = np.where(
        plot_df["improvement_pp"] >= 0,
        "#527FA8", "#C96B62"
    )

    ax.barh(
        plot_df.index,
        plot_df["improvement_pp"],
        color=colors
    )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("sAPE 중앙값 감소폭 (%p)")
    ax.set_title("업종별 90일 전 대비 확정 직전 추정 오차 변화")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(
        OUT / "step2_sector_error_improvement.png",
        dpi=200
    )
    plt.close()

print("\n===== 저장 완료 =====")

for p in sorted(OUT.glob("step2_*")):
    print(p)

