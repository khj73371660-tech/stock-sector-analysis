from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "stock_project"
SRC = ROOT / "sector_sensitivity"
OUT = ROOT / "sector_gap_analysis"
OUT.mkdir(exist_ok=True)

SCENARIOS = {
    "base": "기본_업종지수.csv",
    "exclude_first": "첫 관측일 제외_업종지수.csv",
    "exclude_extreme": "첫 관측일 및 30% 초과 제외_업종지수.csv",
}

results = {}
summary = []

for key, filename in SCENARIOS.items():
    df = pd.read_csv(
        SRC / filename,
        index_col=0,
        parse_dates=True
    ).sort_index()

    # 최고 업종과 최저 업종의 격차
    spread = df.max(axis=1) - df.min(axis=1)

    # 전체 업종 누적지수의 표준편차
    std = df.std(axis=1, ddof=0)

    # 업종 간 사분위 범위: 극단 업종의 영향 감소
    iqr = df.quantile(.75, axis=1) - df.quantile(.25, axis=1)

    results[key] = {
        "index": df,
        "spread": spread,
        "std": std,
        "iqr": iqr
    }

    summary.append({
        "scenario": key,
        "first_spread": spread.iloc[0],
        "last_spread": spread.iloc[-1],
        "max_spread": spread.max(),
        "max_date": spread.idxmax().date(),
        "first_std": std.iloc[0],
        "last_std": std.iloc[-1],
        "first_iqr": iqr.iloc[0],
        "last_iqr": iqr.iloc[-1]
    })

summary = pd.DataFrame(summary)
summary.to_csv(
    OUT / "gap_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# 월말 시점의 업종 간 격차와 표준편차
monthly = []
for key, obj in results.items():
    temp = pd.DataFrame({
        "spread": obj["spread"],
        "std": obj["std"],
        "iqr": obj["iqr"]
    })

    temp = temp.resample("ME").last().dropna(how="all")
    temp["scenario"] = key
    monthly.append(temp.reset_index().rename(
        columns={"date": "month"}
    ))

monthly = pd.concat(monthly, ignore_index=True)
monthly.to_csv(
    OUT / "monthly_gap.csv",
    index=False,
    encoding="utf-8-sig"
)

# 기본 시나리오의 월별 격차 변화
base_monthly = (
    monthly[monthly["scenario"] == "base"]
    .sort_values("month")
    .copy()
)
base_monthly["monthly_change"] = (
    base_monthly["spread"].diff()
)

print("\n===== 시나리오별 격차 변화 =====")
print(summary.round(2).to_string(index=False))

print("\n===== 월별 격차 증가 상위 5개월 =====")
print(
    base_monthly.nlargest(5, "monthly_change")[
        ["month", "spread", "monthly_change", "std", "iqr"]
    ].round(2).to_string(index=False)
)

print("\n===== 월별 격차 감소 상위 5개월 =====")
print(
    base_monthly.nsmallest(5, "monthly_change")[
        ["month", "spread", "monthly_change", "std", "iqr"]
    ].round(2).to_string(index=False)
)

# 최대 격차일의 최고/최저 업종
base = results["base"]
peak_date = base["spread"].idxmax()
peak_values = base["index"].loc[peak_date].sort_values(
    ascending=False
)

print("\n===== 최대 격차 발생일 =====")
print("날짜:", peak_date.date())
print("격차:", round(base["spread"].loc[peak_date], 2))

print("\n상위 10개 업종")
print(peak_values.head(10).round(2).to_string())

print("\n하위 10개 업종")
print(peak_values.tail(10).round(2).to_string())

# 최대 격차일 전후의 업종별 지수 변화
dates = base["index"].index
peak_pos = dates.get_loc(peak_date)

if peak_pos >= 20:
    before_date = dates[peak_pos - 20]
    before = base["index"].loc[before_date]
    after = base["index"].loc[peak_date]

    change = (after - before).sort_values(
        ascending=False
    )

    print("\n===== 최대 격차일 이전 20개 분석일 =====")
    print("비교 시작:", before_date.date())
    print("비교 종료:", peak_date.date())

    print("\n누적지수 증가 상위 10개 업종")
    print(change.head(10).round(2).to_string())

    print("\n누적지수 감소 상위 10개 업종")
    print(change.tail(10).round(2).to_string())

    change.to_csv(
        OUT / "peak_20day_sector_changes.csv",
        encoding="utf-8-sig"
    )

# 극단 업종이 아닌 전체 업종의 분산 정도 비교
fig, axes = plt.subplots(2, 1, figsize=(12, 9))

for key, obj in results.items():
    axes[0].plot(
        obj["spread"].index,
        obj["spread"].values,
        label=key
    )
    axes[1].plot(
        obj["std"].index,
        obj["std"].values,
        label=key
    )

axes[0].set_title("Sector Return Spread Over Time")
axes[0].set_ylabel("Max - Min")
axes[1].set_title("Cross-Sector Standard Deviation")
axes[1].set_ylabel("Standard Deviation")
axes[1].set_xlabel("Date")

for ax in axes:
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    OUT / "sector_gap_and_std.png",
    dpi=200
)
plt.close()

# 표준편차 및 사분위범위만 따로 저장
dispersion = pd.DataFrame({
    "date": base["std"].index,
    "std": base["std"].values,
    "iqr": base["iqr"].values,
    "spread": base["spread"].values
})
dispersion.to_csv(
    OUT / "base_dispersion.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 저장 완료 =====")
print("위치:", OUT)
print("그래프: sector_gap_and_std.png")
