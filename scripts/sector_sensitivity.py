import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path.home() / "stock_project"
INPUT = ROOT / "corrected" / "price_trading_days.parquet"
OUT = ROOT / "sector_sensitivity"
OUT.mkdir(exist_ok=True)

print("데이터 읽는 중...")
df = pd.read_parquet(INPUT)

df["date"] = pd.to_datetime(df["date"])
for c in ["close", "prev_close", "volume"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.sort_values(["code", "date"]).copy()

# 종목별 archive 내 첫 관측일 표시
df["is_first_observation"] = (
    df.groupby("code").cumcount() == 0
)

# 당일 기준 전일가를 이용한 수익률
df["daily_return"] = (
    df["close"] / df["prev_close"] - 1
)

valid = (
    (df["close"] > 0) &
    (df["prev_close"] > 0) &
    (df["volume"] > 0) &
    df["sector"].notna() &
    df["daily_return"].notna()
)

df = df[valid].copy()

print("전체 유효 관측:", len(df))
print("첫 관측일:", int(df["is_first_observation"].sum()))
print("수익률 30% 초과:", int((df["daily_return"].abs() > 0.30).sum()))

market_dates = sorted(df["date"].unique())
analysis_dates = market_dates[1:]

# 세 가지 분석 시나리오
scenarios = {
    "기본": pd.Series(True, index=df.index),
    "첫 관측일 제외": ~df["is_first_observation"],
    "첫 관측일 및 30% 초과 제외": (
        ~df["is_first_observation"] &
        (df["daily_return"].abs() <= 0.30)
    )
}

daily_tables = {}

for name, condition in scenarios.items():
    temp = df[condition].copy()

    daily = (
        temp.groupby(["date", "sector"])["daily_return"]
        .agg(["mean", "count"])
        .reset_index()
    )

    daily.loc[daily["count"] < 10, "mean"] = np.nan

    pivot = daily.pivot(
        index="date",
        columns="sector",
        values="mean"
    )

    daily_tables[name] = pivot

# 기본 시나리오의 업종별 관측률로 분석 업종 선정
base = daily_tables["기본"].reindex(analysis_dates)

coverage = base.notna().sum() / len(analysis_dates)
eligible = coverage[coverage >= 0.95].index.tolist()

print("분석 대상 업종:", len(eligible))

# 동일 업종·동일 날짜로 비교
for name in daily_tables:
    daily_tables[name] = (
        daily_tables[name]
        .reindex(index=analysis_dates, columns=eligible)
    )

common = None
for pivot in daily_tables.values():
    dates = pivot.dropna().index
    common = dates if common is None else common.intersection(dates)

common = sorted(common)

print("공통 분석일:", len(common))
print("분석 기간:", common[0].date(), "~", common[-1].date())

all_indices = {}
summary = []

for name, pivot in daily_tables.items():
    returns = pivot.loc[common]

    index = (1 + returns).cumprod() * 100
    spread = index.max(axis=1) - index.min(axis=1)

    all_indices[name] = index

    summary.append({
        "분석방법": name,
        "시작일_격차": spread.iloc[0],
        "마지막일_격차": spread.iloc[-1],
        "최대_격차": spread.max(),
        "최대격차_발생일": spread.idxmax().date(),
        "마지막일_최고업종": index.iloc[-1].idxmax(),
        "마지막일_최고지수": index.iloc[-1].max(),
        "마지막일_최저업종": index.iloc[-1].idxmin(),
        "마지막일_최저지수": index.iloc[-1].min()
    })

summary = pd.DataFrame(summary)
summary.to_csv(OUT / "sensitivity_summary.csv",
               index=False, encoding="utf-8-sig")

# 일자별 업종 지수 저장
for name, index in all_indices.items():
    index.to_csv(
        OUT / f"{name}_업종지수.csv",
        encoding="utf-8-sig"
    )

# 일자별 업종 간 격차 비교
spread_df = pd.DataFrame({
    name: index.max(axis=1) - index.min(axis=1)
    for name, index in all_indices.items()
})
spread_df.to_csv(
    OUT / "sensitivity_daily_spread.csv",
    encoding="utf-8-sig"
)

# 격차 그래프
plt.figure(figsize=(12, 6))
for name, values in spread_df.items():
    plt.plot(values.index, values.values, label=name)

plt.title("Sector Return Spread: Sensitivity Analysis")
plt.xlabel("Date")
plt.ylabel("Spread of Cumulative Sector Index")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "sensitivity_spread.png", dpi=200)
plt.close()

# 마지막 날짜 업종별 누적지수 비교
end_values = pd.DataFrame({
    name: index.iloc[-1]
    for name, index in all_indices.items()
})
end_values.to_csv(
    OUT / "sector_end_values_comparison.csv",
    encoding="utf-8-sig"
)

print("\n===== 시나리오별 결과 =====")
print(summary.round(2).to_string(index=False))

print("\n===== 마지막 날짜 업종별 누적지수 상위 10 =====")
print(end_values.sort_values(
    "기본", ascending=False
).head(10).round(2).to_string())

print("\n저장 위치:", OUT)
