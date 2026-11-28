from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "stock_project"
OUT = ROOT / "common4_volume_analysis"

events = pd.read_csv(
    OUT / "volume_spike_events.csv",
    dtype={"code": str},
    parse_dates=["date"]
)

events = events.loc[
    (events["threshold"] == 3)
    & (events["nonoverlap"] == True)
].copy()

df = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=["date", "code", "close"]
)

df["date"] = pd.to_datetime(df["date"])
df["code"] = df["code"].astype(str).str.zfill(6)

df = df.sort_values(["code", "date"])
df = df.drop_duplicates(["code", "date"], keep="last")

calendar = pd.Index(sorted(df["date"].unique()))
day_map = pd.Series(np.arange(len(calendar)), index=calendar)

df["day_no"] = df["date"].map(day_map)

g = df.groupby("code", sort=False)

df["prev_close"] = g["close"].shift(1)
df["prev_day"] = g["day_no"].shift(1)

df["daily_ret"] = df["close"] / df["prev_close"] - 1

df["bad_daily"] = (
    (df["daily_ret"].abs() > 0.30)
    | (df["day_no"] - df["prev_day"] != 1)
    | (df["close"] <= 0)
    | (df["prev_close"] <= 0)
)

# 급증 전 5일:
# t-5 종가부터 t-1 종가까지
# 실제 수익률 구간은 t-4, t-3, t-2, t-1의 4개 일간 변화
bad_before = pd.Series(False, index=df.index)

for k in range(1, 5):
    past_bad = g["bad_daily"].shift(k)
    past_day = g["day_no"].shift(k)

    bad_before |= past_bad.fillna(True).astype(bool)
    bad_before |= (
        df["day_no"] - past_day != k
    )

# t-5부터 t-1까지의 구간이므로
# t-5의 가격과 t-1의 가격이 필요
day_minus5 = g["day_no"].shift(5)
day_minus1 = g["day_no"].shift(1)

bad_before |= (
    (df["day_no"] - day_minus5 != 5)
    | (df["day_no"] - day_minus1 != 1)
)

df["bad_before5"] = bad_before
df["bad_day0"] = df["bad_daily"]

events = events.merge(
    df[["date", "code", "bad_before5", "bad_day0"]],
    on=["date", "code"],
    how="left"
)

rows = []

for label, col, bad_col in [
    ("급증 전 5일", "ret_before5", "bad_before5"),
    ("급증 당일", "ret_day0", "bad_day0")
]:
    original = events[col].dropna() * 100

    bad = events[bad_col].fillna(True).astype(bool)
    clean = events.loc[~bad, col].dropna() * 100

    rows.append({
        "period": label,
        "original_n": len(original),
        "flagged_n": len(original) - len(clean),
        "clean_n": len(clean),
        "original_mean_pct": original.mean(),
        "clean_mean_pct": clean.mean(),
        "original_median_pct": original.median(),
        "clean_median_pct": clean.median(),
        "original_positive_pct": (original > 0).mean() * 100,
        "clean_positive_pct": (clean > 0).mean() * 100
    })

result = pd.DataFrame(rows)

result.to_csv(
    OUT / "volume_before_day_validation.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 급증 전·당일 수익률 검증 =====")
print(result.round(3).to_string(index=False))

print("\n===== 기존 사후 수익률 검증 결과 =====")

after = pd.read_csv(
    OUT / "volume_sensitivity_before_after.csv"
)

after = after.loc[after["threshold"] == 3]

print(
    after[
        ["horizon", "clean_n", "clean_mean_pct",
         "clean_median_pct", "clean_positive_pct"]
    ].round(3).to_string(index=False)
)

print("\n저장 완료:")
print(OUT / "volume_before_day_validation.csv")
