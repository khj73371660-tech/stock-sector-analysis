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
events = events.loc[events["nonoverlap"] == True].copy()

prices = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=["date", "code", "close"]
)

prices["date"] = pd.to_datetime(prices["date"])
prices["code"] = prices["code"].astype(str).str.zfill(6)
prices = prices.sort_values(["code", "date"])
prices = prices.drop_duplicates(["code", "date"], keep="last")

days = pd.Index(sorted(prices["date"].unique()))
day_map = pd.Series(np.arange(len(days)), index=days)

prices["day_no"] = prices["date"].map(day_map)

g = prices.groupby("code", sort=False)

prices["lag_close"] = g["close"].shift(1)
prices["lag_day"] = g["day_no"].shift(1)

prices["daily_ret"] = prices["close"] / prices["lag_close"] - 1

prices["bad_daily"] = (
    (prices["daily_ret"].abs() > 0.30)
    | (prices["day_no"] - prices["lag_day"] != 1)
    | (prices["close"] <= 0)
    | (prices["lag_close"] <= 0)
)

for h in [5, 10, 20]:
    bad = pd.Series(False, index=prices.index)

    for k in range(1, h + 1):
        future_bad = g["bad_daily"].shift(-k)
        future_day = g["day_no"].shift(-k)

        bad |= future_bad.fillna(True).astype(bool)
        bad |= (future_day - prices["day_no"] != k)

    prices[f"bad_{h}"] = bad

events = events.merge(
    prices[["date", "code", "bad_5", "bad_10", "bad_20"]],
    on=["date", "code"],
    how="left"
)

rows = []

for threshold in [2, 3, 5]:
    sub = events.loc[events["threshold"] == threshold]

    for h in [5, 10, 20]:
        col = f"ret_after{h}"
        original = sub[col].dropna() * 100

        clean = sub.loc[
            ~sub[f"bad_{h}"].fillna(True).astype(bool),
            col
        ].dropna() * 100

        rows.append({
            "threshold": threshold,
            "horizon": h,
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
    OUT / "volume_sensitivity_before_after.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 거래량 급증 기준별 수익률 검증 =====")
print(result.round(3).to_string(index=False))

print("\n저장 완료:")
print(OUT / "volume_sensitivity_before_after.csv")
