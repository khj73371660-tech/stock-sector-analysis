from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project"
OUT = ROOT / "common4_volume_analysis"
OUT.mkdir(exist_ok=True)

START = pd.Timestamp("2024-04-16")
WINDOWS = [10, 20, 60]
THRESHOLD = 3
HORIZONS = [5, 10, 20]

fonts = {f.name for f in font_manager.fontManager.ttflist}
for font in ["NanumGothic", "Noto Sans CJK KR", "Malgun Gothic"]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break
plt.rcParams["axes.unicode_minus"] = False

rank = pd.read_csv(ROOT / "sector_marketcap_ranking.csv")
sectors = rank.head(13)["sector"].tolist()

df = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "code", "sector",
        "close", "volume", "mktcap_100mn"
    ]
)

df["date"] = pd.to_datetime(df["date"])
df["code"] = df["code"].astype(str).str.zfill(6)
df["sector"] = df["sector"].astype("string").str.strip()

df = df.sort_values(["code", "date"])
df = df.drop_duplicates(["code", "date"], keep="last")

# 공통 질문 2번과 동일한 종목 선정
base = df.loc[
    (df["date"] == START)
    & (df["close"] > 0)
    & (df["mktcap_100mn"] > 0)
    & df["sector"].isin(sectors),
    ["code", "sector"]
].drop_duplicates("code")

base = base.rename(columns={"sector": "fixed_sector"})

calendar = pd.Index(sorted(df["date"].unique()))
day_map = pd.Series(np.arange(len(calendar)), index=calendar)

df = df.merge(base, on="code", how="inner")
df = df.sort_values(["code", "date"]).copy()
df["day_no"] = df["date"].map(day_map).astype(int)

g = df.groupby("code", sort=False)

df["prev_close"] = g["close"].shift(1)
df["prev_day"] = g["day_no"].shift(1)
df["daily_ret"] = df["close"] / df["prev_close"] - 1

valid_today = (
    (df["day_no"] - df["prev_day"] == 1)
    & (df["close"] > 0)
    & (df["prev_close"] > 0)
    & (df["daily_ret"].abs() <= 0.30)
)

# 5·10·20일 후 수익률 및 극단 변동 검증
for h in HORIZONS:
    future_close = g["close"].shift(-h)
    future_day = g["day_no"].shift(-h)

    valid = (
        (future_day - df["day_no"] == h)
        & (df["close"] > 0)
        & (future_close > 0)
    )

    clean = valid.copy()

    for k in range(1, h + 1):
        next_ret = g["daily_ret"].shift(-k)
        next_day = g["day_no"].shift(-k)

        clean &= (
            (next_day - df["day_no"] == k)
            & next_ret.notna()
            & (next_ret.abs() <= 0.30)
        )

    df[f"after{h}"] = (
        future_close / df["close"] - 1
    ).where(valid)

    df[f"clean_after{h}"] = df[f"after{h}"].where(clean)

# 기준 기간별 거래량 급증 계산
results = []
events_all = []

for window in WINDOWS:
    avg = g["volume"].transform(
        lambda s: s.shift(1).rolling(
            window, min_periods=window
        ).mean()
    )

    prior_day = g["day_no"].shift(window)

    ratio = df["volume"] / avg

    valid_history = (
        (df["day_no"] - prior_day == window)
        & (avg > 0)
        & (df["volume"] > 0)
    )

    spikes = df.loc[
        (df["date"] >= START)
        & valid_today
        & valid_history
        & (ratio >= THRESHOLD)
        & np.isfinite(ratio)
    ].copy()

    spikes["volume_ratio"] = ratio.loc[spikes.index]

    # 기존과 동일한 비중첩 사건 선택
    selected = []
    for code, group in spikes.groupby("code", sort=False):
        last_day = -100000
        for idx, row in group.iterrows():
            if row["day_no"] - last_day > 20:
                selected.append(idx)
                last_day = row["day_no"]

    spikes["nonoverlap"] = spikes.index.isin(selected)
    sample = spikes.loc[spikes["nonoverlap"]].copy()

    sample["window"] = window
    events_all.append(sample)

    for h in HORIZONS:
        original = sample[f"after{h}"].dropna() * 100
        clean = sample[f"clean_after{h}"].dropna() * 100

        results.append({
            "window": window,
            "threshold": THRESHOLD,
            "horizon": h,
            "events_total": len(spikes),
            "events_nonoverlap": len(sample),
            "original_n": len(original),
            "clean_n": len(clean),
            "original_mean_pct": original.mean(),
            "clean_mean_pct": clean.mean(),
            "original_median_pct": original.median(),
            "clean_median_pct": clean.median(),
            "clean_positive_pct": (clean > 0).mean() * 100
        })

result = pd.DataFrame(results)

result.to_csv(
    OUT / "definition_window_comparison.csv",
    index=False, encoding="utf-8-sig"
)

events_all = pd.concat(events_all, ignore_index=True)

events_all[
    ["date", "code", "fixed_sector", "window",
     "volume_ratio", "after5", "after10", "after20",
     "clean_after5", "clean_after10", "clean_after20"]
].to_csv(
    OUT / "definition_window_events.csv",
    index=False, encoding="utf-8-sig"
)

# 그래프: 기준 기간별 중앙값 수익률
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(WINDOWS))

for i, h in enumerate(HORIZONS):
    vals = result.loc[
        result["horizon"] == h
    ].set_index("window")["clean_median_pct"].reindex(WINDOWS)

    ax.bar(
        x + (i - 1) * 0.24,
        vals, 0.24,
        label=f"{h}거래일 후"
    )

ax.set_xticks(x, [f"직전 {w}일 평균" for w in WINDOWS])
ax.axhline(0, color="gray", linewidth=1)
ax.set_ylabel("사후 수익률 중앙값 (%)")
ax.set_title("거래량 급증 정의의 기준 기간 변경에 따른 결과")
ax.legend()
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()

fig.savefig(
    OUT / "04_volume_window_sensitivity.png",
    dpi=200
)
plt.close(fig)

print("\n===== 분석 대상 =====")
print("업종:", len(sectors))
print("종목:", base["code"].nunique())

print("\n===== 기준 기간별 급증 사건 수 =====")
print(
    result.drop_duplicates("window")[
        ["window", "events_total", "events_nonoverlap"]
    ].to_string(index=False)
)

print("\n===== 기준 기간별 사후 수익률 =====")
print(
    result[
        ["window", "horizon", "clean_n",
         "clean_mean_pct", "clean_median_pct",
         "clean_positive_pct"]
    ].round(3).to_string(index=False)
)

print("\n저장 완료:", OUT)
