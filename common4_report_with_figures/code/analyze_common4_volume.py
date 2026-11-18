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
THRESHOLDS = [2, 3, 5]
HORIZONS = [5, 10, 20]

fonts = {f.name for f in font_manager.fontManager.ttflist}
for font in ["NanumGothic", "Noto Sans CJK KR", "Malgun Gothic"]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break
plt.rcParams["axes.unicode_minus"] = False

# 1. 공통 질문 2번과 동일한 대표 업종 선정
rank = pd.read_csv(ROOT / "sector_marketcap_ranking.csv")
sectors = rank.head(13)["sector"].tolist()

df = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "code", "name", "market", "sector",
        "close", "volume", "mktcap_100mn"
    ]
)

df["date"] = pd.to_datetime(df["date"])
df["code"] = df["code"].astype(str).str.zfill(6)
df["sector"] = df["sector"].astype("string").str.strip()
df = df.sort_values(["code", "date"])
df = df.drop_duplicates(["code", "date"], keep="last")

# 전체 시장 거래일 달력
calendar = pd.Index(sorted(df["date"].unique()))
day_number = pd.Series(
    np.arange(len(calendar)), index=calendar
)

base = df.loc[
    (df["date"] == START)
    & (df["close"] > 0)
    & (df["mktcap_100mn"] > 0)
    & df["sector"].isin(sectors),
    ["code", "sector"]
].copy()

base = base.rename(columns={"sector": "fixed_sector"})
base = base.drop_duplicates("code")

df = df.merge(base, on="code", how="inner")
df = df.sort_values(["code", "date"]).copy()
df["day_number"] = df["date"].map(day_number).astype(int)

g = df.groupby("code", sort=False)

# 2. 과거 20거래일 거래량 평균
# 당일 거래량 제외, 거래량 0은 유효한 관측값으로 유지
df["prev20_volume"] = g["volume"].transform(
    lambda s: s.shift(1).rolling(
        20, min_periods=20
    ).mean()
)

df["volume_ratio"] = df["volume"] / df["prev20_volume"]

# 과거 20거래일이 연속적으로 관측되었는지 확인
df["day_minus20"] = g["day_number"].shift(20)
df["valid_history"] = (
    (df["day_number"] - df["day_minus20"] == 20)
    & (df["prev20_volume"] > 0)
    & (df["volume"] > 0)
)

# 3. 급증 이전, 당일, 이후 수익률
df["prev_close"] = g["close"].shift(1)
df["prev_day"] = g["day_number"].shift(1)

df["ret_day0"] = np.where(
    (df["day_number"] - df["prev_day"] == 1)
    & (df["prev_close"] > 0)
    & (df["close"] > 0),
    df["close"] / df["prev_close"] - 1,
    np.nan
)

df["close_before5"] = g["close"].shift(5)
df["day_before5"] = g["day_number"].shift(5)

df["ret_before5"] = np.where(
    (df["day_number"] - df["day_before5"] == 5)
    & (df["close_before5"] > 0)
    & (df["prev_close"] > 0),
    df["prev_close"] / df["close_before5"] - 1,
    np.nan
)

for h in HORIZONS:
    future_close = g["close"].shift(-h)
    future_day = g["day_number"].shift(-h)

    df[f"ret_after{h}"] = np.where(
        (future_day - df["day_number"] == h)
        & (df["close"] > 0)
        & (future_close > 0),
        future_close / df["close"] - 1,
        np.nan
    )

# 4. 거래량 급증 사건
events = df.loc[
    df["valid_history"]
    & (df["date"] >= START)
    & np.isfinite(df["volume_ratio"])
    & (df["ret_day0"].abs() <= 0.30)
].copy()

# 당일 극단적 수익률 제외.
# 사후 수익률은 우선 원자료 그대로 계산하고
# 이후 별도 민감도 분석에서 확인한다.

records = []
all_events = []

for threshold in THRESHOLDS:
    sub = events.loc[
        events["volume_ratio"] >= threshold
    ].copy()

    sub["threshold"] = threshold

    # 같은 종목에서 20거래일 이내 반복된 급증은
    # 별도 비중첩 사건 표본에서 제외
    selected_indices = []
    for code, group in sub.groupby("code", sort=False):
        last_day = -100000
        for idx, row in group.iterrows():
            if row["day_number"] - last_day > 20:
                selected_indices.append(idx)
                last_day = row["day_number"]

    sub["nonoverlap"] = sub.index.isin(selected_indices)
    all_events.append(sub)

    for sample_name, sample in [
        ("전체 사건", sub),
        ("20거래일 간격", sub.loc[sub["nonoverlap"]])
    ]:
        for label, col in [
            ("급증 전 5일", "ret_before5"),
            ("급증 당일", "ret_day0"),
            ("급증 후 5일", "ret_after5"),
            ("급증 후 10일", "ret_after10"),
            ("급증 후 20일", "ret_after20")
        ]:
            values = sample[col].dropna() * 100
            records.append({
                "threshold": threshold,
                "sample": sample_name,
                "period": label,
                "events_total": len(sample),
                "valid_returns": len(values),
                "mean_pct": values.mean(),
                "median_pct": values.median(),
                "positive_ratio_pct": (
                    (values > 0).mean() * 100
                    if len(values) else np.nan
                )
            })

result = pd.DataFrame(records)
result.to_csv(
    OUT / "volume_spike_return_summary.csv",
    index=False, encoding="utf-8-sig"
)

all_events = pd.concat(all_events, ignore_index=True)
keep_cols = [
    "date", "code", "name", "fixed_sector",
    "volume", "prev20_volume", "volume_ratio",
    "threshold", "nonoverlap",
    "ret_before5", "ret_day0",
    "ret_after5", "ret_after10", "ret_after20"
]
all_events[keep_cols].to_csv(
    OUT / "volume_spike_events.csv",
    index=False, encoding="utf-8-sig"
)

# 5. 그림 1: 기준별 사건 수
counts = (
    all_events.groupby("threshold")
    .agg(
        total=("code", "size"),
        nonoverlap=("nonoverlap", "sum")
    )
    .reindex(THRESHOLDS)
)

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(THRESHOLDS))
ax.bar(x - 0.18, counts["total"], 0.36, label="전체 사건")
ax.bar(x + 0.18, counts["nonoverlap"], 0.36,
       label="20거래일 간격")
ax.set_xticks(x, [f"{t}배 이상" for t in THRESHOLDS])
ax.set_ylabel("거래량 급증 사건 수")
ax.set_title("거래량 급증 기준에 따른 사건 수")
ax.legend()
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(
    OUT / "01_volume_spike_counts.png", dpi=200
)
plt.close(fig)

# 6. 그림 2: 3배 기준 급증 전후 수익률
plot2 = result.loc[
    (result["threshold"] == 3)
    & (result["sample"] == "20거래일 간격")
]

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(plot2["period"], plot2["mean_pct"])
ax.axhline(0, color="gray", linewidth=1)
ax.set_ylabel("평균 수익률 (%)")
ax.set_title("거래량 3배 급증 전후 평균 수익률")
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(
    OUT / "02_volume_spike_event_returns.png", dpi=200
)
plt.close(fig)

# 7. 그림 3: 급증 기준별 사후 수익률
plot3 = result.loc[
    (result["sample"] == "20거래일 간격")
    & result["period"].isin([
        "급증 후 5일", "급증 후 10일", "급증 후 20일"
    ])
]

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(THRESHOLDS))
for i, period in enumerate([
    "급증 후 5일", "급증 후 10일", "급증 후 20일"
]):
    vals = plot3.loc[
        plot3["period"] == period
    ].set_index("threshold")["mean_pct"].reindex(THRESHOLDS)

    ax.bar(x + (i-1)*0.24, vals, 0.24, label=period)

ax.set_xticks(x, [f"{t}배 이상" for t in THRESHOLDS])
ax.axhline(0, color="gray", linewidth=1)
ax.set_ylabel("평균 누적수익률 (%)")
ax.set_title("거래량 급증 기준별 이후 수익률")
ax.legend()
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(
    OUT / "03_volume_threshold_sensitivity.png", dpi=200
)
plt.close(fig)

print("\n===== 기본 자료 =====")
print("선정 업종:", len(sectors))
print("기준일 종목:", base["code"].nunique())
print("관측 기간:", df["date"].min().date(),
      "~", df["date"].max().date())

print("\n===== 급증 사건 수 =====")
print(counts.to_string())

print("\n===== 3배 급증 전후 수익률 (20거래일 간격) =====")
print(plot2[
    ["period", "valid_returns", "mean_pct",
     "median_pct", "positive_ratio_pct"]
].round(3).to_string(index=False))

print("\n===== 기준별 사후 수익률 (20거래일 간격) =====")
print(plot3[
    ["threshold", "period", "valid_returns",
     "mean_pct", "median_pct"]
].round(3).to_string(index=False))

print("\n===== 생성된 그림 =====")
for p in sorted(OUT.glob("*.png")):
    print(p)
