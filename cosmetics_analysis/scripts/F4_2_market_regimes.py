
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
R = ROOT / "results"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

sample = pd.read_parquet(
    DATA / "F4_1_analysis_panel.parquet"
)

daily = pd.read_parquet(
    DATA / "F4_1_daily_returns.parquet"
)

market = pd.read_parquet(
    ROOT.parent / "corrected/price_trading_days.parquet",
    columns=[
        "date", "code", "market", "close",
        "prev_close", "volume", "mktcap_100mn"
    ]
)

def save(df, name):
    df.to_csv(
        R / f"F4_2_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

def show(title, df):
    print(f"\n===== {title} =====")
    print(df.round(4).to_string(index=False))

for df in [sample, daily, market]:
    df["code"] = df["code"].astype(str).str.zfill(6)

daily["date"] = pd.to_datetime(daily["date"])
market["date"] = pd.to_datetime(market["date"])

# ==========================================
# 1. 시장수익률 계산
# ==========================================

market = market.loc[
    market["date"].between(BASE, END)
].copy()

market = market.loc[
    market["market"].astype(str).str.upper().isin(
        ["KOSPI", "KOSDAQ", "코스피", "코스닥"]
    )
].copy()

market = market.sort_values(
    ["code", "date"]
).drop_duplicates(["code", "date"])

for col in [
    "close", "prev_close", "volume", "mktcap_100mn"
]:
    market[col] = pd.to_numeric(
        market[col], errors="coerce"
    )

market["lag_cap"] = market.groupby(
    "code"
)["mktcap_100mn"].shift(1)

market["market_stock_return"] = (
    market["close"] / market["prev_close"] - 1
)

valid = (
    (market["close"] > 0)
    & (market["prev_close"] > 0)
    & (market["volume"] > 0)
    & (market["lag_cap"] > 0)
    & (market["market_stock_return"].abs() <= .30)
    & (market["date"] > BASE)
)

market = market.loc[valid].copy()

market["weighted_return"] = (
    market["lag_cap"]
    * market["market_stock_return"]
)

index = market.groupby("date").agg(
    stocks=("code", "nunique"),
    total_weight=("lag_cap", "sum"),
    weighted_sum=("weighted_return", "sum")
).reset_index()

index["market_return"] = (
    index["weighted_sum"] / index["total_weight"]
)

if index.empty:
    raise ValueError("시장수익률 계산 결과가 비어 있습니다.")

threshold = index["market_return"].quantile(.10)

index["regime"] = np.where(
    index["market_return"] <= threshold,
    "crash",
    "normal"
)

index["market_return_pct"] = (
    index["market_return"] * 100
)

print("===== 시장 급락 기준 =====")
print("전체 시장 거래일:", len(index))
print("급락 기준:", round(threshold*100, 4), "%")
print(index["regime"].value_counts())

save(index, "market_regimes")

regime_summary = index.groupby("regime").agg(
    days=("date", "size"),
    mean_return=("market_return_pct", "mean"),
    median_return=("market_return_pct", "median"),
    min_return=("market_return_pct", "min"),
    max_return=("market_return_pct", "max")
).reset_index()

show("시장 구간별 기초통계", regime_summary)
save(regime_summary, "market_regime_summary")

crash_dates = index.loc[
    index["regime"] == "crash"
].sort_values("market_return")

show("시장 급락일 상위 20개", crash_dates.head(20))
save(crash_dates, "crash_dates")

# ==========================================
# 2. 화장품 종목 수익률과 시장 구간 연결
# ==========================================

daily = daily.drop(
    columns=["debt_ratio", "debt_group", "name"],
    errors="ignore"
)

panel = daily.merge(
    sample[["code", "name", "debt_ratio", "debt_group"]],
    on="code",
    how="inner",
    validate="many_to_one"
)

panel = panel.merge(
    index[["date", "market_return", "regime"]],
    on="date",
    how="inner",
    validate="many_to_one"
)

panel["return_pct"] = panel["daily_return"] * 100

panel["abnormal_return"] = (
    panel["daily_return"] - panel["market_return"]
)

print("\n===== 시장 구간 연결 결과 =====")
print("연결 전 일별 수익률:", len(daily))
print("연결 후 일별 수익률:", len(panel))
print("분석 종목:", panel["code"].nunique())
print(panel["regime"].value_counts())

# ==========================================
# 3. 종목별 급락 / 보통 구간 변동성
# ==========================================

def downside(v):
    return np.sqrt(
        np.mean(np.minimum(v, 0)**2)
    ) * np.sqrt(252) * 100

def upside(v):
    return np.sqrt(
        np.mean(np.maximum(v, 0)**2)
    ) * np.sqrt(252) * 100

stock = panel.groupby(
    ["code", "name", "debt_ratio", "debt_group", "regime"]
).agg(
    trading_days=("daily_return", "size"),
    volatility=(
        "daily_return",
        lambda v: v.std(ddof=1)*np.sqrt(252)*100
    ),
    mean_return=("return_pct", "mean"),
    median_return=("return_pct", "median"),
    mean_abs_return=(
        "return_pct", lambda v: v.abs().mean()
    ),
    downside_rms=("daily_return", downside),
    upside_rms=("daily_return", upside),
    negative_days_pct=(
        "daily_return", lambda v: (v < 0).mean()*100
    ),
    mean_abnormal_return=(
        "abnormal_return", lambda v: v.mean()*100
    ),
    worst_return=("return_pct", "min")
).reset_index()

# 급락일 10일 이상, 보통일 60일 이상
# 두 조건을 모두 만족하는 종목만 비교

counts = stock.pivot(
    index="code",
    columns="regime",
    values="trading_days"
).fillna(0)

eligible = counts.index[
    (counts["crash"] >= 10)
    & (counts["normal"] >= 60)
]

stock["included"] = stock["code"].isin(eligible)

balanced = stock.loc[
    stock["included"]
].copy()

print("\n===== 최종 비교 표본 =====")
print("초기 종목:", len(sample))
print("최종 종목:", len(eligible))
print("제외 종목:", len(sample)-len(eligible))

show(
    "거래일 부족 제외 종목",
    stock.loc[
        ~stock["included"],
        ["code", "name", "regime", "trading_days"]
    ]
)

save(stock, "stock_regime_all")
save(balanced, "stock_regime_balanced")

# ==========================================
# 4. 급락 / 보통 구간 상관관계
# ==========================================

correlations = []

metrics = [
    "volatility",
    "mean_abs_return",
    "downside_rms",
    "upside_rms",
    "mean_return",
    "mean_abnormal_return",
    "negative_days_pct"
]

for regime, d in balanced.groupby("regime"):

    for metric in metrics:

        p = pearsonr(d["debt_ratio"], d[metric])
        s = spearmanr(d["debt_ratio"], d[metric])

        correlations.append({
            "regime": regime,
            "metric": metric,
            "stocks": len(d),
            "pearson": p.statistic,
            "pearson_p": p.pvalue,
            "spearman": s.statistic,
            "spearman_p": s.pvalue
        })

corr = pd.DataFrame(correlations)

show("시장 구간별 상관관계", corr)
save(corr, "regime_correlations")

# ==========================================
# 5. 고부채 / 저부채 집단 비교
# ==========================================

group = balanced.groupby(
    ["regime", "debt_group"]
).agg(
    stocks=("code", "nunique"),
    mean_debt=("debt_ratio", "mean"),
    mean_volatility=("volatility", "mean"),
    median_volatility=("volatility", "median"),
    mean_return=("mean_return", "mean"),
    median_return=("mean_return", "median"),
    mean_abs_return=("mean_abs_return", "mean"),
    downside_rms=("downside_rms", "mean"),
    upside_rms=("upside_rms", "mean"),
    negative_days_pct=("negative_days_pct", "mean"),
    mean_abnormal_return=("mean_abnormal_return", "mean"),
    mean_worst_return=("worst_return", "mean")
).reset_index()

show("시장 구간별 고부채 / 저부채 비교", group)
save(group, "regime_group_summary")

gaps = []

for regime, d in group.groupby("regime"):

    h = d.loc[d["debt_group"] == "high_debt"].iloc[0]
    l = d.loc[d["debt_group"] == "low_debt"].iloc[0]

    gaps.append({
        "regime": regime,
        "volatility_gap":
            h["mean_volatility"]-l["mean_volatility"],
        "return_gap":
            h["mean_return"]-l["mean_return"],
        "abs_return_gap":
            h["mean_abs_return"]-l["mean_abs_return"],
        "downside_gap":
            h["downside_rms"]-l["downside_rms"],
        "upside_gap":
            h["upside_rms"]-l["upside_rms"],
        "abnormal_return_gap":
            h["mean_abnormal_return"]
            - l["mean_abnormal_return"]
    })

gaps = pd.DataFrame(gaps)

show("고부채 - 저부채 차이", gaps)
save(gaps, "regime_group_gaps")

# ==========================================
# 6. 동일 기업의 급락 / 보통 구간 변화
# ==========================================

wide = balanced.pivot(
    index=["code", "name", "debt_ratio", "debt_group"],
    columns="regime",
    values=[
        "volatility",
        "mean_return",
        "mean_abs_return",
        "downside_rms",
        "upside_rms",
        "mean_abnormal_return",
        "negative_days_pct",
        "trading_days"
    ]
)

wide.columns = [
    f"{metric}_{regime}"
    for metric, regime in wide.columns
]

wide = wide.reset_index()

wide["volatility_change"] = (
    wide["volatility_crash"]
    - wide["volatility_normal"]
)

wide["volatility_ratio"] = (
    wide["volatility_crash"]
    / wide["volatility_normal"].replace(0, np.nan)
)

wide["return_change"] = (
    wide["mean_return_crash"]
    - wide["mean_return_normal"]
)

wide["downside_change"] = (
    wide["downside_rms_crash"]
    - wide["downside_rms_normal"]
)

wide["abs_return_change"] = (
    wide["mean_abs_return_crash"]
    - wide["mean_abs_return_normal"]
)

change = wide.groupby("debt_group").agg(
    stocks=("code", "size"),
    mean_volatility_normal=("volatility_normal", "mean"),
    mean_volatility_crash=("volatility_crash", "mean"),
    mean_volatility_change=("volatility_change", "mean"),
    median_volatility_change=("volatility_change", "median"),
    mean_volatility_ratio=("volatility_ratio", "mean"),
    mean_return_change=("return_change", "mean"),
    mean_downside_change=("downside_change", "mean"),
    mean_abs_return_change=("abs_return_change", "mean")
).reset_index()

show("동일 기업의 시장 구간별 변화", change)
save(change, "paired_group_changes")
save(wide, "paired_stock_changes")

change_corr = []

for metric in [
    "volatility_change",
    "volatility_ratio",
    "return_change",
    "downside_change",
    "abs_return_change"
]:

    d = wide.dropna(subset=[metric])

    p = pearsonr(d["debt_ratio"], d[metric])
    s = spearmanr(d["debt_ratio"], d[metric])

    change_corr.append({
        "metric": metric,
        "n": len(d),
        "pearson": p.statistic,
        "pearson_p": p.pvalue,
        "spearman": s.statistic,
        "spearman_p": s.pvalue
    })

change_corr = pd.DataFrame(change_corr)

show("부채비율과 급락 구간 변화의 관계", change_corr)
save(change_corr, "paired_change_correlations")

# ==========================================
# 7. 대표 기업 및 특이 사례
# ==========================================

cols = [
    "code", "name", "debt_ratio",
    "volatility_normal", "volatility_crash",
    "volatility_change", "volatility_ratio",
    "mean_return_normal", "mean_return_crash",
    "downside_change"
]

show(
    "급락 구간 변동성 증가 상위 15개",
    wide.nlargest(15, "volatility_change")[cols]
)

show(
    "급락 구간 변동성 증가 하위 10개",
    wide.nsmallest(10, "volatility_change")[cols]
)

show(
    "시장 급락일 평균 수익률 하위 15개",
    wide.nsmallest(15, "mean_return_crash")[cols]
)

cases = wide.loc[
    wide["code"].isin([
        "244460", "192820", "161890", "900300",
        "082660", "278470", "226340", "051900"
    ])
]

show("F4-1 대표 기업의 급락 구간 비교", cases[cols])
save(cases, "representative_cases")

# ==========================================
# 8. 주요 급락일 화장품 집단 반응
# ==========================================

event = panel.loc[
    (panel["regime"] == "crash")
    & panel["code"].isin(eligible)
].groupby(
    ["date", "debt_group"]
).agg(
    stocks=("code", "nunique"),
    mean_return=("return_pct", "mean"),
    median_return=("return_pct", "median")
).reset_index()

event_wide = event.pivot(
    index="date",
    columns="debt_group",
    values="mean_return"
).reset_index()

event_wide = event_wide.merge(
    index[["date", "market_return_pct"]],
    on="date"
)

event_wide["return_gap"] = (
    event_wide["high_debt"]
    - event_wide["low_debt"]
)

show(
    "시장 최대 급락일 집단별 반응",
    event_wide.nsmallest(15, "market_return_pct")
)

show(
    "고부채 집단 상대적 하락폭 상위 10일",
    event_wide.nsmallest(10, "return_gap")
)

save(event, "crash_day_group_returns")
save(event_wide, "crash_day_comparison")

# ==========================================
# 9. 1차 발표와 비교
# ==========================================

comparison = corr.loc[
    corr["metric"] == "volatility",
    ["regime", "stocks", "pearson", "spearman"]
].copy()

comparison["first_market_pearson"] = (
    comparison["regime"].map({
        "normal": .0902,
        "crash": .0039
    })
)

comparison["first_market_spearman"] = (
    comparison["regime"].map({
        "normal": .0275,
        "crash": -.0196
    })
)

show("1차 발표 전체 시장 결과와 비교", comparison)
save(comparison, "first_market_comparison")

# ==========================================
# 10. 최종 저장
# ==========================================

panel.to_parquet(
    DATA / "F4_2_regime_panel.parquet",
    index=False
)

balanced.to_parquet(
    DATA / "F4_2_stock_regime_balanced.parquet",
    index=False
)

print("\n===== F4-2 기본 분석 완료 =====")
print("최종 비교 종목:", len(eligible))
print("전체 연결 관측치:", len(panel))

for path in sorted(R.glob("F4_2_*.csv")):
    print(
        path.name,
        f"({path.stat().st_size/1024:.2f} KB)"
    )
