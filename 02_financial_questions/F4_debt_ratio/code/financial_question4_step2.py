from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question4"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

LABELS = ["저부채", "중부채", "고부채"]
COLORS = ["#91B8A5", "#B9C9D9", "#D9A19A"]

# 한글 폰트
fonts = font_manager.fontManager.ttflist

for candidate in [
    "NanumGothic",
    "Noto Sans CJK KR",
    "Malgun Gothic",
    "NanumBarunGothic"
]:
    if any(f.name == candidate for f in fonts):
        plt.rcParams["font.family"] = candidate
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

def save_csv(df, filename):
    df.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig"
    )

def normalize_code(s):
    return (
        s.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )

print("===== 1. 기존 분석 결과 읽기 =====", flush=True)

sector = pd.read_csv(
    OUT / "step1_sector_summary_main.csv"
)

daily = pd.read_csv(
    OUT / "step1_sector_daily_returns.csv"
)

daily["date"] = pd.to_datetime(daily["date"])

daily = daily.merge(
    sector[["sector", "debt_median", "debt_group"]],
    on="sector",
    how="inner"
)

print("기본 분석 업종:", sector["sector"].nunique())
print("기본 분석 종목:", sector["n_stocks"].sum())
print("업종별 일별 수익률 행:", len(daily))

print("\n===== 2. 전체 시장 수익률 계산 =====", flush=True)

price = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "folder_date", "code", "market",
        "close", "prev_close", "volume",
        "mktcap_100mn"
    ]
)

price["date"] = pd.to_datetime(
    price["date"], errors="coerce"
)

price["folder_date"] = pd.to_datetime(
    price["folder_date"], errors="coerce"
)

price["code"] = normalize_code(price["code"])

for c in [
    "close", "prev_close", "volume", "mktcap_100mn"
]:
    price[c] = pd.to_numeric(
        price[c], errors="coerce"
    )

price = price[
    (price["date"] >= BASE)
    & (price["date"] <= END)
    & (price["folder_date"] <= END)
].copy()

price = (
    price.sort_values(["date", "code", "folder_date"])
    .drop_duplicates(["date", "code"], keep="first")
)

# 재무제표를 보유한 종목을 일반 기업의 대용 표본으로 사용
# ETF·ETN 등 금융상품이 시장 지표에 섞이는 것을 줄임
financial_codes = pd.read_csv(
    OUT / "step1_baseline_debt_all.csv",
    dtype={"code": str}
)

financial_codes["code"] = normalize_code(
    financial_codes["code"]
)

price = price[
    price["code"].isin(financial_codes["code"])
].copy()

price = price.sort_values(["code", "date"])

# 직전 관측일 시가총액
price["lag_cap"] = (
    price.groupby("code")["mktcap_100mn"].shift(1)
)

price["daily_return"] = (
    price["close"] / price["prev_close"] - 1
)

price = price[
    (price["date"] > BASE)
    & (price["close"] > 0)
    & (price["prev_close"] > 0)
    & (price["volume"] > 0)
    & np.isfinite(price["daily_return"])
    & (price["daily_return"].abs() <= 0.3001)
    & (price["lag_cap"] > 0)
].copy()

price["weighted_return"] = (
    price["daily_return"] * price["lag_cap"]
)

market = (
    price.groupby("date")
    .agg(
        weighted_sum=("weighted_return", "sum"),
        cap_sum=("lag_cap", "sum"),
        market_equal=("daily_return", "mean"),
        n_stocks=("code", "nunique")
    )
    .reset_index()
)

market["market_return"] = (
    market["weighted_sum"] / market["cap_sum"]
)

market = market.sort_values("date")

print("시장 지표 계산 종목:", price["code"].nunique())
print("시장 지표 거래일:", len(market))

del price

save_csv(market, "step2_market_returns.csv")

# 모든 분석 업종의 수익률이 존재하는 공통 거래일 사용
coverage = (
    daily.groupby("date")["sector"].nunique()
)

common_dates = coverage[
    coverage == sector["sector"].nunique()
].index

daily = daily[
    daily["date"].isin(common_dates)
].copy()

market = market[
    market["date"].isin(common_dates)
].copy()

daily = daily[
    daily["date"].isin(market["date"])
].copy()

print("\n===== 3. 공통 거래일 확보 =====")
print("61개 업종 공통 거래일:", len(market))

if len(market) < 100:
    raise RuntimeError(
        "공통 거래일이 너무 적습니다."
    )

# 분석 함수
def analyze(q=0.10, market_col="market_return",
            return_col="equal_return"):

    m = market.copy()

    threshold = m[market_col].quantile(q)

    m["regime"] = np.where(
        m[market_col] <= threshold,
        "급락일",
        "보통일"
    )

    d = daily.merge(
        m[["date", market_col, "regime"]],
        on="date",
        how="inner"
    )

    d["return_pct"] = d[return_col] * 100

    # 시장 수익률 대비 상대 수익률
    d["relative_return_pct"] = (
        d[return_col] - d[market_col]
    ) * 100

    # 업종별·구간별 통계량
    stats = (
        d.groupby(["sector", "regime"])
        .agg(
            n_days=("return_pct", "count"),
            mean_return=("return_pct", "mean"),
            volatility=("return_pct", "std"),
            mean_relative_return=(
                "relative_return_pct", "mean"
            )
        )
        .reset_index()
    )

    wide = stats.pivot(
        index="sector",
        columns="regime",
        values=[
            "n_days",
            "mean_return",
            "volatility",
            "mean_relative_return"
        ]
    )

    wide.columns = [
        f"{a}_{b}" for a, b in wide.columns
    ]

    wide = wide.reset_index().merge(
        sector[[
            "sector", "debt_median",
            "debt_group", "n_stocks"
        ]],
        on="sector",
        how="inner"
    )

    # 두 구간의 차이
    wide["return_change"] = (
        wide["mean_return_급락일"]
        - wide["mean_return_보통일"]
    )

    wide["volatility_change"] = (
        wide["volatility_급락일"]
        - wide["volatility_보통일"]
    )

    wide["relative_return_change"] = (
        wide["mean_relative_return_급락일"]
        - wide["mean_relative_return_보통일"]
    )

    # 부채비율 집단별 업종 통계량 평균
    group = (
        wide.groupby("debt_group")
        .agg(
            n_sectors=("sector", "size"),
            debt_median=("debt_median", "median"),
            normal_return=("mean_return_보통일", "mean"),
            crash_return=("mean_return_급락일", "mean"),
            normal_vol=("volatility_보통일", "mean"),
            crash_vol=("volatility_급락일", "mean"),
            normal_relative=(
                "mean_relative_return_보통일", "mean"
            ),
            crash_relative=(
                "mean_relative_return_급락일", "mean"
            ),
            return_change=("return_change", "mean"),
            volatility_change=("volatility_change", "mean")
        )
        .reindex(LABELS)
        .reset_index()
    )

    # 구간별 상관계수
    correlations = []

    for regime in ["보통일", "급락일"]:
        for metric in ["mean_return", "volatility"]:

            y = wide[f"{metric}_{regime}"]

            correlations.append({
                "regime": regime,
                "metric": metric,
                "pearson": wide["debt_median"].corr(
                    y, method="pearson"
                ),
                "spearman": wide["debt_median"].corr(
                    y, method="spearman"
                )
            })

    corr = pd.DataFrame(correlations)

    low = group[
        group["debt_group"] == "저부채"
    ].iloc[0]

    high = group[
        group["debt_group"] == "고부채"
    ].iloc[0]

    crash_corr = corr[
        (corr["regime"] == "급락일")
        & (corr["metric"] == "volatility")
    ].iloc[0]

    normal_corr = corr[
        (corr["regime"] == "보통일")
        & (corr["metric"] == "volatility")
    ].iloc[0]

    crash_return_corr = corr[
        (corr["regime"] == "급락일")
        & (corr["metric"] == "mean_return")
    ].iloc[0]

    summary = {
        "quantile": q,
        "market_definition": market_col,
        "sector_definition": return_col,
        "threshold_pct": threshold * 100,
        "crash_days": int((m["regime"] == "급락일").sum()),
        "normal_days": int((m["regime"] == "보통일").sum()),
        "normal_vol_pearson": normal_corr["pearson"],
        "crash_vol_pearson": crash_corr["pearson"],
        "normal_vol_spearman": normal_corr["spearman"],
        "crash_vol_spearman": crash_corr["spearman"],
        "crash_return_pearson": crash_return_corr["pearson"],
        "crash_return_spearman": crash_return_corr["spearman"],
        "normal_high_minus_low_return": (
            high["normal_return"] - low["normal_return"]
        ),
        "crash_high_minus_low_return": (
            high["crash_return"] - low["crash_return"]
        ),
        "normal_high_minus_low_vol": (
            high["normal_vol"] - low["normal_vol"]
        ),
        "crash_high_minus_low_vol": (
            high["crash_vol"] - low["crash_vol"]
        ),
        "return_gap_change": (
            (high["crash_return"] - low["crash_return"])
            - (high["normal_return"] - low["normal_return"])
        ),
        "vol_gap_change": (
            (high["crash_vol"] - low["crash_vol"])
            - (high["normal_vol"] - low["normal_vol"])
        )
    }

    return m, d, wide, group, corr, summary


# 기본 분석
m, d, wide, group, corr, summary = analyze()

print("\n===== 4. 급락일 및 보통일 구분 =====")
print("급락 기준:", round(summary["threshold_pct"], 4), "%")
print("급락일:", summary["crash_days"])
print("보통일:", summary["normal_days"])

market_summary = (
    m.groupby("regime")
    .agg(
        n_days=("date", "size"),
        mean_return=("market_return", "mean"),
        volatility=("market_return", "std"),
        min_return=("market_return", "min"),
        max_return=("market_return", "max")
    )
    .reset_index()
)

for c in [
    "mean_return", "volatility",
    "min_return", "max_return"
]:
    market_summary[c] *= 100

print(market_summary.round(4).to_string(index=False))

print("\n===== 시장 수익률 하위 10거래일 =====")

print(
    m.assign(
        market_return_pct=m["market_return"] * 100
    )
    .sort_values("market_return")
    [["date", "market_return_pct", "n_stocks"]]
    .head(10)
    .round(4)
    .to_string(index=False)
)

print("\n===== 5. 구간별 상관분석 =====")
print(corr.round(4).to_string(index=False))

print("\n===== 6. 부채비율 집단별 비교 =====")
print(group.round(4).to_string(index=False))

print("\n===== 7. 고부채 - 저부채 차이 =====")

for k, v in summary.items():
    if "minus_low" in k or "gap_change" in k:
        print(k, ":", round(v, 4))

print("\n===== 급락일 평균 수익률 하위 10개 업종 =====")

show = [
    "sector", "debt_median", "debt_group",
    "mean_return_급락일", "mean_return_보통일",
    "volatility_급락일", "volatility_보통일"
]

print(
    wide.sort_values("mean_return_급락일")
    [show].head(10).round(4).to_string(index=False)
)

print("\n===== 급락일 변동성 상위 10개 업종 =====")

print(
    wide.sort_values(
        "volatility_급락일", ascending=False
    )[show].head(10).round(4).to_string(index=False)
)

save_csv(m, "step2_market_regimes.csv")
save_csv(market_summary, "step2_market_summary.csv")
save_csv(wide, "step2_sector_regime_summary.csv")
save_csv(group, "step2_debt_group_regime_summary.csv")
save_csv(corr, "step2_regime_correlations.csv")

d.to_parquet(
    OUT / "step2_regime_panel.parquet",
    index=False
)

# 민감도 분석
settings = [
    ("기본: 하위 10%", 0.10,
     "market_return", "equal_return"),
    ("하위 5%", 0.05,
     "market_return", "equal_return"),
    ("하위 20%", 0.20,
     "market_return", "equal_return"),
    ("시장 동일가중", 0.10,
     "market_equal", "equal_return"),
    ("업종 시총가중", 0.10,
     "market_return", "cap_return")
]

sensitivity = []

for label, q, mc, rc in settings:
    _, _, _, _, _, result = analyze(
        q=q,
        market_col=mc,
        return_col=rc
    )

    result["definition"] = label
    sensitivity.append(result)

sensitivity = pd.DataFrame(sensitivity)

print("\n===== 8. 민감도 분석 =====")

show_sens = [
    "definition",
    "threshold_pct",
    "crash_days",
    "normal_vol_pearson",
    "crash_vol_pearson",
    "normal_vol_spearman",
    "crash_vol_spearman",
    "crash_return_pearson",
    "crash_return_spearman",
    "crash_high_minus_low_return",
    "crash_high_minus_low_vol",
    "return_gap_change",
    "vol_gap_change"
]

print(
    sensitivity[show_sens]
    .round(4)
    .to_string(index=False)
)

save_csv(sensitivity, "step2_sensitivity.csv")

# 그림 1. 시장 급락일
fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(
    m["date"],
    m["market_return"] * 100,
    color="#7890A5",
    linewidth=0.8,
    label="시장 수익률"
)

crash = m[m["regime"] == "급락일"]

ax.scatter(
    crash["date"],
    crash["market_return"] * 100,
    color="#C44E52",
    s=16,
    label="급락일"
)

ax.axhline(
    summary["threshold_pct"],
    color="#C44E52",
    linestyle="--",
    label=f"하위 10% 기준: {summary['threshold_pct']:.2f}%"
)

ax.axhline(0, color="black", linewidth=0.7)
ax.set_title("시장 수익률과 급락일 구분")
ax.set_ylabel("일별 시장 수익률 (%)")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step2_market_crash_days.png",
    bbox_inches="tight"
)
plt.close(fig)

# 그림 2. 구간별 부채비율과 변동성
fig, axes = plt.subplots(
    1, 2, figsize=(13, 5), sharey=True
)

for ax, regime in zip(axes, ["보통일", "급락일"]):

    x = wide["debt_median"]
    y = wide[f"volatility_{regime}"]

    ax.scatter(
        x, y,
        color="#356C9B",
        alpha=0.8
    )

    valid = x.notna() & y.notna()

    if valid.sum() >= 2:
        slope, intercept = np.polyfit(
            x[valid], y[valid], 1
        )
        xx = np.linspace(x.min(), x.max(), 100)

        ax.plot(
            xx, slope * xx + intercept,
            color="#C44E52",
            linestyle="--"
        )

    r = x.corr(y)
    rho = x.corr(y, method="spearman")

    ax.set_title(
        f"{regime}\nPearson={r:.3f}, Spearman={rho:.3f}"
    )
    ax.set_xlabel("업종 부채비율 중앙값 (%)")
    ax.grid(alpha=0.2)

axes[0].set_ylabel("일별 수익률 변동성 (%)")

fig.tight_layout()
fig.savefig(
    OUT / "step2_regime_volatility_scatter.png",
    bbox_inches="tight"
)
plt.close(fig)

# 그림 3. 부채비율 집단별 평균 수익률
fig, ax = plt.subplots(figsize=(9, 6))

x = np.arange(3)

ax.bar(
    x - 0.18,
    group["normal_return"],
    width=0.36,
    color="#789BB8",
    label="보통일"
)

ax.bar(
    x + 0.18,
    group["crash_return"],
    width=0.36,
    color="#C97A72",
    label="급락일"
)

ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("평균 일별 수익률 (%)")
ax.set_title("부채비율 집단별 평균 수익률 비교")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step2_group_returns.png",
    bbox_inches="tight"
)
plt.close(fig)

# 그림 4. 부채비율 집단별 변동성
fig, ax = plt.subplots(figsize=(9, 6))

ax.bar(
    x - 0.18,
    group["normal_vol"],
    width=0.36,
    color="#789BB8",
    label="보통일"
)

ax.bar(
    x + 0.18,
    group["crash_vol"],
    width=0.36,
    color="#C97A72",
    label="급락일"
)

ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.set_ylabel("일별 수익률 변동성 (%)")
ax.set_title("부채비율 집단별 변동성 비교")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step2_group_volatility.png",
    bbox_inches="tight"
)
plt.close(fig)

# 그림 5. 민감도 분석
fig, ax = plt.subplots(figsize=(11, 6))

pos = np.arange(len(sensitivity))

ax.barh(
    pos - 0.18,
    sensitivity["normal_vol_pearson"],
    height=0.35,
    color="#789BB8",
    label="보통일"
)

ax.barh(
    pos + 0.18,
    sensitivity["crash_vol_pearson"],
    height=0.35,
    color="#C97A72",
    label="급락일"
)

ax.set_yticks(pos)
ax.set_yticklabels(sensitivity["definition"])
ax.invert_yaxis()
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlim(-1, 1)
ax.set_xlabel("부채비율과 변동성의 Pearson 상관계수")
ax.set_title("급락일 및 수익률 정의에 따른 민감도 분석")
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step2_sensitivity.png",
    bbox_inches="tight"
)
plt.close(fig)

print("\n===== 분석 완료 =====")
print("저장 위치:", OUT)

for p in sorted(OUT.glob("step2_*")):
    print(p.name)

