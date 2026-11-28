from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question5"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

OUT.mkdir(parents=True, exist_ok=True)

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


print("===== 1. 기준일 PBR 데이터 읽기 =====", flush=True)

base = pd.read_parquet(
    OUT / "step1_baseline_pbr_all.parquet"
)

base["code"] = normalize_code(base["code"])

base = base.rename(columns={
    "close": "start_close",
    "pbr": "start_pbr",
    "mktcap_100mn": "start_mktcap"
})

print("전체 유효 PBR 종목:", len(base))
print("저PBR 종목:", base["is_low_pbr"].sum())


print("\n===== 2. 기준일 ROE 확보 =====", flush=True)

financial_path = (
    ROOT / "analysis/financial_all.parquet"
)

import pyarrow.parquet as pq

schema = pq.ParquetFile(financial_path).schema.names

cols = ["folder_date", "code"]

for j in range(1, 5):
    cols.extend([
        f"annual_period_{j}",
        f"annual_basis_{j}",
        f"annual_estimate_{j}",
        f"annual_ROE(지배주주)_{j}"
    ])

missing = [c for c in cols if c not in schema]

if missing:
    print("확인 필요한 컬럼:", missing)
    print("실제 ROE 관련 컬럼:")
    print([c for c in schema if "ROE" in c.upper()])
    raise RuntimeError("ROE 컬럼명 확인 필요")

fin = pd.read_parquet(
    financial_path,
    columns=cols
)

fin["folder_date"] = pd.to_datetime(
    fin["folder_date"], errors="coerce"
)

fin["code"] = normalize_code(fin["code"])

fin = fin[
    (fin["folder_date"] <= BASE)
    & fin["code"].isin(base["code"])
].copy()

print("기준일까지 재무제표 행:", len(fin))

parts = []

for j in range(1, 5):

    part = fin[[
        "folder_date",
        "code",
        f"annual_period_{j}",
        f"annual_basis_{j}",
        f"annual_estimate_{j}",
        f"annual_ROE(지배주주)_{j}"
    ]].copy()

    part.columns = [
        "folder_date", "code",
        "period", "basis",
        "estimate", "roe"
    ]

    parts.append(part)

roe = pd.concat(parts, ignore_index=True)

roe["roe"] = pd.to_numeric(
    roe["roe"], errors="coerce"
)

actual = (
    roe["estimate"].astype(str)
    .str.strip()
    .str.lower()
    .isin([
        "false", "0", "0.0",
        "n", "no", "actual", "확정"
    ])
)

roe = roe[actual].copy()

period = roe["period"].astype(str).str.extract(
    r"(\d{4})[./-](\d{1,2})"
)

roe["period_date"] = (
    pd.to_datetime(
        period[0] + "-" + period[1] + "-01",
        errors="coerce"
    ) + pd.offsets.MonthEnd(0)
)

roe = roe[
    (roe["period_date"] <= BASE)
    & np.isfinite(roe["roe"])
].copy()

roe["consolidated"] = (
    roe["basis"].astype(str)
    .str.contains(
        r"연결|consolidated",
        case=False,
        regex=True,
        na=False
    )
)

roe = (
    roe.sort_values([
        "code", "period_date",
        "consolidated", "folder_date"
    ])
    .drop_duplicates("code", keep="last")
)

roe = roe.rename(columns={
    "folder_date": "roe_observed_date",
    "period": "roe_period",
    "basis": "roe_basis"
})

base = base.merge(
    roe[[
        "code", "roe", "roe_period",
        "roe_basis", "roe_observed_date"
    ]],
    on="code",
    how="left",
    validate="one_to_one"
)

base["roe_group"] = np.select(
    [
        base["roe"] > 0,
        base["roe"] < 0,
        base["roe"] == 0
    ],
    [
        "ROE 양수",
        "ROE 음수",
        "ROE 0"
    ],
    default="ROE 누락"
)

low = base[base["is_low_pbr"]].copy()

print("전체 ROE 확보:", base["roe"].notna().sum())

print("\n저PBR 종목 ROE 분류:")
print(low["roe_group"].value_counts())

print("\n저PBR 종목 ROE 대상 기간:")
print(low["roe_period"].value_counts(dropna=False))

save_csv(base, "step2_baseline_pbr_roe.csv")


print("\n===== 3. 이후 주가 데이터 읽기 =====", flush=True)

price = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "folder_date", "code",
        "close", "prev_close", "volume", "pbr"
    ]
)

price["date"] = pd.to_datetime(
    price["date"], errors="coerce"
)

price["folder_date"] = pd.to_datetime(
    price["folder_date"], errors="coerce"
)

price["code"] = normalize_code(price["code"])

for c in ["close", "prev_close", "volume", "pbr"]:
    price[c] = pd.to_numeric(
        price[c], errors="coerce"
    )

price = price[
    (price["date"] >= BASE)
    & (price["date"] <= END)
    & (price["folder_date"] <= END)
    & price["code"].isin(base["code"])
].copy()

price = (
    price.sort_values([
        "date", "code", "folder_date"
    ])
    .drop_duplicates(
        ["date", "code"], keep="first"
    )
)

# 종료일 관측 여부와 마지막 관측일 확인
end_price = price[
    price["date"] == END
][["code", "close", "pbr"]].rename(columns={
    "close": "end_close",
    "pbr": "end_pbr"
})

last = (
    price.sort_values(["code", "date"])
    .drop_duplicates("code", keep="last")
    [["code", "date"]]
    .rename(columns={
        "date": "last_observed_date"
    })
)

base = base.merge(
    end_price, on="code", how="left"
)

base = base.merge(
    last, on="code", how="left"
)

base["end_observed"] = (
    base["last_observed_date"] == END
)

base["end_price_valid"] = (
    np.isfinite(base["end_close"])
    & (base["end_close"] > 0)
)

print(
    "종료일 관측 종목:",
    base["end_observed"].sum()
)

print(
    "종료일 미관측 종목:",
    (~base["end_observed"]).sum()
)

print("\n저PBR 종목 종료일 관측 여부:")

print(pd.crosstab(
    base.loc[base["is_low_pbr"], "roe_group"],
    base.loc[base["is_low_pbr"], "end_observed"]
))

price = price[price["date"] > BASE].copy()

price["daily_return"] = (
    price["close"] / price["prev_close"] - 1
)

valid = price[
    (price["close"] > 0)
    & (price["prev_close"] > 0)
    & (price["volume"] > 0)
    & np.isfinite(price["daily_return"])
].copy()

print("\n===== 4. 수익률 계산 =====")

print("유효 일별 수익률 행:", len(valid))

print(
    "수익률 절댓값 30.01% 초과:",
    (valid["daily_return"].abs() > 0.3001).sum()
)


def calculate_returns(data, cutoff):

    d = data.copy()

    if cutoff is not None:
        d = d[
            d["daily_return"].abs() <= cutoff
        ].copy()

    d["gross_return"] = 1 + d["daily_return"]

    result = (
        d.groupby("code")
        .agg(
            n_days=("daily_return", "size"),
            cumulative_return=("gross_return", "prod")
        )
        .reset_index()
    )

    result["cumulative_return"] = (
        result["cumulative_return"] - 1
    ) * 100

    return result


returns = calculate_returns(valid, 0.3001)

result = base.merge(
    returns, on="code", how="left"
)

result["endpoint_return"] = (
    result["end_close"]
    / result["start_close"] - 1
) * 100

result["analysis_eligible"] = (
    result["end_observed"]
    & result["end_price_valid"]
    & (result["n_days"] >= 60)
    & np.isfinite(result["cumulative_return"])
    & result["roe_group"].isin([
        "ROE 양수", "ROE 음수"
    ])
)

save_csv(result, "step2_stock_returns_all.csv")

result.to_parquet(
    OUT / "step2_stock_returns_all.parquet",
    index=False
)

low_all = result[result["is_low_pbr"]].copy()

main = low_all[
    low_all["analysis_eligible"]
].copy()

print("최초 저PBR 종목:", len(low_all))
print("ROE 누락:", low_all["roe"].isna().sum())
print("ROE 0:", (low_all["roe"] == 0).sum())
print("종료일 미관측:", (~low_all["end_observed"]).sum())

print(
    "유효 거래일 60일 미만 또는 없음:",
    (low_all["n_days"].fillna(0) < 60).sum()
)

print("최종 분석 종목:", len(main))
print("최종 분석 업종:", main["sector"].nunique())

print("\n최종 ROE 집단별 종목 수:")
print(main["roe_group"].value_counts())

save_csv(main, "step2_low_pbr_roe_returns.csv")


def group_summary(df, metric="cumulative_return"):

    d = df.copy()

    d["positive_return"] = d[metric] > 0
    d["negative_return"] = d[metric] < 0

    s = (
        d.groupby("roe_group")
        .agg(
            n_stocks=("code", "nunique"),
            roe_median=("roe", "median"),
            pbr_median=("start_pbr", "median"),
            mean_return=(metric, "mean"),
            median_return=(metric, "median"),
            std_return=(metric, "std"),
            q1_return=(
                metric, lambda x: x.quantile(0.25)
            ),
            q3_return=(
                metric, lambda x: x.quantile(0.75)
            ),
            positive_pct=("positive_return", "mean"),
            negative_pct=("negative_return", "mean")
        )
        .reset_index()
    )

    s["positive_pct"] *= 100
    s["negative_pct"] *= 100

    return s


print("\n===== 5. ROE 집단별 수익률 비교 =====")

summary = group_summary(main)

print(summary.round(4).to_string(index=False))

save_csv(summary, "step2_roe_group_summary.csv")


def compare_groups(df, metric="cumulative_return"):

    pos = df.loc[
        df["roe_group"] == "ROE 양수", metric
    ].dropna()

    neg = df.loc[
        df["roe_group"] == "ROE 음수", metric
    ].dropna()

    return {
        "n_positive_roe": len(pos),
        "n_negative_roe": len(neg),
        "positive_mean": pos.mean(),
        "negative_mean": neg.mean(),
        "mean_gap": pos.mean() - neg.mean(),
        "positive_median": pos.median(),
        "negative_median": neg.median(),
        "median_gap": pos.median() - neg.median(),
        "positive_win_pct": (pos > 0).mean() * 100,
        "negative_win_pct": (neg > 0).mean() * 100,
        "win_gap": (
            (pos > 0).mean() - (neg > 0).mean()
        ) * 100
    }


comparison = compare_groups(main)

print("\nROE 양수 - 음수 집단 차이:")

for key, value in comparison.items():
    print(key, ":", round(value, 4))

save_csv(
    pd.DataFrame([comparison]),
    "step2_roe_group_comparison.csv"
)


print("\n===== 6. 동일 업종 내 ROE 집단 비교 =====")

sector_rows = []

for sector, group in main.groupby("sector"):

    c = compare_groups(group)

    if (
        c["n_positive_roe"] >= 5
        and c["n_negative_roe"] >= 5
    ):
        c["sector"] = sector
        sector_rows.append(c)

sector = pd.DataFrame(sector_rows)

if not sector.empty:

    sector = sector.sort_values(
        "median_gap", ascending=False
    )

    print("비교 가능 업종:", len(sector))

    print(
        "ROE 양수 집단 중앙값 우세 업종:",
        (sector["median_gap"] > 0).sum()
    )

    print(
        "ROE 음수 집단 중앙값 우세 업종:",
        (sector["median_gap"] < 0).sum()
    )

    print(
        "중앙값 차이 동일 업종:",
        (sector["median_gap"] == 0).sum()
    )

    print(
        "업종별 중앙값 차이의 중앙값:",
        round(sector["median_gap"].median(), 4)
    )

    print(
        sector[[
            "sector",
            "n_positive_roe",
            "n_negative_roe",
            "positive_median",
            "negative_median",
            "median_gap"
        ]].round(4).to_string(index=False)
    )

save_csv(sector, "step2_within_sector_comparison.csv")


print("\n===== 7. PBR 1 이상 종목과 비교 =====")

benchmark = result[
    result["analysis_eligible"]
].copy()

benchmark["pbr_group"] = np.where(
    benchmark["is_low_pbr"],
    "PBR 1 미만",
    "PBR 1 이상"
)

benchmark_rows = []

for label, group in benchmark.groupby("pbr_group"):

    s = group_summary(group)
    s["pbr_group"] = label

    benchmark_rows.append(s)

benchmark_summary = pd.concat(
    benchmark_rows, ignore_index=True
)

print(
    benchmark_summary.round(4).to_string(index=False)
)

save_csv(
    benchmark_summary,
    "step2_pbr_roe_benchmark.csv"
)


print("\n===== 8. 종료일 미관측 및 표본 탈락 비교 =====")

attrition = (
    low_all.groupby("roe_group")
    .agg(
        initial_stocks=("code", "nunique"),
        end_observed=("end_observed", "sum"),
        final_eligible=("analysis_eligible", "sum")
    )
    .reset_index()
)

attrition["end_missing_pct"] = (
    1 - attrition["end_observed"]
    / attrition["initial_stocks"]
) * 100

print(attrition.round(4).to_string(index=False))

save_csv(attrition, "step2_attrition_summary.csv")


print("\n===== 9. 민감도 분석 =====")

settings = [
    (
        "기본 분석",
        main,
        "cumulative_return"
    ),
    (
        "PBR 0.7 미만",
        main[main["start_pbr"] < 0.7],
        "cumulative_return"
    ),
    (
        "금융업종 제외",
        main[~main["is_financial"]],
        "cumulative_return"
    ),
    (
        "우선주 후보 제외",
        main[~main["is_preferred_candidate"]],
        "cumulative_return"
    ),
    (
        "최소 250거래일",
        main[main["n_days"] >= 250],
        "cumulative_return"
    ),
    (
        "최소 500거래일",
        main[main["n_days"] >= 500],
        "cumulative_return"
    ),
    (
        "시작·종료 주가 수익률",
        main,
        "endpoint_return"
    )
]

sensitivity_rows = []

for label, df, metric in settings:

    c = compare_groups(df, metric)
    c["definition"] = label
    sensitivity_rows.append(c)

# 동일 종목 표본에서 수익률 필터만 변경
for label, cutoff in [
    ("수익률 절댓값 50% 제한", 0.5),
    ("수익률 제한 없음", None)
]:

    alternative = calculate_returns(
        valid[valid["code"].isin(main["code"])],
        cutoff
    )

    d = (
        main.drop(columns=[
            "n_days", "cumulative_return"
        ])
        .merge(
            alternative,
            on="code",
            how="inner"
        )
    )

    c = compare_groups(d)
    c["definition"] = label

    sensitivity_rows.append(c)

# 극단 누적수익률 영향 완화
winsor = main.copy()

lower = winsor["cumulative_return"].quantile(0.01)
upper = winsor["cumulative_return"].quantile(0.99)

winsor["cumulative_return"] = (
    winsor["cumulative_return"].clip(lower, upper)
)

c = compare_groups(winsor)
c["definition"] = "누적수익률 상하위 1% 윈저화"
sensitivity_rows.append(c)

sensitivity = pd.DataFrame(sensitivity_rows)

print(
    sensitivity[[
        "definition",
        "n_positive_roe",
        "n_negative_roe",
        "mean_gap",
        "median_gap",
        "win_gap"
    ]].round(4).to_string(index=False)
)

save_csv(sensitivity, "step2_sensitivity.csv")


# 그림 1. ROE 집단별 누적수익률 분포
groups = ["ROE 양수", "ROE 음수"]

values = [
    main.loc[
        main["roe_group"] == g,
        "cumulative_return"
    ].dropna().values
    for g in groups
]

fig, ax = plt.subplots(figsize=(9, 6))

bp = ax.boxplot(
    values,
    tick_labels=[
        f"{g}\n(n={len(v)})"
        for g, v in zip(groups, values)
    ],
    showfliers=False,
    patch_artist=True,
    medianprops={
        "color": "#C44E52",
        "linewidth": 2
    }
)

for patch, color in zip(
    bp["boxes"], ["#5684AE", "#91B8A5"]
):
    patch.set_facecolor(color)

ax.axhline(0, color="gray", linestyle="--")
ax.set_ylabel("누적수익률 (%)")
ax.set_title("저PBR 종목의 ROE 집단별 누적수익률 분포")

ax.text(
    0.02, 0.02,
    "가독성을 위해 이상치 점만 표시하지 않음",
    transform=ax.transAxes,
    fontsize=9
)

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step2_roe_return_boxplot.png",
    bbox_inches="tight"
)
plt.close(fig)


# 그림 2. 평균 및 중앙값 비교
s = summary.set_index("roe_group").reindex(groups)

x = np.arange(len(groups))

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x - 0.18,
    s["mean_return"],
    width=0.36,
    label="평균",
    color="#5684AE"
)

ax.bar(
    x + 0.18,
    s["median_return"],
    width=0.36,
    label="중앙값",
    color="#91B8A5"
)

ax.set_xticks(x)
ax.set_xticklabels(groups)
ax.axhline(0, color="gray", linewidth=0.8)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        padding=3
    )

ax.set_ylabel("누적수익률 (%)")
ax.set_title("ROE 집단별 평균 및 중앙값 수익률")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step2_roe_return_comparison.png",
    bbox_inches="tight"
)
plt.close(fig)


# 그림 3. 상승 종목 비율
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    groups,
    s["positive_pct"],
    color=["#5684AE", "#91B8A5"],
    width=0.5
)

ax.bar_label(bars, fmt="%.1f%%", padding=3)

ax.set_ylim(0, 110)
ax.set_ylabel("누적수익률 양수 종목 비율 (%)")
ax.set_title("ROE 집단별 상승 종목 비율")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step2_roe_positive_return_ratio.png",
    bbox_inches="tight"
)
plt.close(fig)


# 그림 4. 동일 업종 내 비교
if not sector.empty:

    d = sector.sort_values("median_gap")

    fig, ax = plt.subplots(
        figsize=(10, max(5, len(d) * 0.34))
    )

    colors = np.where(
        d["median_gap"] >= 0,
        "#5684AE",
        "#C44E52"
    )

    ax.barh(
        d["sector"],
        d["median_gap"],
        color=colors
    )

    ax.axvline(0, color="gray", linewidth=1)

    ax.set_xlabel(
        "ROE 양수 - 음수 집단 중앙값 수익률 차이 (%p)"
    )

    ax.set_title("동일 업종 내 ROE 집단별 수익률 차이")
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        OUT / "step2_within_sector_comparison.png",
        bbox_inches="tight"
    )
    plt.close(fig)


# 그림 5. 민감도 분석
d = sensitivity.copy()

fig, ax = plt.subplots(figsize=(11, 7))

y = np.arange(len(d))

ax.scatter(
    d["mean_gap"],
    y - 0.12,
    label="평균 수익률 차이",
    color="#5684AE",
    s=50
)

ax.scatter(
    d["median_gap"],
    y + 0.12,
    label="중앙값 수익률 차이",
    color="#C44E52",
    s=50
)

ax.set_yticks(y)
ax.set_yticklabels(d["definition"])
ax.invert_yaxis()

ax.axvline(0, color="gray", linestyle="--")

ax.set_xlabel("ROE 양수 - 음수 수익률 차이 (%p)")
ax.set_title("ROE 집단별 수익률 차이의 민감도 분석")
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

