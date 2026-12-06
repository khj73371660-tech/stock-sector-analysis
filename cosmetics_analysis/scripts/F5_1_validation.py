
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import (
    pearsonr, spearmanr, mannwhitneyu,
    ttest_ind, fisher_exact
)

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

rng = np.random.default_rng(42)
B = 10000

def save(df, name):
    df.to_csv(
        R / f"F5_1_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

def show(title, df):
    print("\n=====", title, "=====")
    print(df.round(4).to_string(index=False))

def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(
        np.maximum.accumulate(
            p[order] * (len(p)-np.arange(len(p)))
        ), 1
    )
    return result

panel = pd.read_parquet(
    D / "F5_1_baseline_pbr_panel.parquet"
)

price = pd.read_parquet(
    D / "cosmetics_price_history.parquet"
)

baseline = pd.read_csv(
    R / "F5_1_baseline_all.csv",
    dtype={"code": str}
)

for df in [panel, price, baseline]:
    df["code"] = df.code.astype(str).str.zfill(6)

price["date"] = pd.to_datetime(price.date)

price = price.sort_values(
    ["date", "code", "folder_date"]
).drop_duplicates(
    ["date", "code"], keep="last"
)

for col in [
    "pbr", "close", "prev_close",
    "volume", "mktcap_100mn"
]:
    price[col] = pd.to_numeric(
        price[col], errors="coerce"
    )

# ==========================================
# 1. 재무적 특성 차이 검정
# ==========================================

rows = []

for metric in [
    "roe", "operating_margin",
    "debt_ratio", "mktcap_100mn"
]:

    l = panel.loc[
        panel.pbr_group.eq("low_pbr"), metric
    ].dropna().to_numpy()

    h = panel.loc[
        panel.pbr_group.eq("normal_pbr"), metric
    ].dropna().to_numpy()

    boot = (
        rng.choice(l, (B, len(l)), replace=True).mean(axis=1)
        - rng.choice(h, (B, len(h)), replace=True).mean(axis=1)
    )

    ci = np.quantile(boot, [.025, .975])

    rows.append({
        "metric": metric,
        "low_n": len(l),
        "normal_n": len(h),
        "low_mean": l.mean(),
        "normal_mean": h.mean(),
        "mean_gap": l.mean()-h.mean(),
        "low_median": np.median(l),
        "normal_median": np.median(h),
        "median_gap": np.median(l)-np.median(h),
        "welch_p": ttest_ind(
            l, h, equal_var=False
        ).pvalue,
        "mannwhitney_p": mannwhitneyu(
            l, h, alternative="two-sided"
        ).pvalue,
        "ci_lower": ci[0],
        "ci_upper": ci[1]
    })

tests = pd.DataFrame(rows)

tests["welch_holm_p"] = holm(tests.welch_p)
tests["mannwhitney_holm_p"] = holm(
    tests.mannwhitney_p
)

show("저PBR 기업 재무적 특성 차이 검정", tests)
save(tests, "financial_group_tests")

roe = panel.loc[
    panel.roe_group.isin(["positive", "negative"])
]

cross = pd.crosstab(
    roe.pbr_group, roe.roe_group
).reindex(
    index=["low_pbr", "normal_pbr"],
    columns=["positive", "negative"],
    fill_value=0
)

odds, p = fisher_exact(cross.to_numpy())

roe_test = pd.DataFrame([{
    "odds_ratio": odds,
    "fisher_p": p
}])

show("PBR 집단과 ROE 부호 Fisher 검정", roe_test)
save(roe_test, "roe_sign_test")

# ==========================================
# 2. PBR과 재무변수의 상관관계
# ==========================================

rows = []

for metric in [
    "roe", "operating_margin",
    "debt_ratio", "mktcap_100mn"
]:

    d = panel[["pbr", metric]].dropna()

    a = pearsonr(d.pbr, d[metric])
    b = spearmanr(d.pbr, d[metric])

    rows.append({
        "metric": metric,
        "stocks": len(d),
        "pearson": a.statistic,
        "pearson_p": a.pvalue,
        "spearman": b.statistic,
        "spearman_p": b.pvalue
    })

corr = pd.DataFrame(rows)

corr["pearson_holm_p"] = holm(corr.pearson_p)
corr["spearman_holm_p"] = holm(corr.spearman_p)

show("PBR과 재무변수 상관관계", corr)
save(corr, "financial_correlations")

# ==========================================
# 3. 극단 종목 및 기준 연도 민감도
# ==========================================

scenarios = {
    "baseline": panel,
    "exclude_olipass": panel[
        panel.code.ne("244460")
    ],
    "exclude_hyundai_bioscience": panel[
        panel.code.ne("048410")
    ],
    "exclude_two_extremes": panel[
        ~panel.code.isin(["244460", "048410"])
    ],
    "exclude_pbr_over_5": panel[
        panel.pbr.le(5)
    ],
    "financial_2023_only": panel[
        panel.period.astype(str).str.startswith("2023")
    ],
    "consolidated_only": panel[
        panel.basis.astype(str).str.contains("연결")
    ]
}

rows = []

for name, d in scenarios.items():

    l = d[d.pbr_group.eq("low_pbr")]
    h = d[d.pbr_group.eq("normal_pbr")]

    for metric in [
        "roe", "operating_margin",
        "debt_ratio", "mktcap_100mn"
    ]:

        a = l[metric].dropna()
        b = h[metric].dropna()

        if len(a) < 2 or len(b) < 2:
            continue

        rows.append({
            "scenario": name,
            "metric": metric,
            "low_n": len(a),
            "normal_n": len(b),
            "mean_gap": a.mean()-b.mean(),
            "median_gap": a.median()-b.median(),
            "welch_p": ttest_ind(
                a, b, equal_var=False
            ).pvalue,
            "mannwhitney_p": mannwhitneyu(
                a, b, alternative="two-sided"
            ).pvalue
        })

sensitivity = pd.DataFrame(rows)

show("재무변수 민감도 분석", sensitivity)
save(sensitivity, "financial_sensitivity")

# ==========================================
# 4. 월별 실제 관측일 확인
# ==========================================

codes = baseline.loc[
    baseline.pbr_status.ne("preferred"), "code"
]

history = price.loc[
    price.code.isin(codes)
    & price.date.between(BASE, END)
].copy()

history["month"] = (
    history.date.dt.to_period("M").astype(str)
)

history["valid_pbr"] = (
    history.pbr.gt(0)
    & history.close.gt(0)
)

history["low_pbr"] = (
    history.valid_pbr & history.pbr.lt(1)
)

coverage = history.groupby("month").agg(
    first_date=("date", "min"),
    last_date=("date", "max"),
    observed_days=("date", "nunique"),
    observed_stocks=("code", "nunique")
).reset_index()

coverage["last_calendar_day"] = (
    coverage.last_date + pd.offsets.MonthEnd(0)
)

coverage["days_before_month_end"] = (
    coverage.last_calendar_day-coverage.last_date
).dt.days

show("월별 관측일 및 자료 범위", coverage)
save(coverage, "monthly_coverage")

# ==========================================
# 5. 동일 기업 표본의 저PBR 비중
# ==========================================

daily = history.groupby("date").agg(
    observed_stocks=("code", "nunique"),
    valid_stocks=("valid_pbr", "sum"),
    low_stocks=("low_pbr", "sum")
).reset_index()

daily["share_pct"] = (
    daily.low_stocks
    / daily.valid_stocks.replace(0, np.nan)*100
)

daily["month"] = daily.date.dt.to_period("M")

month_dates = daily.groupby("month").date.max()

snapshots = history.loc[
    history.date.isin(month_dates)
    | history.date.eq(BASE)
].copy()

valid_matrix = snapshots.pivot(
    index="code",
    columns="date",
    values="valid_pbr"
)

common_codes = valid_matrix.index[
    valid_matrix.eq(True).all(axis=1)
]

balanced = snapshots.loc[
    snapshots.code.isin(common_codes)
].groupby("date").agg(
    stocks=("code", "nunique"),
    low_stocks=("low_pbr", "sum")
).reset_index()

balanced["share_pct"] = (
    balanced.low_stocks/balanced.stocks*100
)

show("모든 월별 시점에서 유효한 동일 기업 표본", balanced)
save(balanced, "balanced_monthly_trend")

print("공통 유효 기업:", len(common_codes))

# ==========================================
# 6. 주요 구간의 저PBR 진입 및 이탈
# ==========================================

periods = [
    ("initial_to_may2024", "2024-04-16", "2024-05-31"),
    ("november2024", "2024-10-31", "2024-11-29"),
    ("recovery2025", "2025-03-31", "2025-06-30"),
    ("rise2026", "2025-12-30", "2026-06-30"),
    ("june2026", "2026-05-27", "2026-06-30"),
    ("full_period", "2024-04-16", "2026-09-02")
]

rows = []
detail_rows = []

for label, start, end in periods:

    cols = [
        "code", "name", "pbr",
        "close", "valid_pbr", "low_pbr"
    ]

    a = history.loc[
        history.date.eq(pd.Timestamp(start)), cols
    ]

    b = history.loc[
        history.date.eq(pd.Timestamp(end)), cols
    ]

    d = a.merge(
        b, on="code", how="outer",
        suffixes=("_start", "_end")
    )

    valid_start = d.valid_pbr_start.eq(True)
    valid_end = d.valid_pbr_end.eq(True)

    both = valid_start & valid_end

    d["transition"] = np.select(
        [
            ~valid_start,
            ~valid_end,
            both & d.low_pbr_start.eq(False)
                 & d.low_pbr_end.eq(True),
            both & d.low_pbr_start.eq(True)
                 & d.low_pbr_end.eq(False),
            both & d.low_pbr_start.eq(True)
                 & d.low_pbr_end.eq(True)
        ],
        [
            "invalid_start",
            "invalid_end",
            "entered_low_pbr",
            "exited_low_pbr",
            "remained_low_pbr"
        ],
        default="remained_normal_pbr"
    )

    d["period"] = label
    d["start_date"] = start
    d["end_date"] = end

    d["pbr_change"] = d.pbr_end-d.pbr_start

    d["log_pbr_change"] = np.nan
    d["log_price_change"] = np.nan
    d["log_implied_bps_change"] = np.nan

    d.loc[both, "log_pbr_change"] = np.log(
        d.loc[both, "pbr_end"]
        / d.loc[both, "pbr_start"]
    )

    d.loc[both, "log_price_change"] = np.log(
        d.loc[both, "close_end"]
        / d.loc[both, "close_start"]
    )

    d.loc[both, "log_implied_bps_change"] = (
        d.loc[both, "log_price_change"]
        - d.loc[both, "log_pbr_change"]
    )

    d["dominant_component"] = np.select(
        [
            ~both,
            d.log_price_change.abs().gt(
                d.log_implied_bps_change.abs()
            )
        ],
        ["invalid", "price"],
        default="implied_bps"
    )

    detail_rows.append(d)

    rows.append({
        "period": label,
        "start": start,
        "end": end,
        "common_valid_stocks": both.sum(),
        "low_start": (
            both & d.low_pbr_start.eq(True)
        ).sum(),
        "low_end": (
            both & d.low_pbr_end.eq(True)
        ).sum(),
        "entered": d.transition.eq(
            "entered_low_pbr"
        ).sum(),
        "exited": d.transition.eq(
            "exited_low_pbr"
        ).sum(),
        "remained_low": d.transition.eq(
            "remained_low_pbr"
        ).sum(),
        "invalid_start": (~valid_start).sum(),
        "invalid_end": (~valid_end).sum()
    })

transitions = pd.DataFrame(rows)
details = pd.concat(detail_rows, ignore_index=True)

show("주요 구간별 저PBR 진입 및 이탈", transitions)
save(transitions, "period_transitions")
save(details, "period_transition_details")

changed = details.loc[
    details.transition.isin([
        "entered_low_pbr", "exited_low_pbr"
    ])
]

show(
    "저PBR 진입 및 이탈 종목",
    changed[[
        "period", "code", "name_end",
        "pbr_start", "pbr_end",
        "transition", "log_price_change",
        "log_implied_bps_change",
        "dominant_component"
    ]]
)

save(changed, "changed_pbr_stocks")

# ==========================================
# 7. PBR 변화의 가격 및 순자산 요인 분해
# ==========================================

decomp = changed.groupby(
    ["period", "transition"]
).agg(
    stocks=("code", "nunique"),
    mean_log_pbr_change=("log_pbr_change", "mean"),
    mean_log_price_change=("log_price_change", "mean"),
    mean_log_bps_change=("log_implied_bps_change", "mean"),
    median_log_price_change=("log_price_change", "median"),
    median_log_bps_change=("log_implied_bps_change", "median"),
    price_dominant=("dominant_component",
                    lambda x: x.eq("price").sum()),
    bps_dominant=("dominant_component",
                  lambda x: x.eq("implied_bps").sum())
).reset_index()

show("PBR 변화 요인 분해", decomp)
save(decomp, "pbr_change_decomposition")

# ==========================================
# 8. 업종 수익률 상승 집중도
# ==========================================

returns = history.loc[
    history.date.gt(BASE)
    & history.close.gt(0)
    & history.prev_close.gt(0)
    & history.volume.gt(0)
].copy()

returns["daily_return"] = (
    returns.close/returns.prev_close-1
)

returns = returns.loc[
    returns.daily_return.abs().le(.30)
]

stock_returns = returns.groupby("code").agg(
    trading_days=("date", "nunique"),
    last_return_date=("date", "max"),
    cumulative_return=(
        "daily_return",
        lambda x: ((1+x).prod()-1)*100
    )
).reset_index()

stock_returns = stock_returns.loc[
    stock_returns.trading_days.ge(60)
]

stock_returns = panel[[
    "code", "name", "pbr", "pbr_group",
    "mktcap_100mn"
]].merge(
    stock_returns, on="code", how="inner"
)

stock_returns["end_return_observed"] = (
    stock_returns.last_return_date.eq(END)
)

stock_returns["cap_weight"] = (
    stock_returns.mktcap_100mn
    / stock_returns.mktcap_100mn.sum()
)

stock_returns["fixed_weight_contribution"] = (
    stock_returns.cap_weight
    * stock_returns.cumulative_return
)

stock_returns = stock_returns.sort_values(
    "fixed_weight_contribution", ascending=False
)

save(stock_returns, "return_concentration_stocks")

rows = []

for label, d in [
    ("all", stock_returns),
    ("end_observed", stock_returns[
        stock_returns.end_return_observed
    ]),
    ("exclude_top5_contributors", stock_returns.iloc[5:]),
    ("exclude_top10_contributors", stock_returns.iloc[10:])
]:

    w = d.mktcap_100mn/d.mktcap_100mn.sum()

    rows.append({
        "scenario": label,
        "stocks": len(d),
        "equal_weight_return": d.cumulative_return.mean(),
        "median_return": d.cumulative_return.median(),
        "fixed_cap_weighted_return": (
            w*d.cumulative_return
        ).sum(),
        "positive_return_pct": (
            d.cumulative_return.gt(0).mean()*100
        )
    })

concentration = pd.DataFrame(rows)

show("수익률 집중도 분석", concentration)
save(concentration, "return_concentration_summary")

show(
    "초기 시가총액 가중 수익률 기여 상위 10개",
    stock_returns.head(10)
)

# ==========================================
# 9. 대표 기업 상세 자료
# ==========================================

case_codes = [
    "900300", "900310", "014100",
    "252500", "048410", "278470",
    "244460", "002790", "082660"
]

cases = panel.loc[
    panel.code.isin(case_codes)
].merge(
    stock_returns[[
        "code", "trading_days", "cumulative_return",
        "last_return_date"
    ]],
    on="code", how="left"
)

end_pbr = history.loc[
    history.date.eq(END),
    ["code", "pbr", "close"]
].rename(columns={
    "pbr": "end_pbr",
    "close": "end_close"
})

cases = cases.merge(
    end_pbr, on="code", how="left"
)

cols = [
    "code", "name", "pbr", "end_pbr",
    "roe", "operating_margin", "debt_ratio",
    "mktcap_100mn", "cumulative_return",
    "trading_days", "last_return_date",
    "period", "basis"
]

show("대표 기업 상세 비교", cases[cols])
save(cases[cols], "representative_cases")

case_history = history.loc[
    history.code.isin(case_codes),
    ["date", "code", "name", "pbr", "close"]
].copy()

save(case_history, "representative_pbr_history")

print("\n===== F5-1 추가 검증 완료 =====")

for path in sorted(R.glob("F5_1_*.csv")):
    print(
        path.name,
        f"({path.stat().st_size/1024:.2f} KB)"
    )
