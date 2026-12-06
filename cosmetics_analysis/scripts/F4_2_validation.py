
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import (
    pearsonr, spearmanr, ttest_ind,
    ttest_rel, wilcoxon, mannwhitneyu, t
)

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
R = ROOT / "results"

rng = np.random.default_rng(42)
B = 10000

panel = pd.read_parquet(DATA / "F4_2_regime_panel.parquet")
wide = pd.read_csv(
    R / "F4_2_paired_stock_changes.csv",
    dtype={"code": str}
)
market = pd.read_csv(R / "F4_2_market_regimes.csv")
control = pd.read_csv(
    R / "F4_1_regression_panel.csv",
    dtype={"code": str}
)

for df in [panel, wide, control]:
    df["code"] = df["code"].astype(str).str.zfill(6)

panel["date"] = pd.to_datetime(panel["date"])
market["date"] = pd.to_datetime(market["date"])

def save(df, name):
    df.to_csv(
        R / f"F4_2_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

def show(title, df):
    print("\n=====", title, "=====")
    print(df.round(4).to_string(index=False))

def gap_ci(h, l):
    h = np.asarray(h)
    l = np.asarray(l)

    hb = rng.choice(h, (B, len(h)), replace=True).mean(axis=1)
    lb = rng.choice(l, (B, len(l)), replace=True).mean(axis=1)

    return np.quantile(hb-lb, [.025, .975])

# ==========================================
# 1. 고부채 / 저부채 차이 검정
# ==========================================

metrics = [
    "volatility_normal",
    "volatility_crash",
    "volatility_change",
    "volatility_ratio",
    "mean_return_normal",
    "mean_return_crash",
    "return_change",
    "downside_rms_normal",
    "downside_rms_crash",
    "downside_change",
    "abs_return_change",
    "mean_abnormal_return_crash"
]

rows = []

for metric in metrics:

    h = wide.loc[
        wide.debt_group == "high_debt", metric
    ].dropna().to_numpy()

    l = wide.loc[
        wide.debt_group == "low_debt", metric
    ].dropna().to_numpy()

    ci = gap_ci(h, l)

    rows.append({
        "metric": metric,
        "high_n": len(h),
        "low_n": len(l),
        "high_mean": h.mean(),
        "low_mean": l.mean(),
        "mean_gap": h.mean()-l.mean(),
        "welch_p": ttest_ind(
            h, l, equal_var=False
        ).pvalue,
        "mannwhitney_p": mannwhitneyu(
            h, l, alternative="two-sided"
        ).pvalue,
        "ci_lower": ci[0],
        "ci_upper": ci[1]
    })

tests = pd.DataFrame(rows)

# Holm 다중검정 보정
def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(
        p[order] * (len(p)-np.arange(len(p)))
    )
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1)
    return result

tests["welch_holm_p"] = holm(tests["welch_p"])

show("고부채 저부채 집단 차이 검정", tests)
save(tests, "group_difference_tests")

# ==========================================
# 2. 동일 기업의 급락 전후 구간 차이
# ==========================================

rows = []

for group, d in [
    ("all", wide),
    ("high_debt", wide[wide.debt_group == "high_debt"]),
    ("low_debt", wide[wide.debt_group == "low_debt"])
]:

    for metric in [
        "volatility", "mean_return",
        "downside_rms", "mean_abs_return"
    ]:

        a = d[f"{metric}_crash"].to_numpy()
        b = d[f"{metric}_normal"].to_numpy()
        diff = a-b

        boot = rng.choice(
            diff, (B, len(diff)), replace=True
        ).mean(axis=1)

        ci = np.quantile(boot, [.025, .975])

        rows.append({
            "group": group,
            "metric": metric,
            "n": len(d),
            "normal_mean": b.mean(),
            "crash_mean": a.mean(),
            "mean_change": diff.mean(),
            "increased_pct": (diff > 0).mean()*100,
            "paired_t_p": ttest_rel(a, b).pvalue,
            "wilcoxon_p": (
                wilcoxon(a, b).pvalue
                if np.any(diff != 0) else 1.0
            ),
            "ci_lower": ci[0],
            "ci_upper": ci[1]
        })

paired = pd.DataFrame(rows)
paired["paired_holm_p"] = holm(paired["paired_t_p"])

show("동일 기업 구간별 변화 검정", paired)
save(paired, "paired_regime_tests")

# ==========================================
# 3. 상관계수 감소 직접 검정
# ==========================================

x = wide["debt_ratio"].to_numpy()
a = wide["volatility_crash"].to_numpy()
b = wide["volatility_normal"].to_numpy()

rows = []

for method, func in [
    ("Pearson", pearsonr),
    ("Spearman", spearmanr)
]:

    normal = func(x, b).statistic
    crash = func(x, a).statistic

    boot = []

    for _ in range(B):
        idx = rng.integers(0, len(x), len(x))
        boot.append(
            func(x[idx], a[idx]).statistic
            - func(x[idx], b[idx]).statistic
        )

    ci = np.nanquantile(boot, [.025, .975])

    rows.append({
        "method": method,
        "normal": normal,
        "crash": crash,
        "difference": crash-normal,
        "ci_lower": ci[0],
        "ci_upper": ci[1]
    })

corr_diff = pd.DataFrame(rows)

show("상관계수 변화 부트스트랩", corr_diff)
save(corr_diff, "correlation_difference")

# ==========================================
# 4. 급락 기준 민감도 분석
# ==========================================

def make_regime(q, min_crash=10, min_normal=60):

    cutoff = market["market_return"].quantile(q)

    d = panel.copy()

    d["test_regime"] = np.where(
        d["market_return"] <= cutoff,
        "crash", "normal"
    )

    s = d.groupby(
        ["code", "debt_ratio", "debt_group", "test_regime"]
    ).agg(
        days=("daily_return", "size"),
        vol=("daily_return",
             lambda v: v.std(ddof=1)*np.sqrt(252)*100),
        mean_return=("daily_return",
                     lambda v: v.mean()*100),
        downside=("daily_return",
                  lambda v: np.sqrt(
                      np.mean(np.minimum(v, 0)**2)
                  )*np.sqrt(252)*100)
    ).reset_index()

    w = s.pivot(
        index=["code", "debt_ratio", "debt_group"],
        columns="test_regime",
        values=["days", "vol", "mean_return", "downside"]
    )

    w.columns = [
        f"{a}_{b}" for a, b in w.columns
    ]

    w = w.reset_index()

    w = w.loc[
        (w.days_crash >= min_crash)
        & (w.days_normal >= min_normal)
    ].dropna()

    return w, cutoff

rows = []

for q in [.05, .075, .10, .15, .20]:

    for min_days in [5, 10, 20]:

        w, cutoff = make_regime(q, min_days)

        h = w[w.debt_group == "high_debt"]
        l = w[w.debt_group == "low_debt"]

        if len(h) < 3 or len(l) < 3:
            continue

        gap_n = h.vol_normal.mean()-l.vol_normal.mean()
        gap_c = h.vol_crash.mean()-l.vol_crash.mean()

        rows.append({
            "crash_quantile": q,
            "threshold_pct": cutoff*100,
            "market_crash_days": (
                market.market_return <= cutoff
            ).sum(),
            "min_crash_days": min_days,
            "stocks": len(w),
            "high_stocks": len(h),
            "low_stocks": len(l),
            "normal_pearson": pearsonr(
                w.debt_ratio, w.vol_normal
            ).statistic,
            "crash_pearson": pearsonr(
                w.debt_ratio, w.vol_crash
            ).statistic,
            "normal_spearman": spearmanr(
                w.debt_ratio, w.vol_normal
            ).statistic,
            "crash_spearman": spearmanr(
                w.debt_ratio, w.vol_crash
            ).statistic,
            "normal_gap": gap_n,
            "crash_gap": gap_c,
            "gap_change": gap_c-gap_n,
            "crash_return_gap":
                h.mean_return_crash.mean()
                - l.mean_return_crash.mean(),
            "crash_downside_gap":
                h.downside_crash.mean()
                - l.downside_crash.mean()
        })

sensitivity = pd.DataFrame(rows)

show("급락 기준 민감도 분석", sensitivity)
save(sensitivity, "threshold_sensitivity")

# ==========================================
# 5. 극단 종목 및 관측기간 민감도
# ==========================================

scenarios = {
    "baseline": wide,
    "exclude_olipass": wide[wide.code != "244460"],
    "exclude_organic": wide[wide.code != "900300"],
    "exclude_wonik": wide[wide.code != "032940"],
    "exclude_three": wide[
        ~wide.code.isin(["244460", "900300", "032940"])
    ],
    "exclude_debt_over_200": wide[wide.debt_ratio <= 200],
    "exclude_top_debt_5pct": wide[
        wide.debt_ratio <= wide.debt_ratio.quantile(.95)
    ],
    "minimum_crash_30": wide[wide.trading_days_crash >= 30],
    "minimum_crash_50": wide[wide.trading_days_crash >= 50],
    "minimum_total_500": wide[
        wide.trading_days_crash
        + wide.trading_days_normal >= 500
    ]
}

rows = []

for name, d in scenarios.items():

    h = d[d.debt_group == "high_debt"]
    l = d[d.debt_group == "low_debt"]

    gn = (
        h.volatility_normal.mean()
        - l.volatility_normal.mean()
    )

    gc = (
        h.volatility_crash.mean()
        - l.volatility_crash.mean()
    )

    rows.append({
        "scenario": name,
        "stocks": len(d),
        "normal_pearson": pearsonr(
            d.debt_ratio, d.volatility_normal
        ).statistic,
        "crash_pearson": pearsonr(
            d.debt_ratio, d.volatility_crash
        ).statistic,
        "normal_spearman": spearmanr(
            d.debt_ratio, d.volatility_normal
        ).statistic,
        "crash_spearman": spearmanr(
            d.debt_ratio, d.volatility_crash
        ).statistic,
        "normal_gap": gn,
        "crash_gap": gc,
        "gap_change": gc-gn,
        "crash_return_gap":
            h.mean_return_crash.mean()
            - l.mean_return_crash.mean()
    })

stock_sen = pd.DataFrame(rows)

show("극단 종목 및 거래일 민감도", stock_sen)
save(stock_sen, "stock_sensitivity")

# ==========================================
# 6. 기업 규모 및 수익성 통제 회귀
# statsmodels 없이 HC3 직접 계산
# ==========================================

reg = wide.merge(
    control[["code", "log_size", "initial_margin"]],
    on="code",
    how="inner",
    validate="one_to_one"
)

reg["log_debt"] = np.log1p(reg["debt_ratio"])

def hc3(df, target, variables, model):

    d = df[[target]+variables].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    y = d[target].to_numpy(float)
    X = np.column_stack([
        np.ones(len(d)),
        d[variables].to_numpy(float)
    ])

    inv = np.linalg.pinv(X.T @ X)
    beta = inv @ X.T @ y

    resid = y-X@beta
    leverage = np.sum((X@inv)*X, axis=1)

    adjusted = resid / np.maximum(1-leverage, 1e-10)

    meat = X.T @ (
        X * adjusted[:, None]**2
    )

    cov = inv @ meat @ inv
    se = np.sqrt(np.maximum(np.diag(cov), 0))

    dfree = len(y)-X.shape[1]
    stat = beta/se
    p = 2*t.sf(np.abs(stat), dfree)
    crit = t.ppf(.975, dfree)

    r2 = 1-np.sum(resid**2)/np.sum((y-y.mean())**2)

    return pd.DataFrame({
        "target": target,
        "model": model,
        "variable": ["constant"]+variables,
        "n": len(d),
        "coefficient": beta,
        "HC3_SE": se,
        "p_value": p,
        "ci_lower": beta-crit*se,
        "ci_upper": beta+crit*se,
        "R2": r2
    })

rows = []

for target in [
    "volatility_normal",
    "volatility_crash",
    "volatility_change",
    "return_change",
    "downside_change",
    "mean_return_crash"
]:

    for model, variables in [
        ("debt_only", ["debt_ratio"]),
        ("controlled", [
            "debt_ratio", "log_size", "initial_margin"
        ]),
        ("log_controlled", [
            "log_debt", "log_size", "initial_margin"
        ])
    ]:

        rows.append(
            hc3(reg, target, variables, model)
        )

reg_results = pd.concat(rows, ignore_index=True)

show(
    "통제 회귀분석 핵심 결과",
    reg_results.loc[
        reg_results.variable.isin(["debt_ratio", "log_debt"])
    ]
)

save(reg_results, "controlled_regression")

# ==========================================
# 7. 급락일별 집단 수익률 차이
# ==========================================

daily = panel.loc[
    panel.code.isin(wide.code)
].groupby(
    ["date", "regime", "debt_group"]
).agg(
    mean_return=("daily_return", lambda v: v.mean()*100),
    stocks=("code", "nunique")
).reset_index()

d = daily.pivot(
    index=["date", "regime"],
    columns="debt_group",
    values="mean_return"
).dropna().reset_index()

d["return_gap"] = d.high_debt-d.low_debt

rows = []

for regime, g in d.groupby("regime"):

    rows.append({
        "regime": regime,
        "days": len(g),
        "high_mean": g.high_debt.mean(),
        "low_mean": g.low_debt.mean(),
        "mean_gap": g.return_gap.mean(),
        "median_gap": g.return_gap.median(),
        "high_underperformed_days":
            (g.return_gap < 0).sum(),
        "high_underperformed_pct":
            (g.return_gap < 0).mean()*100
    })

day_summary = pd.DataFrame(rows)

show("거래일별 집단 수익률 비교", day_summary)
save(day_summary, "daily_group_summary")
save(d, "daily_group_comparison")

# 날짜 순서를 유지한 이동 블록 부트스트랩
d = d.sort_values("date").reset_index(drop=True)

values = d.return_gap.to_numpy()
is_crash = d.regime.eq("crash").to_numpy()

rows = []

for block in [5, 10, 20]:

    n = len(d)
    k = int(np.ceil(n/block))
    boot = []

    for _ in range(B):

        starts = rng.integers(0, n-block+1, k)

        idx = (
            starts[:, None]+np.arange(block)
        ).ravel()[:n]

        v = values[idx]
        c = is_crash[idx]

        if c.any() and (~c).any():
            boot.append([
                v[c].mean(),
                v[~c].mean(),
                v[c].mean()-v[~c].mean()
            ])

    ci = np.quantile(boot, [.025, .975], axis=0)

    for j, metric in enumerate([
        "crash_gap", "normal_gap", "gap_change"
    ]):

        rows.append({
            "block_days": block,
            "metric": metric,
            "ci_lower": ci[0, j],
            "ci_upper": ci[1, j]
        })

block_results = pd.DataFrame(rows)

show("일별 집단 수익률 블록 부트스트랩", block_results)
save(block_results, "daily_gap_block_bootstrap")

# ==========================================
# 8. 주요 급락일 기업별 상세 반응
# ==========================================

event = pd.read_csv(
    R / "F4_2_crash_day_comparison.csv"
)

event["date"] = pd.to_datetime(event["date"])

dates = pd.concat([
    event.nsmallest(10, "market_return_pct"),
    event.nsmallest(10, "return_gap"),
    event.nlargest(5, "return_gap")
]).drop_duplicates("date")

details = panel.loc[
    panel.date.isin(dates.date)
    & panel.code.isin(wide.code)
].copy()

details["return_pct"] = details.daily_return*100

details["market_return_pct"] = (
    details.market_return*100
)

details["abnormal_return_pct"] = (
    details.return_pct-details.market_return_pct
)

details = details[[
    "date", "code", "name", "debt_ratio",
    "debt_group", "return_pct",
    "market_return_pct", "abnormal_return_pct"
]].sort_values(["date", "return_pct"])

save(details, "major_crash_stock_details")

show(
    "주요 급락일 하락폭 상위 기업",
    details.groupby("date").head(3)
)

# ==========================================
# 9. 특이 기업별 급락일 확인
# ==========================================

case_codes = [
    "226340", "406820", "900310",
    "227610", "032940", "244460",
    "192820", "161890", "278470",
    "900300", "083660", "439090"
]

case_daily = panel.loc[
    panel.code.isin(case_codes)
    & panel.regime.eq("crash")
].copy()

case_daily["return_pct"] = case_daily.daily_return*100

case_daily["market_return_pct"] = (
    case_daily.market_return*100
)

case_daily["abnormal_return_pct"] = (
    case_daily.return_pct-case_daily.market_return_pct
)

case_daily = case_daily[[
    "date", "code", "name", "debt_ratio",
    "return_pct", "market_return_pct",
    "abnormal_return_pct"
]]

case_daily = case_daily.sort_values(
    ["code", "return_pct"]
)

worst = case_daily.groupby("code").head(3)

best = case_daily.sort_values(
    ["code", "return_pct"],
    ascending=[True, False]
).groupby("code").head(3)

show("대표 기업별 급락일 최저 수익률", worst)
show("대표 기업별 급락일 최고 수익률", best)

save(case_daily, "representative_daily_returns")
save(worst, "representative_worst_days")
save(best, "representative_best_days")

print("\n===== F4-2 추가 검증 완료 =====")

for path in sorted(R.glob("F4_2_*.csv")):
    print(
        path.name,
        f"({path.stat().st_size/1024:.2f} KB)"
    )
