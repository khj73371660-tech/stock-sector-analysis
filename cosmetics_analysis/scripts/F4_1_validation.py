
from pathlib import Path
import numpy as np
import pandas as pd

from scipy.stats import (
    pearsonr, spearmanr, ttest_ind,
    mannwhitneyu, kruskal, fisher_exact,
    rankdata, t
)

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

sample = pd.read_parquet(
    DATA / "F4_1_analysis_panel.parquet"
)

returns = pd.read_parquet(
    DATA / "F4_1_daily_returns.parquet"
)

price = pd.read_parquet(
    DATA / "cosmetics_price_history.parquet"
)

for df in [sample, returns, price]:
    df["code"] = df["code"].astype(str).str.zfill(6)

rng = np.random.default_rng(42)

X = "debt_ratio"
Y = "annualized_volatility"

def save(df, name):
    df.to_csv(
        RESULTS / f"F4_1_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

def show(title, df):
    print(f"\n===== {title} =====")
    print(df.round(4).to_string(index=False))

def summarize(df, label, fixed_cut=None):

    df = df.dropna(subset=[X, Y]).copy()

    if len(df) < 5:
        return {"scenario": label, "n": len(df)}

    cut = df[X].median() if fixed_cut is None else fixed_cut

    high = df.loc[df[X] >= cut, Y]
    low = df.loc[df[X] < cut, Y]

    p = pearsonr(df[X], df[Y])
    s = spearmanr(df[X], df[Y])

    return {
        "scenario": label,
        "n": len(df),
        "debt_cut": cut,
        "pearson": p.statistic,
        "pearson_p": p.pvalue,
        "spearman": s.statistic,
        "spearman_p": s.pvalue,
        "high_n": len(high),
        "low_n": len(low),
        "high_mean_vol": high.mean(),
        "low_mean_vol": low.mean(),
        "mean_gap": high.mean() - low.mean(),
        "median_gap": high.median() - low.median()
    }

# ==========================================
# 1. 고부채 / 저부채 집단 차이 검정
# ==========================================

high = sample.loc[
    sample["debt_group"] == "high_debt", Y
].to_numpy()

low = sample.loc[
    sample["debt_group"] == "low_debt", Y
].to_numpy()

welch = ttest_ind(high, low, equal_var=False)

mw = mannwhitneyu(
    high, low, alternative="two-sided"
)

pooled_sd = np.sqrt(
    (
        (len(high)-1)*high.var(ddof=1)
        + (len(low)-1)*low.var(ddof=1)
    ) / (len(high)+len(low)-2)
)

cohen_d = (high.mean()-low.mean()) / pooled_sd

hedges_g = cohen_d * (
    1 - 3 / (4*(len(high)+len(low))-9)
)

B = 10000

boot_high = rng.choice(
    high, size=(B, len(high)), replace=True
)

boot_low = rng.choice(
    low, size=(B, len(low)), replace=True
)

boot_gap = (
    boot_high.mean(axis=1)
    - boot_low.mean(axis=1)
)

ci = np.quantile(boot_gap, [0.025, 0.975])

tests = pd.DataFrame([{
    "high_n": len(high),
    "low_n": len(low),
    "mean_gap": high.mean()-low.mean(),
    "median_gap": np.median(high)-np.median(low),
    "welch_t": welch.statistic,
    "welch_p": welch.pvalue,
    "mann_whitney_u": mw.statistic,
    "mann_whitney_p": mw.pvalue,
    "cohen_d": cohen_d,
    "hedges_g": hedges_g,
    "bootstrap_ci_lower": ci[0],
    "bootstrap_ci_upper": ci[1]
}])

show("고부채 / 저부채 집단 차이 검정", tests)
save(tests, "group_tests")

# ==========================================
# 2. 상관계수 부트스트랩 신뢰구간
# ==========================================

x = sample[X].to_numpy()
y = sample[Y].to_numpy()

boot_p = []
boot_s = []

for _ in range(B):

    idx = rng.integers(0, len(sample), len(sample))

    bx = x[idx]
    by = y[idx]

    if np.std(bx) == 0 or np.std(by) == 0:
        continue

    boot_p.append(
        np.corrcoef(bx, by)[0, 1]
    )

    boot_s.append(
        np.corrcoef(
            rankdata(bx), rankdata(by)
        )[0, 1]
    )

corr_ci = pd.DataFrame([
    {
        "method": "Pearson",
        "correlation": pearsonr(x, y).statistic,
        "ci_lower": np.quantile(boot_p, .025),
        "ci_upper": np.quantile(boot_p, .975)
    },
    {
        "method": "Spearman",
        "correlation": spearmanr(x, y).statistic,
        "ci_lower": np.quantile(boot_s, .025),
        "ci_upper": np.quantile(boot_s, .975)
    }
])

show("상관계수 95% 신뢰구간", corr_ci)
save(corr_ci, "correlation_bootstrap")

# ==========================================
# 3. 극단값 및 거래일 민감도 분석
# ==========================================

cut = sample[X].median()

scenarios = [
    summarize(sample, "baseline", cut)
]

for days in [100, 200, 300, 400, 500, 530]:

    sub = sample.loc[
        sample["trading_days"] >= days
    ]

    scenarios.append(
        summarize(sub, f"min_days_{days}", cut)
    )

for k in [1, 2, 3, 5]:

    sub = sample.drop(
        sample.nlargest(k, X).index
    )

    scenarios.append(
        summarize(sub, f"exclude_top_debt_{k}", cut)
    )

    sub = sample.drop(
        sample.nlargest(k, Y).index
    )

    scenarios.append(
        summarize(sub, f"exclude_top_vol_{k}", cut)
    )

for name, codes in {
    "exclude_olipass": ["244460"],
    "exclude_cosnine": ["082660"],
    "exclude_organic": ["900300"],
    "exclude_cosmax": ["192820"],
    "exclude_short_history": ["244460", "082660"],
    "exclude_three_extremes": [
        "244460", "082660", "900300"
    ]
}.items():

    sub = sample.loc[
        ~sample["code"].isin(codes)
    ]

    scenarios.append(
        summarize(sub, name, cut)
    )

for q in [.01, .05]:

    sub = sample.copy()

    for col in [X, Y]:

        sub[col] = sub[col].clip(
            sub[col].quantile(q),
            sub[col].quantile(1-q)
        )

    scenarios.append(
        summarize(sub, f"winsor_{q}", cut)
    )

sensitivity = pd.DataFrame(scenarios)

show("민감도 분석", sensitivity)
save(sensitivity, "sensitivity")

# ==========================================
# 4. 종목 하나씩 제외
# ==========================================

loo = []

for idx, row in sample.iterrows():

    result = summarize(
        sample.drop(index=idx),
        row["name"],
        cut
    )

    result["code"] = row["code"]

    loo.append(result)

loo = pd.DataFrame(loo)

show(
    "종목 제외 시 Pearson 최저 5개",
    loo.nsmallest(5, "pearson")
)

show(
    "종목 제외 시 Spearman 최저 5개",
    loo.nsmallest(5, "spearman")
)

print("\nPearson 범위:",
      loo["pearson"].min(),
      loo["pearson"].max())

print("Spearman 범위:",
      loo["spearman"].min(),
      loo["spearman"].max())

print("평균 변동성 차이 범위:",
      loo["mean_gap"].min(),
      loo["mean_gap"].max())

save(loo, "leave_one_out")

# ==========================================
# 5. 부채비율 4분위 집단 비교
# ==========================================

sample["debt_quartile"] = pd.qcut(
    sample[X],
    4,
    labels=["Q1", "Q2", "Q3", "Q4"]
)

quartile = sample.groupby(
    "debt_quartile",
    observed=True
).agg(
    stocks=("code", "size"),
    min_debt=(X, "min"),
    max_debt=(X, "max"),
    mean_debt=(X, "mean"),
    mean_volatility=(Y, "mean"),
    median_volatility=(Y, "median"),
    mean_return=("cumulative_return", "mean")
).reset_index()

kw = kruskal(*[
    g[Y].to_numpy()
    for _, g in sample.groupby(
        "debt_quartile", observed=True
    )
])

show("부채비율 4분위 비교", quartile)

print("Kruskal-Wallis 통계량:", kw.statistic)
print("p-value:", kw.pvalue)

save(quartile, "debt_quartiles")

save(pd.DataFrame([{
    "statistic": kw.statistic,
    "p_value": kw.pvalue
}]), "quartile_test")

# ==========================================
# 6. 절대적인 부채비율 기준 비교
# ==========================================

thresholds = []

for threshold in [30, 50, 100, 150, 200]:

    thresholds.append(
        summarize(
            sample,
            f"debt_{threshold}",
            threshold
        )
    )

thresholds = pd.DataFrame(thresholds)

show("부채비율 기준 변경", thresholds)
save(thresholds, "debt_thresholds")

# ==========================================
# 7. 4분면 관계 검정
# ==========================================

cross = pd.crosstab(
    sample["debt_group"],
    sample["volatility_group"]
)

print("\n===== 4분면 교차표 =====")
print(cross)

odds, fisher_p = fisher_exact(
    cross.to_numpy()
)

print("Odds ratio:", odds)
print("Fisher exact p-value:", fisher_p)

save(pd.DataFrame([{
    "odds_ratio": odds,
    "p_value": fisher_p
}]), "quadrant_test")

# ==========================================
# 8. 공통 관측일 비교
# ==========================================

eligible = sample.loc[
    sample["trading_days"] >= 500
].copy()

wide = returns.loc[
    returns["code"].isin(eligible["code"])
].pivot_table(
    index="date",
    columns="code",
    values="daily_return",
    aggfunc="last"
)

common = wide.dropna()

print("\n===== 공통 거래일 분석 =====")
print("대상 종목:", len(eligible))
print("공통 거래일:", len(common))

if len(common) >= 60:

    common_vol = (
        common.std(ddof=1)
        * np.sqrt(252)
        * 100
    ).rename(Y).reset_index()

    common_panel = eligible.drop(
        columns=[Y]
    ).merge(
        common_vol,
        on="code",
        how="inner"
    )

    common_result = pd.DataFrame([
        summarize(
            common_panel,
            "common_trading_days",
            cut
        )
    ])

    common_result["common_days"] = len(common)

    show("공통 거래일 기준 결과", common_result)

    save(common_result, "common_days_summary")
    save(common_panel, "common_days_panel")

# ==========================================
# 9. 변동성 측정 방식 변경
# ==========================================

alt = returns.groupby("code").agg(
    mean_abs_return=(
        "daily_return",
        lambda v: v.abs().mean()*100
    ),
    downside_rms=(
        "daily_return",
        lambda v: np.sqrt(
            np.mean(np.minimum(v, 0)**2)
        )*np.sqrt(252)*100
    ),
    upside_rms=(
        "daily_return",
        lambda v: np.sqrt(
            np.mean(np.maximum(v, 0)**2)
        )*np.sqrt(252)*100
    ),
    downside_frequency=(
        "daily_return",
        lambda v: (v < 0).mean()*100
    )
).reset_index()

alt_panel = sample.drop(
    columns=["mean_abs_return"],
    errors="ignore"
).merge(
    alt, on="code", how="inner"
)

alt_results = []

for metric in [
    "mean_abs_return",
    "downside_rms",
    "upside_rms",
    "downside_frequency"
]:

    p = pearsonr(alt_panel[X], alt_panel[metric])
    s = spearmanr(alt_panel[X], alt_panel[metric])

    h = alt_panel.loc[
        alt_panel["debt_group"] == "high_debt",
        metric
    ]

    l = alt_panel.loc[
        alt_panel["debt_group"] == "low_debt",
        metric
    ]

    alt_results.append({
        "metric": metric,
        "pearson": p.statistic,
        "pearson_p": p.pvalue,
        "spearman": s.statistic,
        "spearman_p": s.pvalue,
        "high_mean": h.mean(),
        "low_mean": l.mean(),
        "mean_gap": h.mean()-l.mean()
    })

alt_results = pd.DataFrame(alt_results)

show("변동성 측정 방식 변경", alt_results)

save(alt_results, "alternative_volatility")
save(alt_panel, "alternative_volatility_panel")

# ==========================================
# 10. 초기 기업 규모 및 수익성 통제
# ==========================================

price["date"] = pd.to_datetime(price["date"])

baseline_cap = price.loc[
    price["date"] == pd.Timestamp("2024-04-16"),
    ["code", "mktcap_100mn"]
].drop_duplicates("code")

baseline_cap["mktcap_100mn"] = pd.to_numeric(
    baseline_cap["mktcap_100mn"],
    errors="coerce"
)

reg = sample.merge(
    baseline_cap, on="code", how="left"
)

reg["log_size"] = np.log(
    reg["mktcap_100mn"].where(
        reg["mktcap_100mn"] > 0
    )
)

reg["log_debt"] = np.log1p(reg[X])

# 초기 부채비율과 동일한 재무제표에서
# 영업이익률을 추출한다.

financial = pd.read_parquet(
    DATA / "cosmetics_financial.parquet"
)

financial["code"] = (
    financial["code"].astype(str).str.zfill(6)
)

financial["folder_date"] = pd.to_datetime(
    financial["folder_date"]
)

margins = []

for _, row in sample.iterrows():

    slot = int(row["slot"])

    col = f"annual_영업이익률_{slot}"

    match = financial.loc[
        (financial["code"] == row["code"])
        & (
            financial["folder_date"]
            == pd.Timestamp(row["financial_date"])
        )
    ]

    if col not in match.columns or match.empty:
        value = np.nan
    else:
        value = pd.to_numeric(
            match[col].astype(str)
            .str.replace(",", "")
            .str.replace("%", ""),
            errors="coerce"
        ).iloc[0]

    margins.append({
        "code": row["code"],
        "initial_margin": value
    })

reg = reg.merge(
    pd.DataFrame(margins),
    on="code",
    how="left"
)

# statsmodels 없이 OLS 및 HC3 강건 표준오차 계산

def ols_hc3(df, variables, label):

    d = df.dropna(
        subset=[Y] + variables
    ).copy()

    n = len(d)

    A = np.column_stack([
        np.ones(n),
        d[variables].to_numpy(dtype=float)
    ])

    b = d[Y].to_numpy(dtype=float)

    k = A.shape[1]

    if n <= k or np.linalg.matrix_rank(A) < k:
        return []

    inv = np.linalg.inv(A.T @ A)

    beta = inv @ A.T @ b

    residual = b - A @ beta

    leverage = np.sum((A @ inv)*A, axis=1)

    weights = (
        residual / np.maximum(1-leverage, 1e-10)
    )**2

    cov = inv @ (
        A.T @ (weights[:, None]*A)
    ) @ inv

    se = np.sqrt(np.diag(cov))

    stat = beta/se

    p = 2*t.sf(np.abs(stat), n-k)

    critical = t.ppf(.975, n-k)

    r2 = 1 - (
        np.sum(residual**2)
        / np.sum((b-b.mean())**2)
    )

    result = []

    for j, variable in enumerate(
        ["constant"] + variables
    ):

        result.append({
            "model": label,
            "variable": variable,
            "n": n,
            "coefficient": beta[j],
            "HC3_SE": se[j],
            "t_stat": stat[j],
            "p_value": p[j],
            "ci_lower": beta[j]-critical*se[j],
            "ci_upper": beta[j]+critical*se[j],
            "R2": r2
        })

    return result

reg_results = []

models = [
    ("M1_debt_only", [X]),
    ("M2_debt_size", [X, "log_size"]),
    ("M3_debt_margin", [X, "initial_margin"]),
    (
        "M4_debt_size_margin",
        [X, "log_size", "initial_margin"]
    ),
    (
        "M5_log_debt_size_margin",
        ["log_debt", "log_size", "initial_margin"]
    )
]

for label, variables in models:

    reg_results.extend(
        ols_hc3(reg, variables, label)
    )

# 동일 표본으로 통제 전후 비교

complete = reg.dropna(
    subset=[Y, X, "log_size", "initial_margin"]
)

for label, variables in models:

    reg_results.extend(
        ols_hc3(
            complete,
            variables,
            label + "_same_sample"
        )
    )

reg_results = pd.DataFrame(reg_results)

show(
    "기업 규모 및 수익성 통제 회귀분석",
    reg_results
)

save(reg_results, "controlled_regression")
save(reg, "regression_panel")

# ==========================================
# 11. 기업별 추가 조사 대상 정리
# ==========================================

case_codes = [
    "244460",  # 올리패스
    "192820",  # 코스맥스
    "161890",  # 한국콜마
    "900300",  # 오가닉티코스메틱
    "082660",  # 코스나인
    "278470",  # 에이피알
    "226340",  # 본느
    "051900"   # LG생활건강
]

cases = reg.loc[
    reg["code"].isin(case_codes),
    [
        "code", "name", X, Y,
        "mktcap_100mn", "initial_margin",
        "trading_days", "cumulative_return",
        "quadrant"
    ]
].copy()

show("기업별 추가 조사 대상", cases)
save(cases, "representative_cases")

# ==========================================
# 12. 저장 완료
# ==========================================

print("\n===== F4-1 추가 검증 완료 =====")

for path in sorted(RESULTS.glob("F4_1_*.csv")):

    print(
        path.name,
        f"({path.stat().st_size/1024:.2f} KB)"
    )
