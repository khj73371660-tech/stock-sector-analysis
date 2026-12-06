
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"

rng = np.random.default_rng(42)
END = pd.Timestamp("2026-09-02")

def save(df, name):
    df.to_csv(
        R / f"F5_2_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

def show(title, df):
    print("\n=====", title, "=====")
    print(df.round(4).to_string(index=False))

panel = pd.read_parquet(
    D / "F5_2_analysis_panel.parquet"
)

daily = pd.read_parquet(
    D / "F5_2_daily_returns.parquet"
)

for d in [panel, daily]:
    d["code"] = d.code.astype(str).str.zfill(6)

daily["date"] = pd.to_datetime(daily.date)

# ==========================================
# 1. 통계적 차이 검정
# ==========================================

def compare(d, label):

    a = d.loc[
        d.roe_group.eq("positive"),
        "cumulative_return"
    ].dropna().to_numpy()

    b = d.loc[
        d.roe_group.eq("negative"),
        "cumulative_return"
    ].dropna().to_numpy()

    if min(len(a), len(b)) < 2:
        return None

    gap = a.mean() - b.mean()

    # 정확 순열검정: 평균 차이
    pooled = np.concatenate([a, b])
    total = pooled.sum()

    perm_gaps = []

    for idx in combinations(
        range(len(pooled)), len(a)
    ):
        s = pooled[list(idx)].sum()

        perm_gaps.append(
            s/len(a) - (total-s)/len(b)
        )

    perm_gaps = np.asarray(perm_gaps)

    perm_p = np.mean(
        np.abs(perm_gaps) >= abs(gap)-1e-10
    )

    # 집단별 기업 재표집 부트스트랩
    aa = rng.choice(
        a, size=(20000, len(a)), replace=True
    )

    bb = rng.choice(
        b, size=(20000, len(b)), replace=True
    )

    boot_mean = aa.mean(axis=1)-bb.mean(axis=1)

    boot_median = (
        np.median(aa, axis=1)
        - np.median(bb, axis=1)
    )

    ci = np.quantile(boot_mean, [.025, .975])
    ci_med = np.quantile(boot_median, [.025, .975])

    fisher = stats.fisher_exact([
        [sum(a>0), sum(a<=0)],
        [sum(b>0), sum(b<=0)]
    ])

    pooled_sd = np.sqrt(
        (
            (len(a)-1)*a.var(ddof=1)
            + (len(b)-1)*b.var(ddof=1)
        ) / (len(a)+len(b)-2)
    )

    df = len(a)+len(b)-2

    correction = 1-3/(4*df-1)

    hedges_g = (
        correction*gap/pooled_sd
        if pooled_sd > 0 else np.nan
    )

    return {
        "scenario": label,
        "positive_n": len(a),
        "negative_n": len(b),
        "positive_mean": a.mean(),
        "negative_mean": b.mean(),
        "mean_gap": gap,
        "median_gap": np.median(a)-np.median(b),
        "positive_up_pct": np.mean(a>0)*100,
        "negative_up_pct": np.mean(b>0)*100,
        "welch_p": stats.ttest_ind(
            a, b, equal_var=False
        ).pvalue,
        "mannwhitney_p": stats.mannwhitneyu(
            a, b, alternative="two-sided",
            method="exact"
        ).pvalue,
        "permutation_p": perm_p,
        "fisher_p": fisher.pvalue,
        "mean_ci_lower": ci[0],
        "mean_ci_upper": ci[1],
        "median_ci_lower": ci_med[0],
        "median_ci_upper": ci_med[1],
        "hedges_g": hedges_g
    }

# ==========================================
# 2. 특이 기업 제외 민감도
# ==========================================

scenarios = {
    "all": panel,

    "end_date_matched": panel.loc[
        panel.end_date_matched
    ],

    "exclude_wonik": panel.loc[
        panel.code.ne("032940")
    ],

    "exclude_wonik_cosnine": panel.loc[
        ~panel.code.isin(["032940", "082660"])
    ],

    "exclude_cellbio": panel.loc[
        panel.code.ne("318160")
    ],

    "exclude_kolmar_holdings": panel.loc[
        panel.code.ne("024720")
    ],

    "exclude_top2_negative": panel.loc[
        ~panel.code.isin(["032940", "318160"])
    ],

    "exclude_top3_negative": panel.loc[
        ~panel.code.isin([
            "032940", "318160", "024720"
        ])
    ],

    "exclude_top3_and_cosnine": panel.loc[
        ~panel.code.isin([
            "032940", "318160",
            "024720", "082660"
        ])
    ],

    "exclude_organic": panel.loc[
        panel.code.ne("900300")
    ],

    "exclude_chinese": panel.loc[
        ~panel.code.isin(["900300", "900310"])
    ]
}

# 기업행위 점검 자료 활용
action_path = D / "F5_1_corporate_action_panel.parquet"

if action_path.exists():

    action = pd.read_parquet(action_path)

    action["code"] = (
        action.code.astype(str).str.zfill(6)
    )

    # 기존 후보 표시 컬럼이 있을 때만 사용
    flag_cols = [
        c for c in action.columns
        if "flag" in c.lower()
        and pd.api.types.is_bool_dtype(action[c])
    ]

    print("기업행위 후보 표시 컬럼:", flag_cols)

    if flag_cols:

        flagged = action.loc[
            action[flag_cols].fillna(False).any(axis=1),
            "code"
        ].unique()

        scenarios["exclude_action_candidates"] = (
            panel.loc[~panel.code.isin(flagged)]
        )

tests = []

for label, d in scenarios.items():

    result = compare(d, label)

    if result is not None:
        tests.append(result)

tests = pd.DataFrame(tests)

show("통계적 검정 및 특이 기업 제외", tests)
save(tests, "group_tests")

# ==========================================
# 3. 한 기업씩 제외하는 분석
# ==========================================

rows = []

for row in panel.itertuples():

    d = panel.loc[panel.code.ne(row.code)]

    a = d.loc[
        d.roe_group.eq("positive"),
        "cumulative_return"
    ]

    b = d.loc[
        d.roe_group.eq("negative"),
        "cumulative_return"
    ]

    rows.append({
        "excluded_code": row.code,
        "excluded_name": row.name,
        "excluded_group": row.roe_group,
        "excluded_return": row.cumulative_return,
        "positive_mean": a.mean(),
        "negative_mean": b.mean(),
        "mean_gap": a.mean()-b.mean(),
        "median_gap": a.median()-b.median()
    })

loo = pd.DataFrame(rows)

show(
    "한 기업씩 제외한 결과",
    loo.sort_values("mean_gap", ascending=False)
)

save(loo, "leave_one_out")

# ==========================================
# 4. 동일 기업 월별 수익률 비교
# ==========================================

balanced = panel.loc[
    panel.end_date_matched
].copy()

bd = daily.loc[
    daily.code.isin(balanced.code)
].copy()

bd["month"] = bd.date.dt.to_period("M").astype(str)

monthly = bd.sort_values(
    ["code", "date"]
).groupby(
    ["code", "month"]
).tail(1).copy()

monthly = monthly[[
    "code", "name", "date", "month",
    "roe_group", "cumulative_return"
]]

monthly["previous_cumulative"] = (
    monthly.sort_values(["code", "month"])
    .groupby("code").cumulative_return.shift()
)

monthly["cumulative_change"] = (
    monthly.cumulative_return
    - monthly.previous_cumulative
)

monthly["monthly_return"] = (
    (
        (1+monthly.cumulative_return/100)
        / (1+monthly.previous_cumulative/100)
    )-1
)*100

save(monthly, "balanced_monthly_stocks")

mg = monthly.groupby(
    ["month", "roe_group"]
).agg(
    stocks=("code", "nunique"),
    mean_return=("cumulative_return", "mean"),
    median_return=("cumulative_return", "median"),
    mean_monthly_return=("monthly_return", "mean")
).reset_index()

expected = balanced.groupby(
    "roe_group"
).code.nunique()

mg["expected_stocks"] = mg.roe_group.map(expected)

mg["complete_group"] = (
    mg.stocks.eq(mg.expected_stocks)
)

show("동일 기업 월별 비교", mg)
save(mg, "balanced_monthly_groups")

wide = mg.pivot(
    index="month",
    columns="roe_group",
    values="mean_return"
).reset_index()

wide["gap"] = wide.positive-wide.negative
wide["gap_change"] = wide.gap.diff()

show("월별 수익률 격차", wide)
save(wide, "balanced_monthly_gaps")

# ==========================================
# 5. 주요 시점 수익률 기여 기업
# ==========================================

target_months = [
    "2025-04",
    "2025-06",
    "2025-09",
    "2025-10",
    "2026-01",
    "2026-06"
]

cases = monthly.loc[
    monthly.month.isin(target_months)
].copy()

cases["group_n"] = (
    cases.groupby(["month", "roe_group"])
    .code.transform("nunique")
)

cases["group_mean_contribution"] = (
    cases.cumulative_change/cases.group_n
)

cases = cases.sort_values(
    ["month", "roe_group", "cumulative_change"],
    ascending=[True, True, False]
)

show(
    "주요 시점별 종목 수익률 변화",
    cases[[
        "month", "name", "roe_group",
        "previous_cumulative",
        "cumulative_return",
        "monthly_return",
        "cumulative_change",
        "group_mean_contribution"
    ]]
)

save(cases, "major_month_contributors")

# ==========================================
# 6. ROE 및 영업이익률 변화
# ==========================================

fin = pd.read_parquet(
    D / "cosmetics_financial.parquet"
)

fin["code"] = fin.code.astype(str).str.zfill(6)
fin["date"] = pd.to_datetime(fin.date)

fin = fin.loc[
    fin.code.isin(panel.code)
    & fin.date.le(END)
].copy()

# 연간 재무제표를 긴 형태로 변환
long = []

for i in range(1, 5):

    cols = {
        f"annual_period_{i}": "period",
        f"annual_basis_{i}": "basis",
        f"annual_estimate_{i}": "is_estimate",
        f"annual_ROE(지배주주)_{i}": "roe",
        f"annual_영업이익률_{i}": "margin",
        f"annual_영업이익_{i}": "operating_profit"
    }

    if not set(cols).issubset(fin.columns):
        continue

    d = fin[["code", "date"]+list(cols)].rename(
        columns=cols
    )

    long.append(d)

if not long:
    raise ValueError("연간 재무제표 컬럼 확인 필요")

long = pd.concat(long, ignore_index=True)

long["is_estimate"] = (
    long.is_estimate.astype(str)
    .str.strip().str.lower()
)

long = long.loc[
    long.is_estimate.eq("false")
].copy()

long["period"] = (
    long.period.astype(str)
    .str.extract(r"(\d{4}\.\d{2})")[0]
)

for c in ["roe", "margin", "operating_profit"]:

    long[c] = pd.to_numeric(
        long[c].astype(str).str.replace(
            ",", "", regex=False
        ),
        errors="coerce"
    )

long = long.dropna(subset=["period"])

# 최초 분석과 동일한 회계 기준만 비교
basis = panel[["code", "basis"]].rename(
    columns={"basis": "initial_basis"}
)

long = long.merge(basis, on="code", how="inner")

long = long.loc[
    long.basis.eq(long.initial_basis)
    & long.period.le("2026.09")
].copy()

# 2023~2025년 확정 연간 재무제표
annual = long.loc[
    long.period.isin([
        "2023.12", "2024.12", "2025.12"
    ])
].sort_values("date").drop_duplicates(
    ["code", "period"], keep="last"
)

annual = annual.merge(
    panel[["code", "name", "roe_group"]],
    on="code", how="left"
)

show(
    "연도별 확정 재무실적",
    annual[[
        "code", "name", "roe_group",
        "period", "basis", "date",
        "roe", "margin", "operating_profit"
    ]].sort_values(["code", "period"])
)

save(annual, "annual_financial_history")

# 동일 회계 기준의 2025년 확정 실적
latest = annual.loc[
    annual.period.eq("2025.12")
][[
    "code", "roe", "margin",
    "operating_profit", "date"
]].rename(columns={
    "roe": "final_roe",
    "margin": "final_margin",
    "operating_profit": "final_operating_profit",
    "date": "financial_observed_date"
})

change = panel.merge(
    latest, on="code", how="left"
)

change["roe_change"] = (
    change.final_roe-change.roe
)

change["margin_change"] = (
    change.final_margin-change.operating_margin
)

change["roe_transition"] = np.select(
    [
        change.final_roe.isna(),
        change.final_roe.eq(0),
        change.roe.gt(0) & change.final_roe.gt(0),
        change.roe.gt(0) & change.final_roe.lt(0),
        change.roe.lt(0) & change.final_roe.gt(0),
        change.roe.lt(0) & change.final_roe.lt(0)
    ],
    [
        "missing", "zero",
        "positive_to_positive",
        "positive_to_negative",
        "negative_to_positive",
        "negative_to_negative"
    ],
    default="other"
)

show(
    "초기 대비 2025년 재무실적 변화",
    change[[
        "code", "name", "period",
        "roe", "final_roe", "roe_change",
        "operating_margin", "final_margin",
        "margin_change", "roe_transition",
        "cumulative_return"
    ]].sort_values(
        "cumulative_return", ascending=False
    )
)

save(change, "financial_changes")

transition = change.groupby(
    "roe_transition"
).agg(
    stocks=("code", "nunique"),
    mean_return=("cumulative_return", "mean"),
    median_return=("cumulative_return", "median"),
    mean_roe_change=("roe_change", "mean"),
    mean_margin_change=("margin_change", "mean")
).reset_index()

show("ROE 변화 유형별 수익률", transition)
save(transition, "roe_transition_summary")

# ==========================================
# 7. 초기 수익성과 수익성 변화 비교
# ==========================================

rows = []

for label, d in [
    ("all", change),
    ("end_date_matched", change.loc[
        change.end_date_matched
    ]),
    ("exclude_wonik", change.loc[
        change.code.ne("032940")
    ])
]:

    for metric in [
        "roe", "operating_margin",
        "roe_change", "margin_change"
    ]:

        x = d[[
            metric, "cumulative_return"
        ]].dropna()

        if len(x) < 4 or x[metric].nunique() < 2:
            continue

        p = stats.pearsonr(
            x[metric], x.cumulative_return
        )

        s = stats.spearmanr(
            x[metric], x.cumulative_return
        )

        rows.append({
            "scenario": label,
            "metric": metric,
            "stocks": len(x),
            "pearson": p[0],
            "pearson_p": p[1],
            "spearman": s[0],
            "spearman_p": s[1]
        })

corr = pd.DataFrame(rows)

show("초기 수익성과 수익성 변화 비교", corr)
save(corr, "financial_change_correlations")

# ==========================================
# 8. 기업별 주요 급등락 날짜
# ==========================================

target_codes = [
    "032940",  # 원익
    "318160",  # 셀바이오휴먼텍
    "024720",  # 한국콜마홀딩스
    "082660",  # 코스나인
    "226320",  # 잇츠한불
    "014100",  # 메디앙스
    "027050",  # 코리아나
    "900300",  # 오가닉티코스메틱
    "900310"   # 컬러레이
]

cases = daily.loc[
    daily.code.isin(target_codes)
].copy()

best = cases.sort_values(
    "return_pct", ascending=False
).groupby("code").head(5)

worst = cases.sort_values(
    "return_pct"
).groupby("code").head(5)

cols = [
    "code", "name", "date",
    "close", "prev_close",
    "return_pct", "cumulative_return"
]

show(
    "주요 기업 상승일 상위 5개",
    best[cols].sort_values(
        ["code", "return_pct"],
        ascending=[True, False]
    )
)

show(
    "주요 기업 하락일 상위 5개",
    worst[cols].sort_values(
        ["code", "return_pct"]
    )
)

save(best[cols], "representative_best_days")
save(worst[cols], "representative_worst_days")

print("\n===== F5-2 추가 검증 완료 =====")
print("전체 표본:", len(panel))
print("종료일 일치 표본:", len(balanced))
print("민감도 검정 조건:", len(tests))
print("한 기업씩 제외한 분석:", len(loo))
print("2025년 ROE 확보:", change.final_roe.notna().sum())
print("2025년 ROE 누락:", change.final_roe.isna().sum())

print("\n===== 저장 결과물 =====")

for path in sorted(R.glob("F5_2_*.csv")):
    print(
        path.name,
        f"({path.stat().st_size/1024:.2f} KB)"
    )
