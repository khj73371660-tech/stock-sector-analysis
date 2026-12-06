
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

rng = np.random.default_rng(42)

def save(df, name):
    df.to_csv(
        R / f"F5_2_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

def show(title, df):
    print("\n=====", title, "=====")
    print(df.round(4).to_string(index=False))

def normalize_code(s):
    return (
        s.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )

def holm(p):
    p = np.asarray(p, dtype=float)
    result = np.full(len(p), np.nan)
    valid = np.where(np.isfinite(p))[0]
    order = valid[np.argsort(p[valid])]

    if len(order):
        adjusted = np.maximum.accumulate(
            p[order] * np.arange(len(order), 0, -1)
        )
        result[order] = np.minimum(adjusted, 1)

    return result

panel = pd.read_parquet(
    D / "F5_2_analysis_panel.parquet"
)

change = pd.read_csv(
    R / "F5_2_financial_changes.csv",
    dtype={"code": str}
)

daily = pd.read_parquet(
    D / "F5_2_daily_returns.parquet"
)

for df in [panel, change, daily]:
    df["code"] = normalize_code(df.code)

daily["date"] = pd.to_datetime(daily.date)

# ==========================================
# 1. 지배구조 및 사업 변화 기업 제외
# ==========================================

governance_codes = [
    "032940",  # 원익
    "024720",  # 콜마홀딩스
    "025620"   # 제이준코스메틱
]

scenarios = {
    "all": panel,

    "end_date_matched": panel.loc[
        panel.end_date_matched
    ],

    "exclude_wonik": panel.loc[
        panel.code.ne("032940")
    ],

    "exclude_kolmar_holdings": panel.loc[
        panel.code.ne("024720")
    ],

    "exclude_jayjun": panel.loc[
        panel.code.ne("025620")
    ],

    "exclude_wonik_kolmar": panel.loc[
        ~panel.code.isin(["032940", "024720"])
    ],

    "exclude_governance_cases": panel.loc[
        ~panel.code.isin(governance_codes)
    ],

    "exclude_governance_and_cosnine": panel.loc[
        ~panel.code.isin(
            governance_codes + ["082660"]
        )
    ],

    "exclude_governance_cosnine_chinese": panel.loc[
        ~panel.code.isin(
            governance_codes
            + ["082660", "900300", "900310"]
        )
    ]
}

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

    aa = rng.choice(
        a, size=(20000, len(a)), replace=True
    )

    bb = rng.choice(
        b, size=(20000, len(b)), replace=True
    )

    ci = np.quantile(
        aa.mean(axis=1)-bb.mean(axis=1),
        [.025, .975]
    )

    return {
        "scenario": label,
        "positive_n": len(a),
        "negative_n": len(b),
        "positive_mean": a.mean(),
        "negative_mean": b.mean(),
        "mean_gap": a.mean()-b.mean(),
        "positive_median": np.median(a),
        "negative_median": np.median(b),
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
        "ci_lower": ci[0],
        "ci_upper": ci[1]
    }

rows = []

for label, d in scenarios.items():

    result = compare(d, label)

    if result is not None:
        rows.append(result)

gov = pd.DataFrame(rows)
gov["welch_holm_p"] = holm(gov.welch_p)

show("지배구조 관련 기업 제외 민감도", gov)
save(gov, "governance_sensitivity")

# ==========================================
# 2. ROE와 영업이익률 동시 개선
# ==========================================

valid_change = change.dropna(
    subset=[
        "roe", "final_roe",
        "roe_change", "margin_change",
        "cumulative_return"
    ]
).copy()

valid_change["profitability_group"] = np.select(
    [
        valid_change.roe_change.gt(0)
        & valid_change.margin_change.gt(0),

        valid_change.roe_change.gt(0)
        & valid_change.margin_change.le(0),

        valid_change.roe_change.le(0)
        & valid_change.margin_change.gt(0),

        valid_change.roe_change.le(0)
        & valid_change.margin_change.le(0)
    ],
    [
        "both_improved",
        "roe_only_improved",
        "margin_only_improved",
        "neither_improved"
    ],
    default="other"
)

valid_change["governance_case"] = (
    valid_change.code.isin(governance_codes)
)

show(
    "기업별 ROE와 영업이익률 개선 유형",
    valid_change[[
        "code", "name",
        "roe", "final_roe", "roe_change",
        "operating_margin", "final_margin",
        "margin_change", "profitability_group",
        "governance_case", "cumulative_return"
    ]].sort_values(
        "cumulative_return", ascending=False
    )
)

save(
    valid_change,
    "joint_profitability_stocks"
)

def profitability_summary(d, label):

    result = d.groupby(
        "profitability_group"
    ).agg(
        stocks=("code", "nunique"),
        mean_roe_change=("roe_change", "mean"),
        mean_margin_change=("margin_change", "mean"),
        mean_return=("cumulative_return", "mean"),
        median_return=("cumulative_return", "median"),
        positive_return_pct=(
            "cumulative_return",
            lambda x: x.gt(0).mean()*100
        )
    ).reset_index()

    result.insert(0, "scenario", label)

    return result

joint = pd.concat([
    profitability_summary(
        valid_change, "all"
    ),

    profitability_summary(
        valid_change.loc[
            ~valid_change.governance_case
        ],
        "exclude_governance"
    )
], ignore_index=True)

show("수익성 동시 개선 유형별 수익률", joint)
save(joint, "joint_profitability_summary")

# ==========================================
# 3. 초기 ROE 음수 기업 집중 분석
# ==========================================

negative = valid_change.loc[
    valid_change.roe.lt(0)
].copy()

negative["turnaround_type"] = np.select(
    [
        negative.final_roe.gt(0)
        & negative.margin_change.gt(0),

        negative.final_roe.gt(0)
        & negative.margin_change.le(0),

        negative.final_roe.le(0)
        & negative.margin_change.gt(0),

        negative.final_roe.le(0)
        & negative.margin_change.le(0)
    ],
    [
        "roe_positive_margin_improved",
        "roe_positive_margin_not_improved",
        "roe_nonpositive_margin_improved",
        "roe_nonpositive_margin_not_improved"
    ],
    default="other"
)

show(
    "초기 ROE 음수 기업의 회복 유형",
    negative[[
        "code", "name",
        "roe", "final_roe",
        "operating_margin", "final_margin",
        "roe_change", "margin_change",
        "turnaround_type", "cumulative_return"
    ]].sort_values(
        "cumulative_return", ascending=False
    )
)

save(negative, "negative_roe_turnaround_stocks")

turnaround = negative.groupby(
    "turnaround_type"
).agg(
    stocks=("code", "nunique"),
    mean_return=("cumulative_return", "mean"),
    median_return=("cumulative_return", "median"),
    mean_roe_change=("roe_change", "mean"),
    mean_margin_change=("margin_change", "mean")
).reset_index()

show("초기 ROE 음수 기업 회복 유형 비교", turnaround)
save(turnaround, "negative_roe_turnaround_summary")

# ==========================================
# 4. 동일 표본에서 재무변수 비교
# ==========================================

metrics = [
    "roe",
    "operating_margin",
    "roe_change",
    "margin_change"
]

matched = change.dropna(
    subset=metrics+["cumulative_return"]
).copy()

corr_scenarios = {
    "matched_all": matched,

    "exclude_wonik": matched.loc[
        matched.code.ne("032940")
    ],

    "exclude_governance": matched.loc[
        ~matched.code.isin(governance_codes)
    ],

    "financial_2023_only": matched.loc[
        matched.period.astype(str).eq("2023.12")
    ]
}

rows = []

for label, d in corr_scenarios.items():

    for metric in metrics:

        if len(d)<4 or d[metric].nunique()<2:
            continue

        p = stats.pearsonr(
            d[metric], d.cumulative_return
        )

        s = stats.spearmanr(
            d[metric], d.cumulative_return
        )

        rows.append({
            "scenario": label,
            "metric": metric,
            "stocks": len(d),
            "pearson": p[0],
            "pearson_p": p[1],
            "spearman": s[0],
            "spearman_p": s[1]
        })

corr = pd.DataFrame(rows)

corr["pearson_holm_p"] = holm(corr.pearson_p)
corr["spearman_holm_p"] = holm(corr.spearman_p)

show("동일 표본 재무변수 상관관계", corr)
save(corr, "matched_financial_correlations")

# ==========================================
# 5. 초기 ROE와 ROE 변화량의
#    순위상관계수 차이 검증
# ==========================================

rows = []

for label, d in corr_scenarios.items():

    if len(d)<4:
        continue

    x = d[[
        "roe", "roe_change",
        "operating_margin", "margin_change",
        "cumulative_return"
    ]].to_numpy(dtype=float)

    for initial_idx, change_idx, metric in [
        (0, 1, "roe"),
        (2, 3, "operating_margin")
    ]:

        initial_corr = stats.spearmanr(
            x[:, initial_idx], x[:, 4]
        )[0]

        change_corr = stats.spearmanr(
            x[:, change_idx], x[:, 4]
        )[0]

        boot = []

        for _ in range(3000):

            idx = rng.integers(
                0, len(x), size=len(x)
            )

            z = x[idx]

            if any(
                np.unique(z[:, j]).size<2
                for j in [initial_idx, change_idx, 4]
            ):
                continue

            a = stats.spearmanr(
                z[:, initial_idx], z[:, 4]
            )[0]

            b = stats.spearmanr(
                z[:, change_idx], z[:, 4]
            )[0]

            boot.append(b-a)

        ci = (
            np.quantile(boot, [.025, .975])
            if len(boot) else [np.nan, np.nan]
        )

        rows.append({
            "scenario": label,
            "metric": metric,
            "stocks": len(d),
            "initial_spearman": initial_corr,
            "change_spearman": change_corr,
            "difference": change_corr-initial_corr,
            "ci_lower": ci[0],
            "ci_upper": ci[1],
            "bootstrap_n": len(boot)
        })

corr_diff = pd.DataFrame(rows)

show("초기 수준과 변화량 상관계수 차이", corr_diff)
save(corr_diff, "correlation_difference")

# ==========================================
# 6. 동일 결산기 재무제표 수정 여부
# ==========================================

fin = pd.read_parquet(
    D / "cosmetics_financial.parquet"
)

fin["code"] = normalize_code(fin.code)
fin["date"] = pd.to_datetime(fin.date)

fin = fin.loc[
    fin.code.isin(panel.code)
    & fin.date.le(END)
].copy()

long = []

for i in range(1, 5):

    cols = {
        f"annual_period_{i}": "period",
        f"annual_basis_{i}": "basis",
        f"annual_estimate_{i}": "is_estimate",
        f"annual_ROE(지배주주)_{i}": "roe",
        f"annual_영업이익률_{i}": "margin",
        f"annual_부채비율_{i}": "debt_ratio"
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

long["period"] = (
    long.period.astype(str)
    .str.extract(r"(\d{4}\.\d{2})")[0]
)

long["is_estimate"] = (
    long.is_estimate.astype(str)
    .str.strip().str.lower()
)

long = long.loc[
    long.is_estimate.eq("false")
].copy()

for c in ["roe", "margin", "debt_ratio"]:

    long[c] = pd.to_numeric(
        long[c].astype(str).str.replace(
            ",", "", regex=False
        ),
        errors="coerce"
    )

initial = panel[[
    "code", "name", "period", "basis",
    "roe", "operating_margin", "debt_ratio"
]].rename(columns={
    "roe": "initial_roe",
    "operating_margin": "initial_margin",
    "debt_ratio": "initial_debt"
})

initial["period"] = (
    initial.period.astype(str)
    .str.extract(r"(\d{4}\.\d{2})")[0]
)

same_period = long.merge(
    initial,
    on=["code", "period", "basis"],
    how="inner"
)

latest = same_period.loc[
    same_period.date.gt(BASE)
].sort_values("date").drop_duplicates(
    "code", keep="last"
)

revision = initial.merge(
    latest[[
        "code", "date", "roe",
        "margin", "debt_ratio"
    ]].rename(columns={
        "date": "latest_observed_date",
        "roe": "reobserved_roe",
        "margin": "reobserved_margin",
        "debt_ratio": "reobserved_debt"
    }),
    on="code", how="left"
)

for metric in ["roe", "margin", "debt"]:

    revision[f"{metric}_revision"] = (
        revision[f"reobserved_{metric}"]
        - revision[f"initial_{metric}"]
    )

revision["revision_observed"] = (
    revision.latest_observed_date.notna()
)

revision["any_revision"] = revision[[
    "roe_revision",
    "margin_revision",
    "debt_revision"
]].abs().gt(.01).any(axis=1)

revision["material_revision"] = revision[[
    "roe_revision",
    "margin_revision",
    "debt_revision"
]].abs().ge(1).any(axis=1)

show(
    "동일 결산기 재무제표 수치 변화",
    revision
)

save(revision, "historical_financial_revisions")

print("\n===== 재무제표 수정 요약 =====")
print("전체 기업:", len(revision))
print("동일 결산기 재관측:",
      revision.revision_observed.sum())
print("0.01%p 초과 변경:",
      revision.any_revision.sum())
print("1%p 이상 변경:",
      revision.material_revision.sum())

# ==========================================
# 7. 재무제표 변경 기업 제외 민감도
# ==========================================

revision_scenarios = {
    "all": panel,

    "exclude_any_revision": panel.loc[
        ~panel.code.isin(
            revision.loc[
                revision.any_revision, "code"
            ]
        )
    ],

    "exclude_material_revision": panel.loc[
        ~panel.code.isin(
            revision.loc[
                revision.material_revision, "code"
            ]
        )
    ],

    "reobserved_no_material_revision": panel.loc[
        panel.code.isin(
            revision.loc[
                revision.revision_observed
                & ~revision.material_revision,
                "code"
            ]
        )
    ]
}

rows = []

for label, d in revision_scenarios.items():

    result = compare(d, label)

    if result is not None:
        rows.append(result)

revision_tests = pd.DataFrame(rows)

show("재무제표 변경 기업 제외 민감도", revision_tests)
save(revision_tests, "financial_revision_sensitivity")

# ==========================================
# 8. 기업행위 후보 재점검
# ==========================================

price = pd.read_parquet(
    D / "cosmetics_price_history.parquet"
)

price["code"] = normalize_code(price.code)
price["date"] = pd.to_datetime(price.date)

price = price.loc[
    price.code.isin(panel.code)
    & price.date.between(BASE, END)
].copy()

price = price.sort_values(
    ["code", "date", "folder_date"]
).drop_duplicates(
    ["code", "date"], keep="last"
)

for c in [
    "close", "prev_close",
    "mktcap_100mn", "volume"
]:

    price[c] = pd.to_numeric(
        price[c], errors="coerce"
    )

price["previous_observed_close"] = (
    price.groupby("code").close.shift()
)

price["previous_observed_date"] = (
    price.groupby("code").date.shift()
)

price["observation_gap_days"] = (
    price.date-price.previous_observed_date
).dt.days

price["reference_gap_pct"] = (
    price.prev_close
    / price.previous_observed_close
    - 1
)*100

price["raw_price_return_pct"] = (
    price.close
    / price.previous_observed_close
    - 1
)*100

price["reference_return_pct"] = (
    price.close/price.prev_close-1
)*100

price["implied_shares"] = np.where(
    price.close.gt(0)
    & price.mktcap_100mn.gt(0),

    price.mktcap_100mn*1e8/price.close,
    np.nan
)

price["previous_implied_shares"] = (
    price.groupby("code").implied_shares.shift()
)

price["share_change_pct"] = (
    price.implied_shares
    / price.previous_implied_shares
    - 1
)*100

# 실제 기업행위 확정이 아닌 점검 후보
price["reference_gap_flag"] = (
    price.previous_observed_close.gt(0)
    & price.prev_close.gt(0)
    & price.reference_gap_pct.abs().gt(5)
)

price["share_change_flag"] = (
    price.previous_implied_shares.gt(0)
    & price.implied_shares.gt(0)
    & price.share_change_pct.abs().gt(10)
)

price["extreme_return_flag"] = (
    price.close.gt(0)
    & price.prev_close.gt(0)
    & price.volume.gt(0)
    & price.reference_return_pct.abs().gt(30.000001)
)

price["action_candidate"] = price[[
    "reference_gap_flag",
    "share_change_flag",
    "extreme_return_flag"
]].any(axis=1)

actions = price.loc[
    price.date.gt(BASE)
    & price.action_candidate
].copy()

action_cols = [
    "code", "name", "date",
    "previous_observed_date",
    "observation_gap_days",
    "previous_observed_close",
    "prev_close", "close",
    "reference_gap_pct",
    "raw_price_return_pct",
    "reference_return_pct",
    "share_change_pct",
    "reference_gap_flag",
    "share_change_flag",
    "extreme_return_flag"
]

show(
    "기업행위 및 기준가격 변경 점검 후보",
    actions[action_cols]
)

save(actions[action_cols], "corporate_action_candidates")

action_summary = price.loc[
    price.date.gt(BASE)
].groupby("code").agg(
    reference_gap_days=("reference_gap_flag", "sum"),
    share_change_days=("share_change_flag", "sum"),
    extreme_return_days=("extreme_return_flag", "sum"),
    action_candidate_days=("action_candidate", "sum")
).reset_index()

action_summary = panel[[
    "code", "name", "roe_group",
    "cumulative_return"
]].merge(
    action_summary, on="code", how="left"
)

show("기업별 기업행위 점검 후보 수", action_summary)
save(action_summary, "corporate_action_stock_summary")

# ==========================================
# 9. 기업행위 후보 제외 민감도
# ==========================================

reference_codes = actions.loc[
    actions.reference_gap_flag, "code"
].unique()

share_codes = actions.loc[
    actions.share_change_flag, "code"
].unique()

extreme_codes = actions.loc[
    actions.extreme_return_flag, "code"
].unique()

action_scenarios = {
    "all": panel,

    "exclude_reference_gap_candidates": panel.loc[
        ~panel.code.isin(reference_codes)
    ],

    "exclude_share_change_candidates": panel.loc[
        ~panel.code.isin(share_codes)
    ],

    "exclude_extreme_return_candidates": panel.loc[
        ~panel.code.isin(extreme_codes)
    ],

    "exclude_all_action_candidates": panel.loc[
        ~panel.code.isin(actions.code)
    ]
}

rows = []

for label, d in action_scenarios.items():

    result = compare(d, label)

    if result is not None:
        rows.append(result)
    else:
        print("검정 생략: 표본 부족", label)

action_tests = pd.DataFrame(rows)

show("기업행위 후보 제외 민감도", action_tests)
save(action_tests, "corporate_action_sensitivity")

# ==========================================
# 10. F5-1 기업행위 자료 재사용
# ==========================================

files = sorted(
    list(D.glob("F5_1_*action*.parquet"))
    + list(R.glob("F5_1_*action*.csv"))
)

inventory = []
existing_rows = []

for path in files:

    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(
            path, dtype={"code": str}
        )

    inventory.append({
        "file": path.name,
        "rows": len(df),
        "columns": " | ".join(df.columns)
    })

    if "code" not in df.columns:
        continue

    df["code"] = normalize_code(df.code)

    # 명시적으로 후보 또는 플래그를
    # 나타내는 컬럼만 활용
    for col in df.columns:

        key = col.lower()

        if not any(
            x in key
            for x in ["flag", "candidate"]
        ):
            continue

        values = (
            df[col].astype(str)
            .str.strip().str.lower()
        )

        if not set(values.unique()).issubset({
            "true", "false", "1", "0",
            "1.0", "0.0", "nan",
            "none", "<na>"
        }):
            continue

        flagged = df.loc[
            values.isin(["true", "1", "1.0"]),
            "code"
        ].unique()

        if not len(flagged):
            continue

        label = f"{path.stem}:{col}"

        result = compare(
            panel.loc[
                ~panel.code.isin(flagged)
            ],
            label
        )

        if result is not None:
            existing_rows.append(result)

inventory = pd.DataFrame(
    inventory,
    columns=["file", "rows", "columns"]
)

show("F5-1 기업행위 관련 자료 구조", inventory)
save(inventory, "existing_action_file_inventory")

existing_tests = pd.DataFrame(existing_rows)

if len(existing_tests):

    show(
        "F5-1 기존 후보 자료 활용 민감도",
        existing_tests
    )

    save(
        existing_tests,
        "existing_action_sensitivity"
    )

else:
    print(
        "\nF5-1 자료에서 자동 적용 가능한 "
        "후보 표시를 확인하지 못함."
    )
    print(
        "이번에 재구축한 기업행위 "
        "후보 분석 결과는 별도로 저장됨."
    )

# ==========================================
# 11. 최종 검증 결과 요약
# ==========================================

print("\n===== F5-2 최종 심화 검증 완료 =====")
print("전체 기업:", len(panel))
print("동일 재무변수 표본:", len(matched))
print("수익성 동시 개선 분석:", len(valid_change))
print("지배구조 제외 조건:", len(gov))
print("재무제표 재관측:",
      revision.revision_observed.sum())
print("기업행위 후보 발생 건수:", len(actions))
print("기업행위 후보 기업:", actions.code.nunique())
print("F5-1 관련 자료:", len(files))
print("F5-1 후보 활용 검정:", len(existing_tests))

print("\n===== 저장 결과물 =====")

for path in sorted(R.glob("F5_2_*.csv")):

    print(
        path.name,
        f"({path.stat().st_size/1024:.2f} KB)"
    )
