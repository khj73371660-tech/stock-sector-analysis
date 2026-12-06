
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

def save(df, name):
    df.to_csv(
        R / f"F5_3_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

def show(title, df):
    print("\n=====", title, "=====")
    out = df.copy()
    cols = out.select_dtypes(include="number").columns
    out[cols] = out[cols].round(4)
    print(out.to_string(index=False))

def normalize(s):
    return (
        s.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )

panel = pd.read_parquet(
    D / "F5_3_stock_status_all.parquet"
)

history = pd.read_parquet(
    D / "F5_3_pbr_history.parquet"
)

decomp = pd.read_parquet(
    D / "F5_3_pbr_decomposition.parquet"
)

persistence = pd.read_csv(
    R / "F5_3_pbr_persistence.csv",
    dtype={"code": str}
)

for df in [panel, history, decomp, persistence]:
    df["code"] = normalize(df.code)

history["date"] = pd.to_datetime(history.date)

# ==========================================
# 1. 거래 가능 여부별 민감도
# ==========================================

scenarios = {
    "all": panel,
    "exclude_cosnine": panel.loc[
        panel.code.ne("082660")
    ],
    "end_date_traded": panel.loc[
        panel.end_date_traded
    ],
    "end_date_matched": panel.loc[
        panel.end_date_matched
    ],
    "exclude_governance": panel.loc[
        ~panel.code.isin([
            "032940", "024720", "025620"
        ])
    ],
    "exclude_governance_cosnine": panel.loc[
        ~panel.code.isin([
            "032940", "024720",
            "025620", "082660"
        ])
    ]
}

rows = []

for name, d in scenarios.items():

    a = d.loc[d.pbr_status.eq("resolved")]
    b = d.loc[d.pbr_status.eq("retained")]

    ar = a.cumulative_return.dropna()
    br = b.cumulative_return.dropna()

    rows.append({
        "scenario": name,
        "stocks": len(d),
        "resolved": len(a),
        "retained": len(b),
        "resolution_pct": len(a)/len(d)*100,
        "resolved_mean_return": ar.mean(),
        "retained_mean_return": br.mean(),
        "mean_gap": ar.mean()-br.mean(),
        "resolved_median_return": ar.median(),
        "retained_median_return": br.median(),
        "welch_p": (
            stats.ttest_ind(
                ar, br, equal_var=False
            ).pvalue
            if min(len(ar), len(br)) >= 2
            else np.nan
        )
    })

sensitivity = pd.DataFrame(rows)

show("거래정지 및 기업 제외 민감도", sensitivity)
save(sensitivity, "trading_status_sensitivity")

# ==========================================
# 2. 저PBR 해소 경로별 기업 분류
# ==========================================

p = panel.merge(
    persistence[[
        "code",
        "ever_resolved",
        "above_one_days",
        "above_one_share_pct",
        "max_above_one_streak",
        "last_above_one_streak",
        "recent_90d_above_one_pct",
        "maximum_pbr"
    ]],
    on="code",
    how="left"
)

p["resolution_path"] = np.select(
    [
        p.pbr_status.eq("resolved")
        & ~p.end_date_traded,

        p.pbr_status.eq("resolved")
        & p.end_date_traded,

        p.pbr_status.eq("retained")
        & p.ever_resolved,

        p.pbr_status.eq("retained")
        & ~p.ever_resolved
    ],
    [
        "resolved_not_traded",
        "resolved_traded",
        "temporary_resolution",
        "never_resolved"
    ],
    default="unclassified"
)

cols = [
    "code", "name",
    "resolution_path",
    "initial_pbr", "final_pbr",
    "maximum_pbr",
    "above_one_days",
    "initial_roe", "final_roe",
    "roe_change",
    "initial_margin", "final_margin",
    "margin_change",
    "cumulative_return"
]

show("저PBR 해소 경로별 기업", p[cols])
save(p, "resolution_path_stocks")

metrics = [
    "initial_pbr",
    "final_pbr",
    "initial_roe",
    "roe_change",
    "initial_margin",
    "margin_change",
    "initial_debt_ratio",
    "initial_mktcap",
    "cumulative_return"
]

rows = []

for group, d in p.groupby("resolution_path"):

    for metric in metrics:

        x = d[metric].dropna()

        rows.append({
            "resolution_path": group,
            "metric": metric,
            "stocks": len(d),
            "valid_n": len(x),
            "mean": x.mean(),
            "median": x.median()
        })

path_summary = pd.DataFrame(rows)

show("저PBR 해소 경로별 재무 특성", path_summary)
save(path_summary, "resolution_path_summary")

# ==========================================
# 3. 일시적 해소와 지속적 저PBR 비교
# ==========================================

a = p.loc[
    p.resolution_path.eq("temporary_resolution")
]

b = p.loc[
    p.resolution_path.eq("never_resolved")
]

rows = []

for metric in metrics:

    x = a[metric].dropna()
    y = b[metric].dropna()

    rows.append({
        "metric": metric,
        "temporary_n": len(x),
        "never_n": len(y),
        "temporary_mean": x.mean(),
        "never_mean": y.mean(),
        "mean_gap": x.mean()-y.mean(),
        "temporary_median": x.median(),
        "never_median": y.median(),
        "welch_p": (
            stats.ttest_ind(
                x, y, equal_var=False
            ).pvalue
            if min(len(x), len(y)) >= 2
            else np.nan
        ),
        "mannwhitney_p": (
            stats.mannwhitneyu(
                x, y,
                alternative="two-sided"
            ).pvalue
            if min(len(x), len(y)) >= 2
            else np.nan
        )
    })

path_tests = pd.DataFrame(rows)

def holm(values):
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), np.nan)
    idx = np.flatnonzero(np.isfinite(values))
    order = idx[np.argsort(values[idx])]

    if len(order):
        adjusted = np.maximum.accumulate(
            values[order]
            * (len(order)-np.arange(len(order)))
        )
        out[order] = np.minimum(adjusted, 1)

    return out

for col in ["welch_p", "mannwhitney_p"]:
    path_tests[col.replace("_p", "_holm_p")] = holm(
        path_tests[col]
    )

show("일시적 해소와 지속적 저PBR 비교", path_tests)
save(path_tests, "temporary_vs_never_tests")

# ==========================================
# 4. PBR 돌파 및 재진입 시점
# ==========================================

episodes = []

for code, d in history.groupby("code"):

    d = d.sort_values("date").copy()

    d["above"] = d.pbr.ge(1)

    d["episode"] = (
        d.above.ne(d.above.shift())
    ).cumsum()

    for _, e in d.loc[d.above].groupby("episode"):

        start = e.iloc[0]
        last = e.iloc[-1]

        after = d.loc[
            d.date.gt(last.date)
            & d.pbr.lt(1)
        ]

        reentry = (
            after.iloc[0]
            if len(after) else None
        )

        episodes.append({
            "code": code,
            "name": start["name"],
            "start_date": start.date,
            "last_above_date": last.date,
            "observed_days": len(e),
            "trading_days": int(
                e.volume.gt(0).sum()
            ),
            "nontrading_days": int(
                e.volume.le(0).sum()
            ),
            "start_pbr": start.pbr,
            "maximum_pbr": e.pbr.max(),
            "last_pbr": last.pbr,
            "start_close": start.close,
            "last_close": last.close,
            "reentry_date": (
                reentry.date
                if reentry is not None else pd.NaT
            ),
            "reentry_pbr": (
                reentry.pbr
                if reentry is not None else np.nan
            ),
            "reentry_close": (
                reentry.close
                if reentry is not None else np.nan
            )
        })

episodes = pd.DataFrame(episodes)

show(
    "PBR 1배 이상 주요 구간",
    episodes.sort_values(
        "observed_days", ascending=False
    ).head(30)
)

save(episodes, "pbr_resolution_episodes")

# ==========================================
# 5. 거래일만 사용한 PBR 지속성
# ==========================================

rows = []

for code, d in history.groupby("code"):

    d = d.sort_values("date")

    traded = d.loc[
        d.volume.gt(0)
        & d.close.gt(0)
    ].copy()

    above = traded.loc[traded.pbr.ge(1)]

    rows.append({
        "code": code,
        "name": d["name"].iloc[-1],
        "all_observations": len(d),
        "all_above_one": int(d.pbr.ge(1).sum()),
        "trading_observations": len(traded),
        "traded_above_one": len(above),
        "traded_above_share_pct": (
            len(above)/len(traded)*100
            if len(traded) else np.nan
        ),
        "last_trade_date": traded.date.max(),
        "last_trade_pbr": (
            traded.pbr.iloc[-1]
            if len(traded) else np.nan
        ),
        "last_observed_pbr": d.pbr.iloc[-1]
    })

trading_persistence = pd.DataFrame(rows)

show("실제 거래일 기준 PBR 지속성", trading_persistence)
save(trading_persistence, "trading_persistence")

# ==========================================
# 6. 코스나인 거래정지 기간 PBR 변화
# ==========================================

cosnine = history.loc[
    history.code.eq("082660")
].sort_values("date").copy()

cosnine["implied_bps"] = (
    cosnine.close/cosnine.pbr
)

cosnine["previous_pbr"] = cosnine.pbr.shift()
cosnine["previous_close"] = cosnine.close.shift()

cosnine["pbr_change"] = (
    cosnine.pbr-cosnine.previous_pbr
)

cosnine["pbr_change_pct"] = (
    cosnine.pbr/cosnine.previous_pbr-1
)*100

cosnine["pbr_changed"] = (
    cosnine.pbr_change.abs().gt(1e-8)
)

cosnine["traded"] = cosnine.volume.gt(0)

cols = [
    "date", "close", "volume",
    "previous_pbr", "pbr",
    "pbr_change", "pbr_change_pct",
    "implied_bps", "traded"
]

changes = cosnine.loc[
    cosnine.pbr_changed
    & cosnine.date.gt(
        pd.Timestamp("2024-08-07")
    )
]

show("코스나인 마지막 거래 이후 PBR 변경", changes[cols])

save(cosnine, "cosnine_pbr_history")
save(changes, "cosnine_suspended_pbr_changes")

# ==========================================
# 7. 가격 단위 변화 고려 PBR 분해
# ==========================================

z = decomp.copy()

z["return_factor"] = (
    1+z.cumulative_return/100
)

z = z.loc[z.return_factor.gt(0)].copy()

# 실제 주식 수 보정 BPS가 아니라
# 기존 누적수익률을 이용한 역산 분해
z["return_based_log_price"] = np.log(
    z.return_factor
)

z["return_based_log_bps"] = (
    z.log_pbr_change
    - z.return_based_log_price
)

z["return_based_implied_bps_change_pct"] = (
    np.exp(-z.return_based_log_bps)-1
)*100

z["raw_price_factor"] = (
    z.final_close/z.initial_close
)

z["price_factor_ratio"] = (
    z.raw_price_factor/z.return_factor
)

z["log_price_discrepancy"] = np.log(
    z.price_factor_ratio
)

z["price_unit_discrepancy_candidate"] = (
    z.log_price_discrepancy.abs()
    > np.log(1.1)
)

z["return_based_identity_error"] = (
    z.log_pbr_change
    - z.return_based_log_price
    - z.return_based_log_bps
)

cols = [
    "code", "name", "pbr_status",
    "initial_pbr", "final_pbr",
    "raw_price_change_pct",
    "cumulative_return",
    "implied_bps_change_pct",
    "return_based_implied_bps_change_pct",
    "log_pbr_change",
    "log_price_contribution",
    "log_bps_contribution",
    "return_based_log_price",
    "return_based_log_bps",
    "price_factor_ratio",
    "price_unit_discrepancy_candidate"
]

show("누적수익률 기반 PBR 대안 분해", z[cols])
save(z, "return_based_pbr_decomposition")

# ==========================================
# 8. PBR 상승 기업의 변화 유형
# ==========================================

up = z.loc[z.final_pbr.gt(z.initial_pbr)].copy()

up["pbr_increase_type"] = np.select(
    [
        up.return_based_log_price.gt(0)
        & up.return_based_log_bps.gt(0),

        up.return_based_log_price.gt(0)
        & up.return_based_log_bps.le(0),

        up.return_based_log_price.le(0)
        & up.return_based_log_bps.gt(0)
    ],
    [
        "price_up_bps_down",
        "price_up_bps_nondecreasing",
        "price_nonpositive_bps_down"
    ],
    default="other"
)

show(
    "PBR 상승 기업의 변화 유형",
    up[[
        "code", "name",
        "initial_pbr", "final_pbr",
        "pbr_status",
        "cumulative_return",
        "return_based_implied_bps_change_pct",
        "pbr_increase_type"
    ]]
)

save(up, "pbr_increase_types")

# ==========================================
# 9. 초기 ROE와 저PBR 해소 여부
# ==========================================

rows = []

for name in [
    "all",
    "end_date_traded",
    "end_date_matched"
]:

    d = scenarios[name]

    a = d.loc[d.initial_roe.gt(0)]
    b = d.loc[d.initial_roe.lt(0)]

    matrix = [
        [
            int(a.pbr_status.eq("resolved").sum()),
            int(a.pbr_status.eq("retained").sum())
        ],
        [
            int(b.pbr_status.eq("resolved").sum()),
            int(b.pbr_status.eq("retained").sum())
        ]
    ]

    odds, pv = stats.fisher_exact(matrix)

    rows.append({
        "scenario": name,
        "positive_resolved": matrix[0][0],
        "positive_retained": matrix[0][1],
        "negative_resolved": matrix[1][0],
        "negative_retained": matrix[1][1],
        "fisher_p": pv
    })

roe_tests = pd.DataFrame(rows)

show("초기 ROE 부호와 저PBR 해소 검정", roe_tests)
save(roe_tests, "roe_resolution_fisher")

# ==========================================
# 10. 초기 재무지표와 PBR 변화 관계
# ==========================================

rows = []

for name in [
    "all",
    "end_date_traded",
    "exclude_governance_cosnine"
]:

    d = scenarios[name].copy()

    d["log_pbr_change"] = np.log(
        d.final_pbr/d.initial_pbr
    )

    for metric in [
        "initial_pbr",
        "initial_roe",
        "initial_margin",
        "initial_debt_ratio",
        "roe_change",
        "margin_change",
        "cumulative_return"
    ]:

        x = d[[
            metric, "log_pbr_change"
        ]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if len(x) >= 3:

            pearson = stats.pearsonr(
                x[metric], x.log_pbr_change
            )

            spearman = stats.spearmanr(
                x[metric], x.log_pbr_change
            )

            rows.append({
                "scenario": name,
                "metric": metric,
                "stocks": len(x),
                "pearson": pearson.statistic,
                "pearson_p": pearson.pvalue,
                "spearman": spearman.statistic,
                "spearman_p": spearman.pvalue
            })

corr = pd.DataFrame(rows)

corr["pearson_holm_p"] = holm(corr.pearson_p)
corr["spearman_holm_p"] = holm(corr.spearman_p)

show("재무지표와 PBR 변화 상관관계", corr)
save(corr, "pbr_change_correlations")

# ==========================================
# 11. 전체 시장 동일 거래 조건 비교
# ==========================================

MARKET = ROOT.parent / "financial_question5"

market_path = MARKET / "step3_stock_status_all.parquet"
price_path = ROOT.parent / "corrected/price_trading_days.parquet"

if market_path.exists() and price_path.exists():

    m = pd.read_parquet(market_path)

    print("\n전체 시장 상태 파일 컬럼:")
    print(m.columns.tolist())

    if {"code", "pbr_status"}.issubset(m.columns):

        m["code"] = normalize(m.code)

        print("\n전체 시장 상태 분류:")
        print(m.pbr_status.value_counts())

        if (
            m.code.is_unique
            and len(m) == 1252
            and {"resolved", "retained"}.issubset(
                set(m.pbr_status)
            )
        ):

            mp = pd.read_parquet(
                price_path,
                columns=[
                    "date", "code",
                    "volume", "close"
                ]
            )

            mp["date"] = pd.to_datetime(mp.date)
            mp["code"] = normalize(mp.code)

            traded_codes = set(
                mp.loc[
                    mp.date.eq(END)
                    & mp.volume.gt(0)
                    & mp.close.gt(0),
                    "code"
                ]
            )

            m["end_date_traded"] = (
                m.code.isin(traded_codes)
            )

            rows = []

            for universe, df in [
                ("market", m),
                ("cosmetics", panel)
            ]:

                for condition, d in [
                    ("all", df),
                    (
                        "end_date_traded",
                        df.loc[df.end_date_traded]
                    )
                ]:

                    resolved = int(
                        d.pbr_status.eq("resolved").sum()
                    )

                    retained = int(
                        d.pbr_status.eq("retained").sum()
                    )

                    rows.append({
                        "universe": universe,
                        "condition": condition,
                        "stocks": len(d),
                        "resolved": resolved,
                        "retained": retained,
                        "unclassified":
                            len(d)-resolved-retained,
                        "resolution_pct_all":
                            resolved/len(d)*100,
                        "resolution_pct_valid":
                            resolved/(resolved+retained)*100
                            if resolved+retained else np.nan
                    })

            market_comparison = pd.DataFrame(rows)

            show(
                "전체 시장 동일 거래 조건 비교",
                market_comparison
            )

            save(
                market_comparison,
                "market_trading_matched_comparison"
            )

        else:
            print("전체 시장 표본 또는 상태 분류 불일치")
            print("동일 조건 비교 보류")

    else:
        print("전체 시장 상태 컬럼 확인 필요")

else:
    print("\n전체 시장 비교 파일 경로 확인 필요")

# ==========================================
# 12. 주요 기업 월별 PBR 변화
# ==========================================

h = history.copy()

h["month"] = h.date.dt.to_period("M").astype(str)

monthly = h.sort_values(
    ["code", "date"]
).drop_duplicates(
    ["code", "month"],
    keep="last"
).copy()

monthly["implied_bps"] = (
    monthly.close/monthly.pbr
)

save(monthly, "monthly_pbr_history")

selected = monthly.loc[
    monthly.code.isin([
        "082660",
        "025620",
        "318160",
        "032940",
        "024720",
        "052260",
        "252500"
    ])
]

pivot = selected.pivot(
    index="month",
    columns="name",
    values="pbr"
).reset_index()

show("주요 기업 월별 PBR 변화", pivot)

save(pivot, "selected_monthly_pbr")

print("\n===== F5-3 추가 분석 완료 =====")
print("초기 표본:", len(panel))
print("저PBR 해소 구간:", len(episodes))
print("거래정지 이후 코스나인 PBR 변경:", len(changes))
print("PBR 상승 기업:", len(up))
print(
    "대안 분해 최대 오차:",
    z.return_based_identity_error.abs().max()
)

print("\n===== F5-3 저장 결과 =====")

for path in sorted(R.glob("F5_3_*.csv")):
    print(
        path.name,
        f"({path.stat().st_size/1024:.2f} KB)"
    )
