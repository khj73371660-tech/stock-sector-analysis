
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
    print(df.round(4).to_string(index=False))

def normalize(s):
    return (
        s.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )

# ==========================================
# 1. 기존 분석 자료 불러오기
# ==========================================

base = pd.read_parquet(
    D / "F5_1_low_pbr_stocks.parquet"
)

returns = pd.read_parquet(
    D / "F5_2_analysis_panel.parquet"
)

financial = pd.read_csv(
    R / "F5_2_financial_changes.csv",
    dtype={"code": str}
)

price = pd.read_parquet(
    D / "cosmetics_price_history.parquet"
)

for df in [base, returns, financial, price]:
    df["code"] = normalize(df.code)

price["date"] = pd.to_datetime(price.date)

price = price.loc[
    price.code.isin(base.code)
    & price.date.between(BASE, END)
].copy()

price = price.sort_values(
    ["code", "date", "folder_date"]
).drop_duplicates(
    ["code", "date"], keep="last"
)

for col in [
    "pbr", "close", "prev_close",
    "volume", "mktcap_100mn"
]:
    price[col] = pd.to_numeric(
        price[col].astype(str).str.replace(
            ",", "", regex=False
        ),
        errors="coerce"
    )

base = base.rename(columns={
    "pbr": "initial_pbr",
    "close": "initial_close",
    "roe": "initial_roe",
    "operating_margin": "initial_margin",
    "debt_ratio": "initial_debt_ratio",
    "mktcap_100mn": "initial_mktcap"
})

assert base.code.is_unique
assert len(base) == 16

# ==========================================
# 2. 종료일 PBR 및 주가 확인
# ==========================================

end = price.loc[
    price.date.eq(END),
    [
        "code", "date", "pbr", "close",
        "volume", "mktcap_100mn"
    ]
].rename(columns={
    "date": "final_date",
    "pbr": "final_pbr",
    "close": "final_close",
    "volume": "final_volume",
    "mktcap_100mn": "final_mktcap"
})

last = price.sort_values(
    "date"
).drop_duplicates(
    "code", keep="last"
)[[
    "code", "date", "pbr", "close"
]].rename(columns={
    "date": "last_observed_date",
    "pbr": "last_observed_pbr",
    "close": "last_observed_close"
})

last_trade = price.loc[
    price.volume.gt(0)
    & price.close.gt(0)
].sort_values(
    "date"
).drop_duplicates(
    "code", keep="last"
)[["code", "date"]].rename(columns={
    "date": "last_trading_date"
})

panel = base.merge(
    end, on="code", how="left"
).merge(
    last, on="code", how="left"
).merge(
    last_trade, on="code", how="left"
)

panel["pbr_status"] = np.select(
    [
        panel.final_date.isna(),

        panel.final_pbr.isna(),

        panel.final_pbr.le(0),

        panel.final_pbr.ge(1),

        panel.final_pbr.between(
            0, 1, inclusive="neither"
        )
    ],
    [
        "missing_end_date",
        "missing_pbr",
        "invalid_pbr",
        "resolved",
        "retained"
    ],
    default="unknown"
)

panel["end_date_traded"] = (
    panel.final_volume.gt(0)
)

panel["days_since_last_trade"] = (
    END-panel.last_trading_date
).dt.days

panel["pbr_change"] = (
    panel.final_pbr-panel.initial_pbr
)

# ==========================================
# 3. F5-2 수익률 및 재무 변화 연결
# ==========================================

return_cols = [
    "code",
    "cumulative_return",
    "end_date_matched"
]

panel = panel.merge(
    returns[return_cols],
    on="code", how="left"
)

financial_cols = [
    "code",
    "final_roe",
    "roe_change",
    "final_margin",
    "margin_change",
    "final_debt_ratio",
    "debt_ratio_change",
    "final_period",
    "final_basis"
]

financial_cols = [
    c for c in financial_cols
    if c in financial.columns
]

panel = panel.merge(
    financial[financial_cols],
    on="code", how="left"
)

# ==========================================
# 4. 저PBR 해소 및 유지 현황
# ==========================================

status = panel.groupby(
    "pbr_status"
).agg(
    stocks=("code", "nunique")
).reset_index()

status["share_pct"] = (
    status.stocks / len(panel)*100
)

valid = panel.loc[
    panel.pbr_status.isin(
        ["resolved", "retained"]
    )
].copy()

resolved_n = valid.pbr_status.eq(
    "resolved"
).sum()

retained_n = valid.pbr_status.eq(
    "retained"
).sum()

show("초기 저PBR 기업 최종 상태", status)

print("\n===== 저PBR 해소 현황 =====")
print("초기 저PBR 기업:", len(panel))
print("해소 기업:", resolved_n)
print("유지 기업:", retained_n)
print("판단 불가:", len(panel)-len(valid))

print(
    "전체 초기 표본 기준 해소율:",
    round(resolved_n/len(panel)*100, 4)
)

print(
    "최종 유효 표본 기준 해소율:",
    round(resolved_n/len(valid)*100, 4)
    if len(valid) else np.nan
)

save(status, "status_summary")

# ==========================================
# 5. 기업별 최종 상태
# ==========================================

cols = [
    "code", "name",
    "initial_pbr", "final_pbr",
    "pbr_change", "pbr_status",
    "initial_roe", "final_roe",
    "roe_change",
    "initial_margin", "final_margin",
    "margin_change",
    "cumulative_return",
    "last_observed_date",
    "last_trading_date",
    "days_since_last_trade",
    "end_date_traded",
    "end_date_matched"
]

cols = [
    c for c in cols if c in panel.columns
]

show(
    "초기 저PBR 16개 기업 최종 상태",
    panel[cols].sort_values(
        "final_pbr", ascending=False
    )
)

save(panel, "stock_status_all")

# ==========================================
# 6. 해소 기업과 유지 기업 비교
# ==========================================

metrics = [
    "initial_pbr",
    "final_pbr",
    "pbr_change",
    "initial_roe",
    "final_roe",
    "roe_change",
    "initial_margin",
    "final_margin",
    "margin_change",
    "initial_debt_ratio",
    "final_debt_ratio",
    "debt_ratio_change",
    "initial_mktcap",
    "final_mktcap",
    "cumulative_return"
]

metrics = [
    c for c in metrics
    if c in valid.columns
]

rows = []

for group, d in valid.groupby("pbr_status"):

    for metric in metrics:

        x = d[metric].dropna()

        rows.append({
            "pbr_status": group,
            "metric": metric,
            "stocks": len(d),
            "valid_n": len(x),
            "mean": x.mean(),
            "median": x.median(),
            "std": x.std(),
            "min": x.min(),
            "max": x.max()
        })

summary = pd.DataFrame(rows)

show("저PBR 해소 유지 기업 재무 비교", summary)
save(summary, "group_summary")

return_summary = valid.groupby(
    "pbr_status"
).agg(
    stocks=("code", "nunique"),
    mean_return=("cumulative_return", "mean"),
    median_return=("cumulative_return", "median"),
    positive_return_pct=(
        "cumulative_return",
        lambda x: x.dropna().gt(0).mean()*100
    )
).reset_index()

show("해소 유지 기업 수익률 비교", return_summary)
save(return_summary, "return_summary")

# ==========================================
# 7. 집단 차이 기초 검정
# ==========================================

rows = []

for metric in metrics:

    a = valid.loc[
        valid.pbr_status.eq("resolved"),
        metric
    ].dropna()

    b = valid.loc[
        valid.pbr_status.eq("retained"),
        metric
    ].dropna()

    row = {
        "metric": metric,
        "resolved_n": len(a),
        "retained_n": len(b),
        "resolved_mean": a.mean(),
        "retained_mean": b.mean(),
        "mean_gap": a.mean()-b.mean(),
        "welch_p": np.nan,
        "mannwhitney_p": np.nan
    }

    if min(len(a), len(b)) >= 2:

        row["welch_p"] = stats.ttest_ind(
            a, b, equal_var=False
        ).pvalue

        row["mannwhitney_p"] = (
            stats.mannwhitneyu(
                a, b,
                alternative="two-sided",
                method="auto"
            ).pvalue
        )

    rows.append(row)

tests = pd.DataFrame(rows)

show("해소 유지 기업 차이 기초 검정", tests)
save(tests, "group_tests")

# ==========================================
# 8. 초기 ROE 부호별 저PBR 해소
# ==========================================

roe_table = pd.crosstab(
    panel.roe_group,
    panel.pbr_status
).reset_index()

show("초기 ROE 부호별 최종 PBR 상태", roe_table)
save(roe_table, "roe_status_table")

roe_rows = []

for group, d in panel.groupby("roe_group"):

    v = d.loc[
        d.pbr_status.isin(
            ["resolved", "retained"]
        )
    ]

    n = v.pbr_status.eq("resolved").sum()

    roe_rows.append({
        "roe_group": group,
        "initial_stocks": len(d),
        "valid_stocks": len(v),
        "resolved_stocks": n,
        "resolved_share_all": n/len(d)*100,
        "resolved_share_valid":
            n/len(v)*100 if len(v) else np.nan
    })

roe_resolution = pd.DataFrame(roe_rows)

show("초기 ROE 부호별 해소율", roe_resolution)
save(roe_resolution, "roe_resolution")

# ==========================================
# 9. PBR 변화의 주가 BPS 분해
# ==========================================

decomp = valid.loc[
    valid.initial_pbr.gt(0)
    & valid.final_pbr.gt(0)
    & valid.initial_close.gt(0)
    & valid.final_close.gt(0)
].copy()

decomp["initial_implied_bps"] = (
    decomp.initial_close
    / decomp.initial_pbr
)

decomp["final_implied_bps"] = (
    decomp.final_close
    / decomp.final_pbr
)

decomp["raw_price_change_pct"] = (
    decomp.final_close
    / decomp.initial_close-1
)*100

decomp["implied_bps_change_pct"] = (
    decomp.final_implied_bps
    / decomp.initial_implied_bps-1
)*100

decomp["log_pbr_change"] = np.log(
    decomp.final_pbr/decomp.initial_pbr
)

decomp["log_price_contribution"] = np.log(
    decomp.final_close/decomp.initial_close
)

decomp["log_bps_contribution"] = -np.log(
    decomp.final_implied_bps
    / decomp.initial_implied_bps
)

decomp["identity_error"] = (
    decomp.log_pbr_change
    - decomp.log_price_contribution
    - decomp.log_bps_contribution
)

decomp["price_return_difference"] = (
    decomp.raw_price_change_pct
    - decomp.cumulative_return
)

decomp["price_unit_change_candidate"] = (
    decomp.price_return_difference.abs().gt(10)
)

decomp_cols = [
    "code", "name", "pbr_status",
    "initial_pbr", "final_pbr",
    "initial_implied_bps",
    "final_implied_bps",
    "raw_price_change_pct",
    "implied_bps_change_pct",
    "cumulative_return",
    "log_pbr_change",
    "log_price_contribution",
    "log_bps_contribution",
    "price_return_difference",
    "price_unit_change_candidate",
    "identity_error"
]

show(
    "PBR 변화의 주가 BPS 분해",
    decomp[decomp_cols]
)

save(decomp, "pbr_decomposition")

print(
    "\n분해 항등식 최대 오차:",
    decomp.identity_error.abs().max()
)

# ==========================================
# 10. 분석 기간 중 PBR 1배 돌파 이력
# ==========================================

history = price.loc[
    price.pbr.gt(0)
].copy()

history["above_one"] = history.pbr.ge(1)

rows = []

for code, d in history.groupby("code"):

    d = d.sort_values("date")

    above = d.loc[d.above_one]

    recent = d.loc[
        d.date.ge(
            END-pd.Timedelta(days=90)
        )
    ]

    # 관측일 기준 연속 PBR 1배 이상
    streak_group = (
        d.above_one.ne(
            d.above_one.shift()
        )
    ).cumsum()

    streaks = d.loc[
        d.above_one
    ].groupby(streak_group).size()

    last_streak = 0

    for value in d.above_one.iloc[::-1]:

        if not value:
            break

        last_streak += 1

    rows.append({
        "code": code,
        "observed_days": len(d),
        "above_one_days": int(d.above_one.sum()),
        "above_one_share_pct":
            d.above_one.mean()*100,
        "ever_resolved": bool(len(above)),
        "first_above_one_date":
            above.date.min(),
        "last_above_one_date":
            above.date.max(),
        "maximum_pbr": d.pbr.max(),
        "max_above_one_streak":
            int(streaks.max()) if len(streaks) else 0,
        "last_above_one_streak": last_streak,
        "recent_90d_observations": len(recent),
        "recent_90d_above_one_pct":
            recent.above_one.mean()*100
            if len(recent) else np.nan
    })

persistence = pd.DataFrame(rows)

persistence = panel[[
    "code", "name", "pbr_status",
    "final_pbr", "last_observed_date"
]].merge(
    persistence, on="code", how="left"
)

show("PBR 1배 돌파 및 지속성", persistence)
save(persistence, "pbr_persistence")

# ==========================================
# 11. 전체 시장 1차 발표 비교
# ==========================================

market = pd.DataFrame([
    {
        "universe": "first_market",
        "initial_low_pbr": 1252,
        "resolved": 103,
        "retained": 1098,
        "unclassified": 51
    },
    {
        "universe": "cosmetics",
        "initial_low_pbr": len(panel),
        "resolved": resolved_n,
        "retained": retained_n,
        "unclassified": len(panel)-len(valid)
    }
])

market["resolution_share_all"] = (
    market.resolved
    / market.initial_low_pbr*100
)

market["resolution_share_valid"] = (
    market.resolved
    / (market.resolved+market.retained)*100
)

show("전체 시장 화장품 업종 해소율 비교", market)
save(market, "first_market_comparison")

# ==========================================
# 12. 분석 데이터 저장
# ==========================================

panel.to_parquet(
    D / "F5_3_stock_status_all.parquet",
    index=False
)

history.to_parquet(
    D / "F5_3_pbr_history.parquet",
    index=False
)

decomp.to_parquet(
    D / "F5_3_pbr_decomposition.parquet",
    index=False
)

print("\n===== F5-3 기본 분석 완료 =====")
print("초기 표본:", len(panel))
print("최종 유효 PBR:", len(valid))
print("저PBR 해소:", resolved_n)
print("저PBR 유지:", retained_n)
print("판단 불가:", len(panel)-len(valid))
print("PBR 분해 가능:", len(decomp))
print(
    "가격 단위 변화 점검 후보:",
    decomp.price_unit_change_candidate.sum()
)

print("\n===== 저장 결과물 =====")

for folder in [D, R]:

    for path in sorted(folder.glob("F5_3_*")):

        print(
            path.name,
            f"({path.stat().st_size/1024:.2f} KB)"
        )
