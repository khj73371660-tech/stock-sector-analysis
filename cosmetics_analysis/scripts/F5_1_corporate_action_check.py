
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, mannwhitneyu

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

def save(df, name):
    df.to_csv(
        R / f"F5_1_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

def show(title, df):
    print("\n=====", title, "=====")
    print(df.round(4).to_string(index=False))

price = pd.read_parquet(
    D / "cosmetics_price_history.parquet"
)

panel = pd.read_parquet(
    D / "F5_1_baseline_pbr_panel.parquet"
)

baseline = pd.read_csv(
    R / "F5_1_baseline_all.csv",
    dtype={"code": str}
)

for df in [price, panel, baseline]:
    df["code"] = df.code.astype(str).str.zfill(6)

price["date"] = pd.to_datetime(price.date)

price = price.sort_values(
    ["code", "date", "folder_date"]
).drop_duplicates(
    ["code", "date"], keep="last"
)

for col in [
    "close", "prev_close", "pbr",
    "volume", "mktcap_100mn"
]:
    price[col] = pd.to_numeric(
        price[col], errors="coerce"
    )

codes = baseline.loc[
    baseline.pbr_status.ne("preferred"), "code"
]

history = price.loc[
    price.code.isin(codes)
    & price.date.between(BASE, END)
].copy()

history = history.sort_values(
    ["code", "date"]
).reset_index(drop=True)

# ==========================================
# 1. 주가, BPS, 시가총액 변화 계산
# ==========================================

history["valid_pbr"] = (
    history.pbr.gt(0)
    & history.close.gt(0)
)

history["low_pbr"] = (
    history.valid_pbr & history.pbr.lt(1)
)

history["implied_bps"] = np.where(
    history.valid_pbr,
    history.close/history.pbr,
    np.nan
)

# 시가총액 단위: 억원
# 역산 주식 수는 시가총액 반올림 오차 포함

history["implied_shares"] = np.where(
    history.close.gt(0)
    & history.mktcap_100mn.gt(0),
    history.mktcap_100mn*1e8/history.close,
    np.nan
)

g = history.groupby("code")

history["previous_date"] = g.date.shift()

history["calendar_gap"] = (
    history.date-history.previous_date
).dt.days

for col in [
    "close", "pbr", "implied_bps",
    "implied_shares", "mktcap_100mn"
]:

    old = g[col].shift()

    history[f"{col}_ratio"] = (
        history[col]/old.where(old.gt(0))
    )

    history[f"{col}_change_pct"] = (
        history[f"{col}_ratio"]-1
    )*100

history["previous_observed_close"] = (
    g.close.shift()
)

history["reference_price_ratio"] = (
    history.prev_close
    / history.previous_observed_close.where(
        history.previous_observed_close.gt(0)
    )
)

history["reference_return_pct"] = np.where(
    history.prev_close.gt(0)
    & history.close.gt(0),
    (history.close/history.prev_close-1)*100,
    np.nan
)

# ==========================================
# 2. 기업행위 및 자료 불연속 후보 탐색
# ==========================================

history["share_jump"] = (
    history.implied_shares_ratio.gt(1.5)
    | history.implied_shares_ratio.lt(2/3)
)

history["bps_jump"] = (
    history.implied_bps_ratio.gt(1.5)
    | history.implied_bps_ratio.lt(2/3)
)

history["reference_jump"] = (
    history.reference_price_ratio.gt(1.2)
    | history.reference_price_ratio.lt(.8)
)

history["candidate"] = (
    history.share_jump
    | history.bps_jump
    | history.reference_jump
)

event_cols = [
    "date", "previous_date", "code", "name",
    "calendar_gap",
    "close", "prev_close",
    "previous_observed_close",
    "pbr", "implied_bps",
    "implied_shares", "mktcap_100mn",
    "close_change_pct", "pbr_change_pct",
    "implied_bps_change_pct",
    "implied_shares_change_pct",
    "mktcap_100mn_change_pct",
    "reference_return_pct",
    "reference_price_ratio",
    "share_jump", "bps_jump",
    "reference_jump"
]

events = history.loc[
    history.candidate, event_cols
].copy()

save(events, "corporate_action_candidates")

event_summary = events.groupby(
    ["code", "name"]
).agg(
    candidate_days=("date", "nunique"),
    share_jump_days=("share_jump", "sum"),
    bps_jump_days=("bps_jump", "sum"),
    reference_jump_days=("reference_jump", "sum")
).reset_index().sort_values(
    "candidate_days", ascending=False
)

show("기업행위 및 자료 불연속 후보", event_summary)
save(event_summary, "corporate_action_summary")

# ==========================================
# 3. 주요 기업 집중 점검
# ==========================================

case_codes = [
    "227610",  # 아우딘퓨쳐스
    "406820",  # 뷰티스킨
    "900310",  # 컬러레이
    "900300",  # 오가닉티코스메틱
    "025620",  # 제이준코스메틱
    "082660",  # 코스나인
    "244460",  # 올리패스
    "278470"   # 에이피알
]

case_history = history.loc[
    history.code.isin(case_codes)
].copy()

save(
    case_history,
    "corporate_action_case_history"
)

case_events = events.loc[
    events.code.isin(case_codes)
].copy()

show(
    "주요 기업의 기업행위 후보 날짜",
    case_events[[
        "date", "name", "close",
        "pbr", "close_change_pct",
        "implied_bps_change_pct",
        "implied_shares_change_pct",
        "mktcap_100mn_change_pct",
        "reference_return_pct"
    ]]
)

save(case_events, "corporate_action_case_events")

# ==========================================
# 4. 아우딘퓨쳐스 및 뷰티스킨 집중 구간
# ==========================================

focus = history.loc[
    history.code.isin(["227610", "406820"])
    & history.date.between(
        "2026-04-01", "2026-07-31"
    )
].copy()

save(focus, "corporate_action_focus_history")

focus_cols = [
    "date", "name", "close", "prev_close",
    "pbr", "implied_bps", "implied_shares",
    "mktcap_100mn", "volume",
    "close_change_pct",
    "implied_bps_change_pct",
    "implied_shares_change_pct",
    "reference_return_pct"
]

for code in ["227610", "406820"]:

    d = focus.loc[focus.code.eq(code)].copy()

    print("\n===== 집중 점검:", code, "=====")

    if d.empty:
        print("관측 자료 없음")
        continue

    d["month"] = d.date.dt.to_period("M")

    selected = (
        d.candidate
        | d.date.isin(
            d.groupby("month").date.min()
        )
        | d.date.isin(
            d.groupby("month").date.max()
        )
    )

    print(
        d.loc[selected, focus_cols]
        .round(4).to_string(index=False)
    )

# ==========================================
# 5. 주요 구간 PBR 변화 재검토
# ==========================================

periods = [
    ("2024_november", "2024-10-31", "2024-11-29"),
    ("2026_first_half", "2025-12-30", "2026-06-30"),
    ("2026_june", "2026-05-27", "2026-06-30"),
    ("full_period", "2024-04-16", "2026-09-02")
]

rows = []

for label, start, end in periods:

    a = history.loc[
        history.date.eq(pd.Timestamp(start))
        & history.valid_pbr
    ]

    b = history.loc[
        history.date.eq(pd.Timestamp(end))
        & history.valid_pbr
    ]

    cols = [
        "code", "name", "close", "pbr",
        "implied_bps", "implied_shares",
        "mktcap_100mn", "low_pbr"
    ]

    d = a[cols].merge(
        b[cols], on="code",
        suffixes=("_start", "_end")
    )

    d["period"] = label

    d["transition"] = np.select(
        [
            ~d.low_pbr_start & d.low_pbr_end,
            d.low_pbr_start & ~d.low_pbr_end,
            d.low_pbr_start & d.low_pbr_end
        ],
        [
            "entered_low_pbr",
            "exited_low_pbr",
            "remained_low_pbr"
        ],
        default="remained_normal_pbr"
    )

    d["log_pbr_change"] = np.log(
        d.pbr_end/d.pbr_start
    )

    d["log_price_change"] = np.log(
        d.close_end/d.close_start
    )

    d["log_bps_change"] = np.log(
        d.implied_bps_end/d.implied_bps_start
    )

    d["log_market_cap_change"] = np.log(
        d.mktcap_100mn_end.where(
            d.mktcap_100mn_end.gt(0)
        )
        / d.mktcap_100mn_start.where(
            d.mktcap_100mn_start.gt(0)
        )
    )

    d["log_share_change"] = np.log(
        d.implied_shares_end/d.implied_shares_start
    )

    # 역산 총자본 변화:
    # 시가총액 / PBR
    d["log_implied_equity_change"] = (
        d.log_market_cap_change
        - d.log_pbr_change
    )

    during = history.loc[
        history.date.gt(pd.Timestamp(start))
        & history.date.le(pd.Timestamp(end))
    ]

    flags = during.groupby("code").agg(
        share_jump_days=("share_jump", "sum"),
        bps_jump_days=("bps_jump", "sum"),
        reference_jump_days=("reference_jump", "sum")
    ).reset_index()

    d = d.merge(flags, on="code", how="left")

    d["corporate_action_flag"] = (
        d.share_jump_days.gt(0)
        | d.reference_jump_days.gt(0)
    )

    d["known_action_case"] = d.code.isin(
        ["227610", "406820"]
    )

    rows.append(d)

decomp = pd.concat(rows, ignore_index=True)

save(decomp, "corporate_action_decomposition")

changed = decomp.loc[
    decomp.transition.isin([
        "entered_low_pbr", "exited_low_pbr"
    ])
].copy()

show(
    "저PBR 진입 및 이탈 기업의 총자본 기준 분해",
    changed[[
        "period", "name_end",
        "pbr_start", "pbr_end",
        "transition",
        "log_pbr_change",
        "log_market_cap_change",
        "log_implied_equity_change",
        "log_share_change",
        "corporate_action_flag",
        "known_action_case"
    ]]
)

save(changed, "corporate_action_changed_stocks")

# ==========================================
# 6. 특이 기업 제외 저PBR 비중 민감도
# ==========================================

flagged_codes = events.loc[
    events.share_jump | events.reference_jump,
    "code"
].unique()

scenarios = {
    "all": [],
    "exclude_audin": ["227610"],
    "exclude_beautyskin": ["406820"],
    "exclude_two_known_action_cases": [
        "227610", "406820"
    ],
    "exclude_two_chinese_companies": [
        "900300", "900310"
    ],
    "exclude_cosnine_olipass": [
        "082660", "244460"
    ],
    "exclude_six_special_cases": [
        "227610", "406820",
        "900300", "900310",
        "082660", "244460"
    ],
    "exclude_all_share_reference_jump_candidates":
        list(flagged_codes)
}

rows = []
trends = []

for label, excluded in scenarios.items():

    d = history.loc[
        ~history.code.isin(excluded)
    ].copy()

    trend = d.groupby("date").agg(
        observed_stocks=("code", "nunique"),
        valid_stocks=("valid_pbr", "sum"),
        low_stocks=("low_pbr", "sum")
    ).reset_index()

    trend["share_pct"] = (
        trend.low_stocks
        / trend.valid_stocks.replace(0, np.nan)*100
    )

    trend["scenario"] = label
    trends.append(trend)

    # 시작일과 종료일 모두 유효한 동일 기업
    a = d.loc[
        d.date.eq(BASE) & d.valid_pbr
    ]

    b = d.loc[
        d.date.eq(END) & d.valid_pbr
    ]

    common = a[["code", "low_pbr"]].merge(
        b[["code", "low_pbr"]],
        on="code",
        suffixes=("_start", "_end")
    )

    n = len(common)

    start_share = (
        common.low_pbr_start.mean()*100
        if n else np.nan
    )

    end_share = (
        common.low_pbr_end.mean()*100
        if n else np.nan
    )

    rows.append({
        "scenario": label,
        "excluded_stocks": len(excluded),
        "common_valid_stocks": n,
        "initial_low_stocks":
            common.low_pbr_start.sum(),
        "final_low_stocks":
            common.low_pbr_end.sum(),
        "initial_share_pct": start_share,
        "final_share_pct": end_share,
        "share_change_pp": end_share-start_share,
        "entered_low": (
            ~common.low_pbr_start
            & common.low_pbr_end
        ).sum(),
        "exited_low": (
            common.low_pbr_start
            & ~common.low_pbr_end
        ).sum()
    })

sensitivity = pd.DataFrame(rows)

show("기업행위 후보 제외 저PBR 비중 민감도", sensitivity)

save(sensitivity, "corporate_action_sensitivity")

save(
    pd.concat(trends, ignore_index=True),
    "corporate_action_trend_sensitivity"
)

# ==========================================
# 7. 부채비율 차이 민감도
# ==========================================

rows = []

for label, excluded in scenarios.items():

    d = panel.loc[
        ~panel.code.isin(excluded)
    ]

    l = d.loc[
        d.pbr_group.eq("low_pbr"), "debt_ratio"
    ].dropna()

    h = d.loc[
        d.pbr_group.eq("normal_pbr"), "debt_ratio"
    ].dropna()

    if len(l) < 2 or len(h) < 2:
        continue

    rows.append({
        "scenario": label,
        "low_n": len(l),
        "normal_n": len(h),
        "low_mean_debt": l.mean(),
        "normal_mean_debt": h.mean(),
        "mean_gap": l.mean()-h.mean(),
        "median_gap": l.median()-h.median(),
        "welch_p": ttest_ind(
            l, h, equal_var=False
        ).pvalue,
        "mannwhitney_p": mannwhitneyu(
            l, h, alternative="two-sided"
        ).pvalue
    })

debt_test = pd.DataFrame(rows)

show("기업행위 후보 제외 부채비율 비교", debt_test)
save(debt_test, "corporate_action_debt_sensitivity")

# ==========================================
# 8. 수익률 집중도 민감도
# ==========================================

returns = pd.read_csv(
    R / "F5_1_return_concentration_stocks.csv",
    dtype={"code": str}
)

rows = []

for label, excluded in scenarios.items():

    d = returns.loc[
        ~returns.code.isin(excluded)
    ].copy()

    if d.empty:
        continue

    for top in [0, 5]:

        sub = d.sort_values(
            "fixed_weight_contribution",
            ascending=False
        ).iloc[top:].copy()

        if sub.empty:
            continue

        w = (
            sub.mktcap_100mn
            / sub.mktcap_100mn.sum()
        )

        rows.append({
            "scenario": label,
            "excluded_top_contributors": top,
            "stocks": len(sub),
            "mean_return": sub.cumulative_return.mean(),
            "median_return":
                sub.cumulative_return.median(),
            "fixed_cap_weighted_return": (
                w*sub.cumulative_return
            ).sum(),
            "positive_return_pct": (
                sub.cumulative_return.gt(0).mean()*100
            )
        })

concentration = pd.DataFrame(rows)

show("기업행위 후보 제외 수익률 집중도", concentration)

save(
    concentration,
    "corporate_action_return_sensitivity"
)

# ==========================================
# 9. 분석 자료 저장
# ==========================================

history.to_parquet(
    D / "F5_1_corporate_action_panel.parquet",
    index=False
)

print("\n===== 기업행위 추가 검증 완료 =====")
print("전체 관측 행:", len(history))
print("기업행위 및 불연속 후보 행:", len(events))
print("주식 수 및 기준가격 급변 후보 기업:",
      len(flagged_codes))

print("\n===== 저장 결과물 =====")

for folder in [D, R]:
    for path in sorted(
        folder.glob("F5_1_corporate_action*")
    ):
        print(
            path.name,
            f"({path.stat().st_size/1024:.2f} KB)"
        )
