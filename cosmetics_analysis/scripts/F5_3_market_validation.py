
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"

END = pd.Timestamp("2026-09-02")

def normalize(s):
    return (
        s.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )

def save(df, name):
    df.to_csv(
        R / f"F5_3_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

# ==========================================
# 1. 전체 시장 상태 분류 통일
# ==========================================

market = pd.read_parquet(
    ROOT.parent /
    "financial_question5/step3_stock_status_all.parquet"
)

cosmetics = pd.read_parquet(
    D / "F5_3_stock_status_all.parquet"
)

market["code"] = normalize(market.code)
cosmetics["code"] = normalize(cosmetics.code)

status_map = {
    "저PBR 해소": "resolved",
    "저PBR 유지": "retained",
    "종료일 미관측": "missing",
    "종료일 PBR 비유효": "invalid"
}

market["original_pbr_status"] = market.pbr_status

market["pbr_status"] = (
    market.pbr_status.map(status_map)
)

assert market.pbr_status.notna().all()
assert market.code.is_unique
assert len(market) == 1252

print("===== 전체 시장 상태 분류 통일 =====")
print(market.pbr_status.value_counts())

# ==========================================
# 2. 종료일 실제 거래 여부
# ==========================================

price = pd.read_parquet(
    ROOT.parent /
    "corrected/price_trading_days.parquet",
    columns=["date", "code", "close", "volume"]
)

price["date"] = pd.to_datetime(price.date)
price["code"] = normalize(price.code)

end_price = price.loc[
    price.date.eq(END)
].copy()

traded_codes = set(
    end_price.loc[
        end_price.volume.gt(0)
        & end_price.close.gt(0),
        "code"
    ]
)

market["end_date_traded"] = (
    market.code.isin(traded_codes)
)

cosmetics["end_date_traded"] = (
    cosmetics.code.isin(traded_codes)
)

# 화장품 기업을 제외한 시장 비교군
market_ex_cosmetics = market.loc[
    ~market.code.isin(cosmetics.code)
].copy()

universes = {
    "market": market,
    "market_ex_cosmetics": market_ex_cosmetics,
    "cosmetics": cosmetics
}

# ==========================================
# 3. 동일 조건 해소율 비교
# ==========================================

rows = []

for universe, df in universes.items():

    conditions = {
        "all": df,
        "valid_pbr": df.loc[
            df.pbr_status.isin([
                "resolved", "retained"
            ])
        ],
        "end_date_traded": df.loc[
            df.end_date_traded
        ],
        "traded_valid_pbr": df.loc[
            df.end_date_traded
            & df.pbr_status.isin([
                "resolved", "retained"
            ])
        ]
    }

    for condition, d in conditions.items():

        a = d.loc[d.pbr_status.eq("resolved")]
        b = d.loc[d.pbr_status.eq("retained")]

        valid_n = len(a)+len(b)

        rows.append({
            "universe": universe,
            "condition": condition,
            "stocks": len(d),
            "resolved": len(a),
            "retained": len(b),
            "unclassified": len(d)-valid_n,
            "resolution_pct_all":
                len(a)/len(d)*100
                if len(d) else np.nan,
            "resolution_pct_valid":
                len(a)/valid_n*100
                if valid_n else np.nan,
            "resolved_mean_return":
                a.cumulative_return.mean(),
            "retained_mean_return":
                b.cumulative_return.mean(),
            "resolved_median_return":
                a.cumulative_return.median(),
            "retained_median_return":
                b.cumulative_return.median()
        })

comparison = pd.DataFrame(rows)

print("\n===== 전체 시장 동일 조건 비교 =====")
print(comparison.round(4).to_string(index=False))

save(
    comparison,
    "market_trading_matched_comparison"
)

# ==========================================
# 4. 독립 비교군 Fisher 검정
# ==========================================

rows = []

for condition in [
    "valid_pbr",
    "traded_valid_pbr"
]:

    a = comparison.loc[
        comparison.universe.eq("cosmetics")
        & comparison.condition.eq(condition)
    ].iloc[0]

    b = comparison.loc[
        comparison.universe.eq(
            "market_ex_cosmetics"
        )
        & comparison.condition.eq(condition)
    ].iloc[0]

    matrix = [
        [int(a.resolved), int(a.retained)],
        [int(b.resolved), int(b.retained)]
    ]

    odds, p = stats.fisher_exact(matrix)

    rows.append({
        "condition": condition,
        "cosmetics_resolved": a.resolved,
        "cosmetics_retained": a.retained,
        "market_resolved": b.resolved,
        "market_retained": b.retained,
        "cosmetics_resolution_pct":
            a.resolution_pct_valid,
        "market_resolution_pct":
            b.resolution_pct_valid,
        "gap_pp":
            a.resolution_pct_valid
            - b.resolution_pct_valid,
        "odds_ratio": odds,
        "fisher_p": p
    })

tests = pd.DataFrame(rows)

print("\n===== 해소율 차이 검정 =====")
print(tests.round(4).to_string(index=False))

save(tests, "market_resolution_fisher")

# ==========================================
# 5. 시장 거래 가능 여부별 상태
# ==========================================

table = pd.crosstab(
    market.pbr_status,
    market.end_date_traded
).reset_index()

print("\n===== 시장 거래 여부별 PBR 상태 =====")
print(table.to_string(index=False))

save(table, "market_trading_status_table")

# ==========================================
# 6. 사명 변경 기업 월별 PBR 통합
# ==========================================

history = pd.read_parquet(
    D / "F5_3_pbr_history.parquet"
)

history["code"] = normalize(history.code)
history["date"] = pd.to_datetime(history.date)

name_map = (
    cosmetics.set_index("code")["name"].to_dict()
)

history["original_name"] = history["name"]
history["name"] = history.code.map(name_map)

history["month"] = (
    history.date.dt.to_period("M").astype(str)
)

monthly = (
    history.sort_values(["code", "date"])
    .drop_duplicates(
        ["code", "month"],
        keep="last"
    )
    .copy()
)

monthly["implied_bps"] = (
    monthly.close/monthly.pbr
)

save(monthly, "monthly_pbr_history")

selected_codes = [
    "082660", "025620", "318160",
    "032940", "024720", "052260",
    "252500"
]

selected = monthly.loc[
    monthly.code.isin(selected_codes)
]

pivot = selected.pivot(
    index="month",
    columns="code",
    values="pbr"
)

pivot = pivot.rename(
    columns=name_map
).reset_index()

print("\n===== 사명 변경 통합 월별 PBR =====")
print(pivot.round(4).to_string(index=False))

save(pivot, "selected_monthly_pbr")

print("\n===== F5-3 비교 및 사명 통합 완료 =====")

for name in [
    "market_trading_matched_comparison",
    "market_resolution_fisher",
    "market_trading_status_table",
    "monthly_pbr_history",
    "selected_monthly_pbr"
]:
    path = R / f"F5_3_{name}.csv"
    print(
        path.name,
        f"({path.stat().st_size/1024:.2f} KB)"
    )
