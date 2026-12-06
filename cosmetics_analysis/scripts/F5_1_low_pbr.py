
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

PREFERRED = ["002795", "00279K", "051905", "090435"]

def save(df, name):
    df.to_csv(
        R / f"F5_1_{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

def show(title, df):
    print("\n=====", title, "=====")
    print(df.round(4).to_string(index=False))

def numeric(s):
    return pd.to_numeric(
        s.astype(str)
         .str.replace(",", "", regex=False)
         .str.replace("%", "", regex=False),
        errors="coerce"
    )

# ==========================================
# 1. 주가 및 재무제표 자료
# ==========================================

price = pd.read_parquet(
    D / "cosmetics_price_history.parquet"
)

fin = pd.read_parquet(
    D / "cosmetics_financial.parquet"
)

for df in [price, fin]:
    df["code"] = df.code.astype(str).str.zfill(6)

price["date"] = pd.to_datetime(price.date)
fin["date"] = pd.to_datetime(fin.date)

price = price.sort_values(
    ["date", "code", "folder_date"]
).drop_duplicates(
    ["date", "code"], keep="last"
)

for col in ["pbr", "close", "mktcap_100mn"]:
    price[col] = numeric(price[col])

# ==========================================
# 2. 초기 화장품 업종 표본
# ==========================================

baseline = price.loc[
    price.date.eq(BASE)
    & price.sector.eq("화장품")
].copy()

baseline["preferred"] = baseline.code.isin(PREFERRED)

baseline["pbr_status"] = np.select(
    [
        baseline.preferred,
        baseline.pbr.isna(),
        baseline.pbr.le(0),
        baseline.close.isna() | baseline.close.le(0),
        baseline.pbr.lt(1)
    ],
    [
        "preferred",
        "missing_pbr",
        "nonpositive_pbr",
        "invalid_price",
        "low_pbr"
    ],
    default="normal_pbr"
)

selection = baseline.groupby(
    "pbr_status"
).size().reset_index(name="stocks")

show("초기 표본 분류", selection)
save(selection, "sample_selection")
save(baseline, "baseline_all")

sample = baseline.loc[
    baseline.pbr_status.isin(
        ["low_pbr", "normal_pbr"]
    )
].copy()

sample["pbr_group"] = sample.pbr_status

low = sample[sample.pbr_group == "low_pbr"]

print("\n===== 초기 저PBR 현황 =====")
print("초기 화장품 종목:", len(baseline))
print("유효 PBR 종목:", len(sample))
print("저PBR 종목:", len(low))
print("일반 PBR 종목:", len(sample)-len(low))
print("저PBR 비중:", round(len(low)/len(sample)*100, 4), "%")

# ==========================================
# 3. PBR 분포
# ==========================================

desc = sample.pbr.describe(
    percentiles=[.05, .10, .25, .50, .75, .90, .95]
).reset_index()

desc.columns = ["statistic", "pbr"]

show("초기 PBR 분포", desc)
save(desc, "pbr_descriptive")

sample["pbr_band"] = pd.cut(
    sample.pbr,
    bins=[0, .25, .5, .75, 1, 2, 3, 5, np.inf],
    labels=[
        "0~0.25", "0.25~0.5",
        "0.5~0.75", "0.75~1",
        "1~2", "2~3", "3~5", "5 이상"
    ],
    right=False
)

bands = sample.groupby(
    "pbr_band", observed=False
).size().reset_index(name="stocks")

bands["share_pct"] = bands.stocks / len(sample)*100

show("PBR 구간별 종목 수", bands)
save(bands, "pbr_distribution")

# ==========================================
# 4. 초기 확정 연간 재무제표 추출
# ==========================================

fin_base = fin.loc[
    fin.date.le(BASE)
    & fin.code.isin(sample.code)
].copy()

rows = []

for slot in range(1, 5):

    fields = {
        f"annual_period_{slot}": "period",
        f"annual_basis_{slot}": "basis",
        f"annual_estimate_{slot}": "is_estimate",
        f"annual_ROE(지배주주)_{slot}": "roe",
        f"annual_영업이익률_{slot}": "operating_margin",
        f"annual_부채비율_{slot}": "debt_ratio",
        f"annual_영업이익_{slot}": "operating_profit",
        f"annual_매출액_{slot}": "revenue"
    }

    available = {
        k: v for k, v in fields.items()
        if k in fin_base.columns
    }

    required = [
        f"annual_period_{slot}",
        f"annual_basis_{slot}",
        f"annual_estimate_{slot}"
    ]

    if not all(c in available for c in required):
        continue

    d = fin_base[
        ["code", "date"] + list(available)
    ].rename(columns=available).copy()

    d["slot"] = slot
    rows.append(d)

annual = pd.concat(rows, ignore_index=True)

annual["period_date"] = pd.to_datetime(
    annual.period.astype(str)
    .str.extract(r"(\d{4}[./-]\d{1,2})")[0]
    .str.replace(".", "-", regex=False)
    .str.replace("/", "-", regex=False),
    format="%Y-%m",
    errors="coerce"
) + pd.offsets.MonthEnd(0)

estimate_text = (
    annual.is_estimate.astype(str)
    .str.strip().str.lower()
)

confirmed = estimate_text.isin(
    ["false", "0", "0.0", "n", "no", "확정"]
)

print("\n===== 재무제표 추정치 표시 확인 =====")
print(estimate_text.value_counts(dropna=False))

annual = annual.loc[
    confirmed
    & annual.period_date.le(BASE)
].copy()

metrics = [
    "roe", "operating_margin",
    "debt_ratio", "operating_profit", "revenue"
]

for col in metrics:
    if col not in annual:
        annual[col] = np.nan
    annual[col] = numeric(annual[col])

annual["consolidated"] = (
    annual.basis.astype(str).str.contains("연결")
).astype(int)

annual = annual.sort_values(
    ["code", "period_date", "consolidated", "date"],
    ascending=[True, False, False, False]
)

annual_latest = annual.drop_duplicates(
    "code", keep="first"
)

panel = sample.merge(
    annual_latest[
        ["code", "period", "basis", "period_date"]
        + metrics
    ],
    on="code",
    how="left",
    validate="one_to_one"
)

panel["roe_group"] = np.select(
    [
        panel.roe.gt(0),
        panel.roe.lt(0),
        panel.roe.eq(0)
    ],
    ["positive", "negative", "zero"],
    default="missing"
)

panel["implied_bps"] = panel.close / panel.pbr

# ==========================================
# 5. 저PBR 기업과 일반 기업 비교
# ==========================================

rows = []

for group, d in panel.groupby("pbr_group"):

    row = {
        "pbr_group": group,
        "stocks": len(d),
        "share_pct": len(d)/len(panel)*100,
        "positive_roe": d.roe.gt(0).sum(),
        "negative_roe": d.roe.lt(0).sum(),
        "zero_roe": d.roe.eq(0).sum(),
        "missing_roe": d.roe.isna().sum()
    }

    for metric in [
        "pbr", "roe", "operating_margin",
        "debt_ratio", "mktcap_100mn"
    ]:

        row[f"{metric}_n"] = d[metric].notna().sum()
        row[f"{metric}_mean"] = d[metric].mean()
        row[f"{metric}_median"] = d[metric].median()

    rows.append(row)

group_summary = pd.DataFrame(rows)

show("저PBR 일반PBR 기업 비교", group_summary)
save(group_summary, "group_summary")

roe_table = pd.crosstab(
    panel.pbr_group,
    panel.roe_group
).reset_index()

show("PBR 집단별 ROE 부호", roe_table)
save(roe_table, "roe_distribution")

# ==========================================
# 6. 초기 저PBR 종목 전체 목록
# ==========================================

cols = [
    "code", "name", "pbr", "close",
    "roe", "roe_group",
    "operating_margin", "debt_ratio",
    "mktcap_100mn", "period", "basis"
]

low_stocks = panel.loc[
    panel.pbr_group.eq("low_pbr"), cols
].sort_values("pbr")

show("초기 저PBR 종목 전체", low_stocks)
save(low_stocks, "low_pbr_stocks")

show(
    "초기 PBR 상위 10개 종목",
    panel.nlargest(10, "pbr")[cols]
)

# ==========================================
# 7. 저PBR 비중의 시간적 변화
# ==========================================

history = price.loc[
    price.date.between(BASE, END)
    & price.code.isin(
        baseline.loc[~baseline.preferred, "code"]
    )
].copy()

history["valid_pbr"] = (
    history.pbr.gt(0)
    & history.close.gt(0)
)

history["low_pbr"] = (
    history.valid_pbr
    & history.pbr.lt(1)
)

trend = history.groupby("date").agg(
    observed_stocks=("code", "nunique"),
    valid_pbr_stocks=("valid_pbr", "sum"),
    low_pbr_stocks=("low_pbr", "sum")
).reset_index()

trend["low_pbr_share_pct"] = (
    trend.low_pbr_stocks
    / trend.valid_pbr_stocks.replace(0, np.nan)
    * 100
)

trend["month"] = trend.date.dt.to_period("M").astype(str)

monthly = trend.sort_values("date").groupby(
    "month"
).tail(1).reset_index(drop=True)

show("월말 저PBR 종목 수 및 비중", monthly)

save(trend, "daily_low_pbr_trend")
save(monthly, "monthly_low_pbr_trend")

# ==========================================
# 8. 전체 시장과 화장품 업종 비교
# ==========================================

market_compare = pd.DataFrame([
    {
        "universe": "first_market",
        "valid_pbr_stocks": 2612,
        "low_pbr_stocks": 1252
    },
    {
        "universe": "cosmetics",
        "valid_pbr_stocks": len(panel),
        "low_pbr_stocks": len(low_stocks)
    }
])

market_compare["low_pbr_share_pct"] = (
    market_compare.low_pbr_stocks
    / market_compare.valid_pbr_stocks * 100
)

show("전체 시장과 화장품 업종 비교", market_compare)
save(market_compare, "first_market_comparison")

# ==========================================
# 9. 분석 자료 저장
# ==========================================

panel.to_parquet(
    D / "F5_1_baseline_pbr_panel.parquet",
    index=False
)

panel.loc[
    panel.pbr_group.eq("low_pbr")
].to_parquet(
    D / "F5_1_low_pbr_stocks.parquet",
    index=False
)

trend.to_parquet(
    D / "F5_1_daily_pbr_trend.parquet",
    index=False
)

print("\n===== F5-1 기본 분석 완료 =====")

print("초기 유효 표본:", len(panel))
print("저PBR 종목:", len(low_stocks))
print("ROE 확보:", panel.roe.notna().sum())
print("ROE 누락:", panel.roe.isna().sum())

print("\n===== 저장 결과물 =====")

for folder in [D, R]:
    for path in sorted(folder.glob("F5_1_*")):
        print(
            path.name,
            f"({path.stat().st_size/1024:.2f} KB)"
        )
