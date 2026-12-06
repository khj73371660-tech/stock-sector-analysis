
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path.home() / "stock_project/cosmetics_analysis"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

START = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

MIN_DAYS = 60
MAX_RETURN = 0.30

PREFERRED = [
    "002795", "00279K",
    "051905", "090435"
]

# ==========================================
# 1. 기존 데이터 불러오기
# ==========================================

price = pd.read_parquet(
    DATA / "cosmetics_price_history.parquet"
)

financial = pd.read_parquet(
    DATA / "cosmetics_financial.parquet"
)

price["code"] = price["code"].astype(str).str.zfill(6)
financial["code"] = financial["code"].astype(str).str.zfill(6)

price["date"] = pd.to_datetime(price["date"])
financial["folder_date"] = pd.to_datetime(
    financial["folder_date"]
)

print("===== 분석 자료 =====")
print("주가 데이터:", len(price))
print("재무 데이터:", len(financial))

# ==========================================
# 2. 초기 화장품 업종 종목 선정
# ==========================================

baseline = price.loc[
    (price["date"] == START)
    & (price["sector"] == "화장품")
].copy()

baseline = baseline.drop_duplicates("code")

print("\n===== 초기 분석 대상 =====")
print("초기 화장품 종목:", len(baseline))

baseline = baseline.loc[
    ~baseline["code"].isin(PREFERRED)
].copy()

print("우선주 제외 후:", len(baseline))

codes = set(baseline["code"])

# ==========================================
# 3. 초기 시점 부채비율 추출
# ==========================================

fin = financial.loc[
    financial["code"].isin(codes)
    & (financial["folder_date"] <= START)
].copy()

records = []

def to_number(value):
    try:
        value = str(value).replace(",", "")
        value = value.replace("%", "").strip()
        return float(value)
    except (ValueError, TypeError):
        return np.nan

for slot in range(1, 5):

    period_col = f"annual_period_{slot}"
    basis_col = f"annual_basis_{slot}"
    estimate_col = f"annual_estimate_{slot}"
    debt_col = f"annual_부채비율_{slot}"

    required = [
        period_col, basis_col,
        estimate_col, debt_col
    ]

    if not all(c in fin.columns for c in required):
        raise KeyError(
            f"재무제표 열 확인 필요: {required}"
        )

    temp = fin[
        ["code", "folder_date"] + required
    ].copy()

    temp.columns = [
        "code",
        "financial_date",
        "period",
        "basis",
        "is_estimate",
        "debt_ratio"
    ]

    temp["slot"] = slot

    records.append(temp)

debt = pd.concat(records, ignore_index=True)

debt["debt_ratio"] = debt["debt_ratio"].map(
    to_number
)

debt["period"] = debt["period"].astype(str)

estimate_flag = (
    debt["is_estimate"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "1.0", "e", "y", "yes"])
)

estimate_period = debt["period"].str.contains(
    r"\(E\)|추정",
    case=False,
    regex=True,
    na=False
)

debt["period_date"] = pd.to_datetime(
    debt["period"].str.extract(
        r"(\d{4}[./-]\d{1,2})"
    )[0].str.replace(
        r"[./]", "-", regex=True
    ),
    format="%Y-%m",
    errors="coerce"
) + pd.offsets.MonthEnd(0)

debt = debt.loc[
    ~estimate_flag
    & ~estimate_period
    & debt["period_date"].notna()
    & (debt["period_date"] <= START)
].copy()

debt["connected"] = (
    debt["basis"]
    .astype(str)
    .str.contains("연결", na=False)
    .astype(int)
)

# 최신 확정 연간 실적 우선
# 동일 회계기간에서는 연결 기준 우선

debt = debt.sort_values(
    [
        "code",
        "period_date",
        "connected",
        "financial_date"
    ],
    ascending=[True, False, False, False]
)

debt = debt.drop_duplicates(
    "code", keep="first"
)

debt = baseline[["code", "name"]].merge(
    debt,
    on="code",
    how="left"
)

debt["debt_status"] = np.select(
    [
        debt["debt_ratio"].isna(),
        debt["debt_ratio"] < 0
    ],
    [
        "missing",
        "negative"
    ],
    default="valid"
)

print("\n===== 부채비율 관측 상태 =====")
print(debt["debt_status"].value_counts())

print("\n===== 사용 재무제표 기간 =====")
print(debt["period"].value_counts(dropna=False))

print("\n===== 사용 재무제표 기준 =====")
print(debt["basis"].value_counts(dropna=False))

debt.to_csv(
    RESULTS / "F4_1_baseline_debt_all.csv",
    index=False,
    encoding="utf-8-sig"
)

valid_debt = debt.loc[
    debt["debt_status"] == "valid"
].copy()

# ==========================================
# 4. 일별 수익률 계산
# ==========================================

p = price.loc[
    price["code"].isin(valid_debt["code"])
    & (price["date"] > START)
    & (price["date"] <= END)
].copy()

p = p.sort_values(["code", "date"])

p = p.drop_duplicates(
    ["code", "date"], keep="last"
)

for col in ["close", "prev_close", "volume"]:
    p[col] = pd.to_numeric(
        p[col], errors="coerce"
    )

p["daily_return"] = (
    p["close"] / p["prev_close"] - 1
)

p["valid_price"] = (
    (p["close"] > 0)
    & (p["prev_close"] > 0)
    & (p["volume"] > 0)
    & np.isfinite(p["daily_return"])
)

p["extreme_return"] = (
    p["valid_price"]
    & (p["daily_return"].abs() > MAX_RETURN)
)

p["valid_return"] = (
    p["valid_price"]
    & ~p["extreme_return"]
)

print("\n===== 일별 수익률 처리 =====")
print("전체 주가 행:", len(p))
print("유효 가격 행:", p["valid_price"].sum())
print("극단 수익률:", p["extreme_return"].sum())
print("최종 유효 수익률:", p["valid_return"].sum())

extreme = p.loc[p["extreme_return"]].copy()

extreme.to_csv(
    RESULTS / "F4_1_extreme_returns.csv",
    index=False,
    encoding="utf-8-sig"
)

returns = p.loc[p["valid_return"]].copy()

# ==========================================
# 5. 종목별 변동성 계산
# ==========================================

vol = returns.groupby("code").agg(
    trading_days=("daily_return", "size"),
    first_return_date=("date", "min"),
    last_return_date=("date", "max"),
    daily_mean_return=("daily_return", "mean"),
    daily_std=("daily_return", "std"),
    max_daily_return=("daily_return", "max"),
    min_daily_return=("daily_return", "min"),
    mean_abs_return=(
        "daily_return",
        lambda x: x.abs().mean()
    ),
    cumulative_return=(
        "daily_return",
        lambda x: ((1 + x).prod() - 1) * 100
    )
).reset_index()

vol["annualized_volatility"] = (
    vol["daily_std"] * np.sqrt(252) * 100
)

vol["daily_volatility_pct"] = (
    vol["daily_std"] * 100
)

vol["mean_abs_return_pct"] = (
    vol["mean_abs_return"] * 100
)

panel = valid_debt.merge(
    vol,
    on="code",
    how="left"
)

panel["analysis_status"] = np.where(
    panel["trading_days"].fillna(0) >= MIN_DAYS,
    "included",
    "insufficient_trading_days"
)

panel.to_csv(
    RESULTS / "F4_1_sample_selection.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 최종 표본 선정 =====")
print(panel["analysis_status"].value_counts())

sample = panel.loc[
    panel["analysis_status"] == "included"
].copy()

if len(sample) < 3:
    raise ValueError("유효 분석 표본 부족")

# ==========================================
# 6. 부채비율과 변동성 분포
# ==========================================

print("\n===== 최종 분석 표본 =====")
print("종목 수:", len(sample))

summary = sample[
    [
        "debt_ratio",
        "annualized_volatility",
        "trading_days",
        "cumulative_return"
    ]
].describe().T

print(summary.round(4).to_string())

summary.to_csv(
    RESULTS / "F4_1_descriptive_statistics.csv",
    encoding="utf-8-sig"
)

# ==========================================
# 7. 상관관계 분석
# ==========================================

x = sample["debt_ratio"]
y = sample["annualized_volatility"]

pearson = pearsonr(x, y)
spearman = spearmanr(x, y)

correlations = pd.DataFrame([
    {
        "method": "Pearson",
        "n": len(sample),
        "correlation": pearson.statistic,
        "p_value": pearson.pvalue
    },
    {
        "method": "Spearman",
        "n": len(sample),
        "correlation": spearman.statistic,
        "p_value": spearman.pvalue
    }
])

print("\n===== 부채비율과 변동성 상관관계 =====")
print(correlations.round(6).to_string(index=False))

correlations.to_csv(
    RESULTS / "F4_1_correlations.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 8. 고부채 / 저부채 집단 비교
# ==========================================

median_debt = sample["debt_ratio"].median()

sample["debt_group"] = np.where(
    sample["debt_ratio"] >= median_debt,
    "high_debt",
    "low_debt"
)

group_summary = sample.groupby(
    "debt_group"
).agg(
    stocks=("code", "size"),
    mean_debt=("debt_ratio", "mean"),
    median_debt=("debt_ratio", "median"),
    mean_volatility=("annualized_volatility", "mean"),
    median_volatility=("annualized_volatility", "median"),
    std_volatility=("annualized_volatility", "std"),
    mean_return=("cumulative_return", "mean"),
    median_return=("cumulative_return", "median")
).reset_index()

print("\n===== 부채비율 중앙값 =====")
print(round(median_debt, 4), "%")

print("\n===== 고부채 / 저부채 집단 비교 =====")
print(group_summary.round(4).to_string(index=False))

group_summary.to_csv(
    RESULTS / "F4_1_debt_group_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 9. 종목별 순위 및 특이 사례
# ==========================================

sample["debt_rank"] = sample[
    "debt_ratio"
].rank(ascending=False, method="min")

sample["volatility_rank"] = sample[
    "annualized_volatility"
].rank(ascending=False, method="min")

sample["rank_gap"] = (
    sample["debt_rank"]
    - sample["volatility_rank"]
)

cols = [
    "code", "name",
    "debt_ratio",
    "annualized_volatility",
    "trading_days",
    "cumulative_return"
]

print("\n===== 부채비율 상위 15개 =====")
print(
    sample.nlargest(15, "debt_ratio")[cols]
    .round(4).to_string(index=False)
)

print("\n===== 변동성 상위 15개 =====")
print(
    sample.nlargest(
        15, "annualized_volatility"
    )[cols].round(4).to_string(index=False)
)

print("\n===== 변동성 하위 10개 =====")
print(
    sample.nsmallest(
        10, "annualized_volatility"
    )[cols].round(4).to_string(index=False)
)

# ==========================================
# 10. 부채비율과 변동성 4분면
# ==========================================

median_vol = sample[
    "annualized_volatility"
].median()

sample["volatility_group"] = np.where(
    sample["annualized_volatility"] >= median_vol,
    "high_volatility",
    "low_volatility"
)

sample["quadrant"] = (
    sample["debt_group"]
    + "_"
    + sample["volatility_group"]
)

quadrants = sample.groupby(
    "quadrant"
).agg(
    stocks=("code", "size"),
    mean_debt=("debt_ratio", "mean"),
    mean_volatility=("annualized_volatility", "mean"),
    median_volatility=("annualized_volatility", "median")
).reset_index()

print("\n===== 부채비율과 변동성 4분면 =====")
print(quadrants.round(4).to_string(index=False))

quadrants.to_csv(
    RESULTS / "F4_1_quadrant_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 고부채 / 저변동성 종목 =====")
print(
    sample.loc[
        sample["quadrant"]
        == "high_debt_low_volatility",
        cols
    ].sort_values(
        "debt_ratio", ascending=False
    ).round(4).to_string(index=False)
)

print("\n===== 저부채 / 고변동성 종목 =====")
print(
    sample.loc[
        sample["quadrant"]
        == "low_debt_high_volatility",
        cols
    ].sort_values(
        "annualized_volatility",
        ascending=False
    ).round(4).to_string(index=False)
)

# ==========================================
# 11. 결과 저장
# ==========================================

sample.to_parquet(
    DATA / "F4_1_analysis_panel.parquet",
    index=False
)

returns = returns.loc[
    returns["code"].isin(sample["code"])
].copy()

returns.to_parquet(
    DATA / "F4_1_daily_returns.parquet",
    index=False
)

sample.to_csv(
    RESULTS / "F4_1_stock_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== F4-1 기본 분석 완료 =====")
print("최종 분석 종목:", len(sample))
print("최종 일별 수익률:", len(returns))

print("\n===== 저장 파일 =====")

for folder in [DATA, RESULTS]:
    for path in sorted(folder.glob("F4_1_*")):
        print(
            path.name,
            f"({path.stat().st_size / 1024:.2f} KB)"
        )
