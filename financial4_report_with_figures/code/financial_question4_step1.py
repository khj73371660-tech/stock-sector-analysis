from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question4"
OUT.mkdir(parents=True, exist_ok=True)

FIN = ROOT / "analysis/financial_all.parquet"
PRICE = ROOT / "corrected/price_trading_days.parquet"

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")
MIN_DAYS = 60

# 한글 폰트
fonts = font_manager.fontManager.ttflist

for candidate in [
    "NanumGothic",
    "Noto Sans CJK KR",
    "Malgun Gothic",
    "NanumBarunGothic"
]:
    if any(f.name == candidate for f in fonts):
        plt.rcParams["font.family"] = candidate
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

def save_csv(df, filename):
    df.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig"
    )

def normalize_code(s):
    return (
        s.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )

print("===== 1. 재무제표 데이터 읽기 =====", flush=True)

cols = ["folder_date", "code"]

for i in range(1, 5):
    cols += [
        f"annual_period_{i}",
        f"annual_basis_{i}",
        f"annual_estimate_{i}",
        f"annual_부채비율_{i}"
    ]

fin = pd.read_parquet(FIN, columns=cols)

fin["folder_date"] = pd.to_datetime(
    fin["folder_date"], errors="coerce"
)

fin["code"] = normalize_code(fin["code"])

fin = fin[fin["folder_date"] <= BASE].copy()

print("기준일까지 재무제표 행:", len(fin))
print("기준일까지 재무제표 종목:", fin["code"].nunique())

# 연간 재무제표를 긴 형식으로 변환
parts = []

for i in range(1, 5):
    tmp = fin[[
        "folder_date",
        "code",
        f"annual_period_{i}",
        f"annual_basis_{i}",
        f"annual_estimate_{i}",
        f"annual_부채비율_{i}"
    ]].copy()

    tmp.columns = [
        "folder_date",
        "code",
        "period",
        "basis",
        "estimate",
        "debt_ratio"
    ]

    parts.append(tmp)

debt = pd.concat(parts, ignore_index=True)
del fin, parts

debt["debt_ratio"] = pd.to_numeric(
    debt["debt_ratio"], errors="coerce"
)

# 확정치로 명확하게 표시된 값만 사용
estimate = (
    debt["estimate"]
    .astype(str)
    .str.strip()
    .str.lower()
)

actual = estimate.isin([
    "false", "0", "0.0",
    "n", "no", "actual", "확정"
])

debt = debt[actual].copy()

# 실적 대상 기간 정리
period_text = debt["period"].astype(str)

period_parts = period_text.str.extract(
    r"(\d{4})[./-](\d{1,2})"
)

debt["period_date"] = pd.to_datetime(
    period_parts[0] + "-" + period_parts[1] + "-01",
    errors="coerce"
) + pd.offsets.MonthEnd(0)

debt = debt[
    debt["period_date"].notna()
    & (debt["period_date"] <= BASE)
].copy()

debt = debt[
    np.isfinite(debt["debt_ratio"])
].copy()

debt["consolidated"] = (
    debt["basis"]
    .astype(str)
    .str.contains("연결|consolidated", case=False, regex=True)
)

# 최근 연간 확정치 우선
# 같은 기간이면 연결재무제표 우선
# 같은 회계 기준이면 최근 관측값 우선
debt = debt.sort_values([
    "code",
    "period_date",
    "consolidated",
    "folder_date"
])

debt = debt.drop_duplicates("code", keep="last")

print("\n===== 2. 부채비율 확보 결과 =====")

print("최근 연간 확정치 보유 종목:", len(debt))
print("음수 부채비율:", (debt["debt_ratio"] < 0).sum())
print("0인 부채비율:", (debt["debt_ratio"] == 0).sum())

print("\n실적 대상 기간별 종목 수:")
print(debt["period"].value_counts().to_string())

save_csv(debt, "step1_baseline_debt_all.csv")

# 음수 부채비율은 기본 분석에서 제외
debt = debt[debt["debt_ratio"] >= 0].copy()

if debt.empty:
    raise RuntimeError(
        "확정 부채비율이 확보되지 않았습니다. "
        "annual_estimate 컬럼의 실제 값 확인이 필요합니다."
    )

print("\n===== 3. 주가 데이터 읽기 =====", flush=True)

price = pd.read_parquet(
    PRICE,
    columns=[
        "date", "folder_date", "code", "name",
        "market", "sector", "close",
        "prev_close", "volume", "mktcap_100mn"
    ]
)

price["date"] = pd.to_datetime(
    price["date"], errors="coerce"
)

price["folder_date"] = pd.to_datetime(
    price["folder_date"], errors="coerce"
)

price["code"] = normalize_code(price["code"])

for c in [
    "close", "prev_close",
    "volume", "mktcap_100mn"
]:
    price[c] = pd.to_numeric(
        price[c], errors="coerce"
    )

price = price[
    (price["date"] >= BASE)
    & (price["date"] <= END)
    & (price["folder_date"] <= END)
].copy()

# 동일 종목·동일 거래일 중복 정리
before = len(price)

price = (
    price.sort_values(["date", "code", "folder_date"])
    .drop_duplicates(["date", "code"], keep="first")
)

print("중복 제거 행:", before - len(price))

# 기준일 종목 및 업종 고정
baseline = price.loc[
    (price["date"] == BASE)
    & (price["folder_date"] <= BASE),
    ["code", "name", "market", "sector"]
].copy()

baseline = baseline[
    baseline["sector"].notna()
    & (baseline["sector"].astype(str).str.strip() != "")
].copy()

baseline = baseline.merge(
    debt[["code", "period", "basis", "debt_ratio"]],
    on="code",
    how="inner"
)

print("주가·부채비율 결합 종목:", len(baseline))

# 금융업종 분류
finance_pattern = (
    r"은행|증권|보험|카드|금융|캐피탈|리츠"
)

baseline["is_financial"] = (
    baseline["sector"]
    .astype(str)
    .str.contains(finance_pattern, regex=True)
)

print("\n금융업종으로 분류한 업종:")
print(
    baseline.loc[
        baseline["is_financial"], "sector"
    ].value_counts().to_string()
)

# 기준일 종목의 이후 주가만 사용
price = price.drop(
    columns=["name", "market", "sector"]
).merge(
    baseline,
    on="code",
    how="inner"
)

price = price.sort_values(["code", "date"])

# 전일 시가총액
price["lag_cap"] = (
    price.groupby("code")["mktcap_100mn"]
    .shift(1)
)

# 일별 수익률
price["daily_return"] = (
    price["close"] / price["prev_close"] - 1
)

price = price[price["date"] > BASE].copy()

valid_price = (
    (price["close"] > 0)
    & (price["prev_close"] > 0)
    & np.isfinite(price["daily_return"])
)

extreme = (
    valid_price
    & (price["daily_return"].abs() > 0.3001)
)

no_trade = valid_price & (price["volume"] <= 0)

print("\n===== 4. 수익률 전처리 =====")
print("처리 전 행:", len(price))
print("유효하지 않은 가격:", (~valid_price).sum())
print("수익률 30.01% 초과:", extreme.sum())
print("거래량 0 이하:", no_trade.sum())

price = price[
    valid_price
    & ~extreme
    & (price["volume"] > 0)
].copy()

# 종목별 변동성 계산
stock = (
    price.groupby("code")
    .agg(
        n_days=("daily_return", "size"),
        daily_vol=("daily_return", "std")
    )
    .reset_index()
)

stock["annual_vol"] = (
    stock["daily_vol"] * np.sqrt(252) * 100
)

stock = stock[
    stock["n_days"] >= MIN_DAYS
].copy()

stock = stock.merge(
    baseline,
    on="code",
    how="inner"
)

price = price[
    price["code"].isin(stock["code"])
].copy()

print("최종 유효 주가 행:", len(price))
print("60거래일 이상 종목:", len(stock))
print("거래일 수:", price["date"].nunique())

save_csv(stock, "step1_stock_summary.csv")

# 세부질문 4-2에서도 재사용
price.to_parquet(
    OUT / "step1_analysis_panel.parquet",
    index=False
)

# 업종별 일별 수익률
daily = (
    price.groupby(["date", "sector"])
    .agg(
        equal_return=("daily_return", "mean"),
        n_stocks=("code", "nunique")
    )
    .reset_index()
)

weighted = price[
    price["lag_cap"].notna()
    & (price["lag_cap"] > 0)
].copy()

weighted["weighted_return"] = (
    weighted["daily_return"]
    * weighted["lag_cap"]
)

weighted = (
    weighted.groupby(["date", "sector"])
    .agg(
        weighted_sum=("weighted_return", "sum"),
        cap_sum=("lag_cap", "sum")
    )
    .reset_index()
)

weighted["cap_return"] = (
    weighted["weighted_sum"] / weighted["cap_sum"]
)

daily = daily.merge(
    weighted[["date", "sector", "cap_return"]],
    on=["date", "sector"],
    how="left"
)

# 하루에 유효 종목이 5개 미만인 업종은 제외
daily = daily[daily["n_stocks"] >= 5].copy()

save_csv(daily, "step1_sector_daily_returns.csv")

# 업종별 부채비율 및 개별 종목 변동성
sector = (
    stock.groupby("sector")
    .agg(
        n_stocks=("code", "nunique"),
        debt_median=("debt_ratio", "median"),
        debt_mean=("debt_ratio", "mean"),
        stock_vol_mean=("annual_vol", "mean"),
        stock_vol_median=("annual_vol", "median"),
        is_financial=("is_financial", "max")
    )
    .reset_index()
)

sector_vol = (
    daily.groupby("sector")
    .agg(
        n_days=("equal_return", "size"),
        sector_vol_equal=("equal_return", "std"),
        sector_vol_cap=("cap_return", "std")
    )
    .reset_index()
)

for c in ["sector_vol_equal", "sector_vol_cap"]:
    sector_vol[c] *= np.sqrt(252) * 100

sector = sector.merge(
    sector_vol,
    on="sector",
    how="inner"
)

sector = sector[
    sector["n_days"] >= MIN_DAYS
].copy()

save_csv(sector, "step1_sector_summary_all.csv")

main = sector[
    ~sector["is_financial"]
    & (sector["n_stocks"] >= 5)
].copy()

if len(main) < 3:
    raise RuntimeError("분석 가능한 업종 수가 부족합니다.")

print("\n===== 5. 기본 분석 대상 =====")
print("분석 기간:", BASE.date(), "~", END.date())
print("분석 업종:", len(main))
print("분석 종목:", main["n_stocks"].sum())

print("\n===== 6. 기본 상관분석 =====")

pearson = main["debt_median"].corr(
    main["sector_vol_equal"],
    method="pearson"
)

spearman = main["debt_median"].corr(
    main["sector_vol_equal"],
    method="spearman"
)

print("Pearson:", round(pearson, 4))
print("Spearman:", round(spearman, 4))

print("\n===== 부채비율 상위 10개 업종 =====")

show = [
    "sector", "n_stocks", "debt_median",
    "sector_vol_equal", "stock_vol_mean"
]

print(
    main.sort_values("debt_median", ascending=False)
    [show].head(10).round(3).to_string(index=False)
)

print("\n===== 변동성 상위 10개 업종 =====")

print(
    main.sort_values("sector_vol_equal", ascending=False)
    [show].head(10).round(3).to_string(index=False)
)

# 부채비율 3분위 집단
labels = ["저부채", "중부채", "고부채"]

main["debt_group"] = pd.qcut(
    main["debt_median"].rank(method="first"),
    q=3,
    labels=labels
)

groups = (
    main.groupby("debt_group", observed=True)
    .agg(
        n_sectors=("sector", "size"),
        n_stocks=("n_stocks", "sum"),
        debt_min=("debt_median", "min"),
        debt_max=("debt_median", "max"),
        debt_median=("debt_median", "median"),
        volatility_mean=("sector_vol_equal", "mean"),
        volatility_median=("sector_vol_equal", "median"),
        stock_vol_mean=("stock_vol_mean", "mean")
    )
    .reset_index()
)

print("\n===== 7. 부채비율 3분위 비교 =====")
print(groups.round(3).to_string(index=False))

low = groups.loc[
    groups["debt_group"] == "저부채",
    "volatility_mean"
].iloc[0]

high = groups.loc[
    groups["debt_group"] == "고부채",
    "volatility_mean"
].iloc[0]

print("고부채 - 저부채 변동성 차이(%p):", round(high-low, 4))

save_csv(main, "step1_sector_summary_main.csv")
save_csv(groups, "step1_debt_group_summary.csv")

# 민감도 분석
settings = [
    (
        "기본: 금융 제외·5종목·동일가중",
        False, 5, "debt_median", "sector_vol_equal"
    ),
    (
        "금융업종 포함",
        True, 5, "debt_median", "sector_vol_equal"
    ),
    (
        "최소 10종목",
        False, 10, "debt_median", "sector_vol_equal"
    ),
    (
        "개별 종목 변동성 평균",
        False, 5, "debt_median", "stock_vol_mean"
    ),
    (
        "개별 종목 변동성 중앙값",
        False, 5, "debt_median", "stock_vol_median"
    ),
    (
        "시가총액 가중 수익률",
        False, 5, "debt_median", "sector_vol_cap"
    ),
    (
        "부채비율 평균 사용",
        False, 5, "debt_mean", "sector_vol_equal"
    )
]

results = []

for label, include_fin, min_n, x, y in settings:

    sub = sector[
        sector["n_stocks"] >= min_n
    ].copy()

    if not include_fin:
        sub = sub[~sub["is_financial"]]

    sub = sub.dropna(subset=[x, y])

    results.append({
        "definition": label,
        "n_sectors": len(sub),
        "n_stocks": sub["n_stocks"].sum(),
        "pearson": sub[x].corr(sub[y], method="pearson"),
        "spearman": sub[x].corr(sub[y], method="spearman")
    })

sensitivity = pd.DataFrame(results)

print("\n===== 8. 민감도 분석 =====")
print(sensitivity.round(4).to_string(index=False))

save_csv(sensitivity, "step1_sensitivity.csv")

# 그림 1. 부채비율과 업종 변동성
fig, ax = plt.subplots(figsize=(11, 7))

x = main["debt_median"]
y = main["sector_vol_equal"]

ax.scatter(
    x, y,
    color="#356C9B",
    alpha=0.8,
    s=45
)

if x.nunique() > 1:
    slope, intercept = np.polyfit(x, y, 1)
    xx = np.linspace(x.min(), x.max(), 100)

    ax.plot(
        xx, slope * xx + intercept,
        color="#C44E52",
        linestyle="--",
        label="선형 추세선"
    )

ax.set_title(
    "업종별 부채비율과 수익률 변동성\n"
    f"Pearson={pearson:.3f}, Spearman={spearman:.3f}"
)

ax.set_xlabel("업종 부채비율 중앙값 (%)")
ax.set_ylabel("업종 수익률 연환산 변동성 (%)")
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    OUT / "step1_debt_volatility_scatter.png",
    bbox_inches="tight"
)

plt.close(fig)

# 그림 2. 부채비율 3분위별 변동성
fig, ax = plt.subplots(figsize=(9, 6))

values = [
    main.loc[
        main["debt_group"] == g,
        "sector_vol_equal"
    ].values
    for g in labels
]

bp = ax.boxplot(
    values,
    patch_artist=True,
    showmeans=True
)

for patch, color in zip(
    bp["boxes"],
    ["#91B8A5", "#B9C9D9", "#D9A19A"]
):
    patch.set_facecolor(color)

ax.set_xticks([1, 2, 3])
ax.set_xticklabels(labels)
ax.set_title("부채비율 집단별 업종 수익률 변동성")
ax.set_ylabel("연환산 변동성 (%)")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUT / "step1_debt_group_boxplot.png",
    bbox_inches="tight"
)

plt.close(fig)

# 그림 3. 민감도 분석
fig, ax = plt.subplots(figsize=(12, 7))

pos = np.arange(len(sensitivity))

ax.barh(
    pos - 0.18,
    sensitivity["pearson"],
    height=0.35,
    label="Pearson",
    color="#356C9B"
)

ax.barh(
    pos + 0.18,
    sensitivity["spearman"],
    height=0.35,
    label="Spearman",
    color="#E3A05B"
)

ax.set_yticks(pos)
ax.set_yticklabels(sensitivity["definition"])
ax.invert_yaxis()
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlim(-1, 1)
ax.set_xlabel("상관계수")
ax.set_title("분석 정의에 따른 부채비율과 변동성의 관계")
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUT / "step1_sensitivity.png",
    bbox_inches="tight"
)

plt.close(fig)

print("\n===== 분석 완료 =====")
print("저장 위치:", OUT)

for p in sorted(OUT.glob("step1_*")):
    print(p.name)

