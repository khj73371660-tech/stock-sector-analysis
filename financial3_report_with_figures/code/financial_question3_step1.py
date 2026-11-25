from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question3"
OUT.mkdir(exist_ok=True)

# 1. 기존 추정치 및 확정치 데이터
df = pd.read_parquet(
    ROOT / "financial_analysis"
    / "quarter_earnings_with_estimates.parquet"
)

print("전체 관측 건수:", len(df))

# 2. 유효한 추정치와 확정치 선택
df = df[
    df["has_valid_estimate"]
    & (~df["is_estimate"])
    & (df["event_type"] == "E_to_actual")
    & df["estimated_profit"].notna()
    & df["operating_profit"].notna()
    & (df["estimate_date"] < df["folder_date"])
].copy()

print("유효 추정치 보유 건수:", len(df))

# 동일 종목·분기·회계 기준 중복 제거
df = (
    df.sort_values("folder_date")
    .drop_duplicates(
        ["code", "period", "basis"],
        keep="first"
    )
)

# 동일 종목·분기에 연결/별도 자료가
# 모두 있으면 연결재무제표 우선
df["basis_priority"] = np.where(
    df["basis"].str.contains("연결", na=False),
    0, 1
)

df = (
    df.sort_values(["basis_priority", "folder_date"])
    .drop_duplicates(["code", "period"], keep="first")
)

print("중복 제거 후:", len(df))

# 3. 업종 정보 결합
price = pd.read_parquet(
    ROOT / "corrected" / "price_trading_days.parquet",
    columns=["folder_date", "code", "sector"]
)

df["code"] = df["code"].astype(str)
price["code"] = price["code"].astype(str)

df["folder_date"] = pd.to_datetime(
    df["folder_date"]
).astype("datetime64[ns]")

price["folder_date"] = pd.to_datetime(
    price["folder_date"]
).astype("datetime64[ns]")

price = (
    price.dropna(subset=["sector"])
    .drop_duplicates(["code", "folder_date"])
    .rename(columns={"folder_date": "sector_date"})
)

# 확정 실적 관측일 이전의 가장 최근 업종 사용
df = pd.merge_asof(
    df.sort_values("folder_date"),
    price.sort_values("sector_date"),
    left_on="folder_date",
    right_on="sector_date",
    by="code",
    direction="backward"
)

print("업종 정보 누락:", df["sector"].isna().sum())

df = df.dropna(subset=["sector"]).copy()
df = df[df["sector"].str.strip() != ""].copy()

# 4. 추정 오차 계산
df["error"] = (
    df["operating_profit"] - df["estimated_profit"]
)

df["absolute_error"] = df["error"].abs()

denom = (
    df["operating_profit"].abs()
    + df["estimated_profit"].abs()
)

df["sape"] = 0.0
mask = denom > 0

df.loc[mask, "sape"] = (
    200 * df.loc[mask, "absolute_error"]
    / denom[mask]
)

print("추정치와 확정치 모두 0:", (~mask).sum())

# 5. 업종별 통계량
sector = df.groupby("sector").agg(
    n_stocks=("code", "nunique"),
    n_events=("code", "size"),
    mae=("absolute_error", "mean"),
    median_absolute_error=("absolute_error", "median"),
    mean_sape=("sape", "mean"),
    median_sape=("sape", "median"),
    std_sape=("sape", "std"),
    q1_sape=("sape", lambda x: x.quantile(0.25)),
    q3_sape=("sape", lambda x: x.quantile(0.75))
).reset_index()

sector["iqr_sape"] = (
    sector["q3_sape"] - sector["q1_sape"]
)

print("필터 적용 전 업종 수:", len(sector))

# 최소 5개 종목, 20건 이상 관측된 업종
sector = sector[
    (sector["n_stocks"] >= 5)
    & (sector["n_events"] >= 20)
].copy()

sector = sector.sort_values(
    "median_sape", ascending=False
)

if sector.empty:
    raise ValueError("분석 조건을 충족하는 업종 없음")

analysis = df[df["sector"].isin(sector["sector"])].copy()

# 6. 결과 출력
print("\n===== 최종 분석 대상 =====")
print("종목 수:", analysis["code"].nunique())
print("관측 건수:", len(analysis))
print("업종 수:", len(sector))
print("대상 분기:", analysis["period"].min(),
      "~", analysis["period"].max())

print("\n===== 전체 추정 오차 =====")
print("평균 절대 오차:", analysis["absolute_error"].mean())
print("평균 sAPE:", analysis["sape"].mean())
print("중앙값 sAPE:", analysis["sape"].median())

print("\n===== 업종별 추정 오차 분포 =====")
print(sector.round(3).to_string(index=False))

# 7. 결과 저장
analysis.to_parquet(
    OUT / "step1_estimation_errors.parquet",
    index=False
)

sector.to_csv(
    OUT / "step1_sector_error_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# 8. 업종별 추정 오차 분포 박스플롯
order = sector["sector"].tolist()

data = [
    analysis.loc[
        analysis["sector"] == s, "sape"
    ].values
    for s in order
]

fig, ax = plt.subplots(
    figsize=(13, max(8, len(order) * 0.36))
)

ax.boxplot(
    data,
    vert=False,
    patch_artist=True,
    showfliers=True,
    boxprops={"facecolor": "#A7C7E7"},
    medianprops={"color": "#B22222", "linewidth": 1.8},
    flierprops={"markersize": 2, "alpha": 0.3}
)

ax.set_yticks(range(1, len(order) + 1))
ax.set_yticklabels(order)
ax.invert_yaxis()

ax.set_xlabel("대칭 절대 백분율 오차(sAPE, %)")
ax.set_title("업종별 분기 영업이익 추정 오차 분포")
ax.set_xlim(-2, 202)
ax.grid(axis="x", alpha=0.25)

plt.tight_layout()
plt.savefig(
    OUT / "step1_sector_error_boxplot.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# 9. 업종별 추정 오차 중앙값 순위
plot_df = sector.sort_values("median_sape")

fig, ax = plt.subplots(
    figsize=(12, max(8, len(plot_df) * 0.36))
)

bars = ax.barh(
    plot_df["sector"],
    plot_df["median_sape"],
    color="#527FA8"
)

ax.bar_label(bars, fmt="%.1f", padding=3)
ax.set_xlabel("sAPE 중앙값 (%)")
ax.set_title("업종별 분기 영업이익 추정 오차 중앙값")
ax.set_xlim(0, max(10, plot_df["median_sape"].max() * 1.15))
ax.grid(axis="x", alpha=0.25)

plt.tight_layout()
plt.savefig(
    OUT / "step1_sector_error_ranking.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

print("\n===== 저장 완료 =====")
for p in sorted(OUT.glob("step1_*")):
    print(p)

