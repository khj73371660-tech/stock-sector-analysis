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

# 1. 세부질문 3-1 분석 대상 사용
df = pd.read_parquet(
    OUT / "step1_estimation_errors.parquet"
)

# 2. 추정 오차 방향
df["error"] = (
    df["operating_profit"] - df["estimated_profit"]
)

df["direction"] = np.select(
    [df["error"] < 0, df["error"] > 0],
    ["과대 추정", "과소 추정"],
    default="일치"
)

# 3. 부호가 있는 대칭 백분율 오차
denom = (
    df["operating_profit"].abs()
    + df["estimated_profit"].abs()
)

df["signed_spe"] = 0.0

mask = denom > 0

df.loc[mask, "signed_spe"] = (
    200 * df.loc[mask, "error"] / denom[mask]
)

# 4. 전체 추정 방향
print("전체 종목 수:", df["code"].nunique())
print("전체 관측 건수:", len(df))
print("전체 업종 수:", df["sector"].nunique())

overall = df["direction"].value_counts().reindex(
    ["과대 추정", "과소 추정", "일치"],
    fill_value=0
).rename("count").to_frame()

overall["pct"] = overall["count"] / len(df) * 100

print("\n===== 전체 추정 방향 =====")
print(overall.round(3).to_string())

print("\n===== 전체 부호 있는 추정 오차 =====")
print("평균 오차:", df["error"].mean())
print("중앙값 오차:", df["error"].median())
print("평균 signed SPE:", df["signed_spe"].mean())
print("중앙값 signed SPE:", df["signed_spe"].median())

# 5. 업종별 과대·과소 추정 비율
sector = df.groupby("sector").agg(
    n_stocks=("code", "nunique"),
    n_events=("code", "size"),
    over_count=("direction", lambda x: (x == "과대 추정").sum()),
    under_count=("direction", lambda x: (x == "과소 추정").sum()),
    exact_count=("direction", lambda x: (x == "일치").sum()),
    mean_error=("error", "mean"),
    median_error=("error", "median"),
    mean_signed_spe=("signed_spe", "mean"),
    median_signed_spe=("signed_spe", "median")
).reset_index()

sector["over_pct"] = (
    sector["over_count"] / sector["n_events"] * 100
)

sector["under_pct"] = (
    sector["under_count"] / sector["n_events"] * 100
)

sector["exact_pct"] = (
    sector["exact_count"] / sector["n_events"] * 100
)

sector["direction_gap_pp"] = (
    sector["over_pct"] - sector["under_pct"]
)

sector = sector.sort_values(
    "direction_gap_pp", ascending=False
)

print("\n===== 업종별 추정 방향 =====")
print(sector.round(3).to_string(index=False))

print("\n===== 업종별 방향 우세 =====")
print("과대 추정 우세 업종:",
      (sector["direction_gap_pp"] > 0).sum())
print("과소 추정 우세 업종:",
      (sector["direction_gap_pp"] < 0).sum())
print("동일 비율 업종:",
      (sector["direction_gap_pp"] == 0).sum())

# 6. 분기별 추정 방향 변화
quarter = pd.crosstab(
    df["period"], df["direction"]
).reindex(
    columns=["과대 추정", "과소 추정", "일치"],
    fill_value=0
)

quarter["n_events"] = quarter.sum(axis=1)

for label in ["과대 추정", "과소 추정", "일치"]:
    quarter[label + "_pct"] = (
        quarter[label] / quarter["n_events"] * 100
    )

print("\n===== 분기별 추정 방향 =====")
print(quarter.round(3).to_string())

# 7. 화장품 업종
print("\n===== 화장품 업종 =====")
print(
    sector[sector["sector"] == "화장품"]
    .round(3).to_string(index=False)
)

# 8. 결과 저장
df.to_parquet(
    OUT / "step3_signed_errors.parquet",
    index=False
)

overall.to_csv(
    OUT / "step3_overall_direction.csv",
    encoding="utf-8-sig"
)

sector.to_csv(
    OUT / "step3_sector_direction.csv",
    index=False,
    encoding="utf-8-sig"
)

quarter.to_csv(
    OUT / "step3_quarter_direction.csv",
    encoding="utf-8-sig"
)

# 9. 업종별 과대·과소 추정 비율 그래프
plot_df = sector.sort_values("direction_gap_pp")

fig, ax = plt.subplots(
    figsize=(13, max(8, len(plot_df) * 0.36))
)

ax.barh(
    plot_df["sector"],
    -plot_df["over_pct"],
    color="#C96B62",
    label="과대 추정"
)

ax.barh(
    plot_df["sector"],
    plot_df["under_pct"],
    color="#527FA8",
    label="과소 추정"
)

ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlim(-100, 100)

ticks = np.arange(-100, 101, 20)
ax.set_xticks(ticks)
ax.set_xticklabels([f"{abs(x)}%" for x in ticks])

ax.set_xlabel("기업·분기 관측 비율")
ax.set_title("업종별 영업이익 과대·과소 추정 비율")
ax.legend()
ax.grid(axis="x", alpha=0.25)

plt.tight_layout()
plt.savefig(
    OUT / "step3_sector_direction.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# 10. 업종별 부호 있는 상대적 추정 오차 분포
order = sector.sort_values(
    "median_signed_spe"
)["sector"].tolist()

data = [
    df.loc[
        df["sector"] == s,
        "signed_spe"
    ].values
    for s in order
]

fig, ax = plt.subplots(
    figsize=(13, max(8, len(order) * 0.36))
)

ax.boxplot(
    data,
    orientation="horizontal",
    patch_artist=True,
    showfliers=True,
    boxprops={"facecolor": "#A7C7E7"},
    medianprops={"color": "#B22222", "linewidth": 1.8},
    flierprops={"markersize": 2, "alpha": 0.3}
)

ax.set_yticks(range(1, len(order) + 1))
ax.set_yticklabels(order)
ax.invert_yaxis()

ax.axvline(0, color="black", linestyle="--")
ax.set_xlim(-205, 205)
ax.set_xlabel("부호 있는 대칭 백분율 오차 (%)")
ax.set_title("업종별 영업이익 추정 오차의 방향과 분포")
ax.grid(axis="x", alpha=0.25)

plt.tight_layout()
plt.savefig(
    OUT / "step3_signed_error_boxplot.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# 11. 분기별 과대·과소 추정 비율 변화
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(quarter))

ax.plot(
    x, quarter["과대 추정_pct"],
    marker="o", color="#C96B62",
    label="과대 추정"
)

ax.plot(
    x, quarter["과소 추정_pct"],
    marker="s", color="#527FA8",
    label="과소 추정"
)

ax.axhline(
    50, color="gray", linestyle="--",
    linewidth=1
)

ax.set_xticks(x, quarter.index, rotation=45)
ax.set_ylim(0, 100)
ax.set_ylabel("관측 비율 (%)")
ax.set_title("분기별 영업이익 추정 방향 변화")
ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(
    OUT / "step3_quarter_direction.png",
    dpi=200
)
plt.close()

print("\n===== 저장 완료 =====")
for p in sorted(OUT.glob("step3_*")):
    print(p)

