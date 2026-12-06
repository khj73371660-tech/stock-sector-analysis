
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

ROOT = Path.home() / "stock_project/cosmetics_analysis"
R = ROOT / "results"
F = ROOT / "figures"
F.mkdir(exist_ok=True)

fonts = {f.name for f in fm.fontManager.ttflist}

for font in ["NanumGothic", "Noto Sans CJK KR", "Malgun Gothic"]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

def read(name):
    return pd.read_csv(R / f"F4_1_{name}.csv", dtype={"code": str})

def save(fig, name):
    path = F / f"F4_1_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("저장:", path.name)

s = read("stock_summary")
g = read("debt_group_summary")
q = read("debt_quartiles")
sen = read("sensitivity")
reg = read("controlled_regression")
cases = read("representative_cases")
alt = read("alternative_volatility")
tests = read("group_tests").iloc[0]
ci = read("correlation_bootstrap")
loo = read("leave_one_out")

X = "debt_ratio"
Y = "annualized_volatility"

colors = {"high_debt": "#D97706", "low_debt": "#2563EB"}

# 1. 산점도
fig, ax = plt.subplots(figsize=(10, 6))

for group, d in s.groupby("debt_group"):
    ax.scatter(d[X], d[Y], color=colors[group],
               label=group, alpha=.8)

for _, r in cases.iterrows():
    ax.annotate(r["name"], (r[X], r[Y]),
                xytext=(4, 5), textcoords="offset points",
                fontsize=8)

xx = np.linspace(s[X].min(), s[X].max(), 100)
ax.plot(xx, np.polyval(np.polyfit(s[X], s[Y], 1), xx),
        color="gray", linestyle="--")
ax.set(xlabel="초기 부채비율 (%)",
       ylabel="연율화 변동성 (%)",
       title="부채비율과 주가 변동성")
ax.legend()
save(fig, "01_debt_volatility_scatter")

# 2. 로그 부채비율 산점도
fig, ax = plt.subplots(figsize=(9, 6))
x = np.log1p(s[X])
ax.scatter(x, s[Y], c="#2563EB", alpha=.75)
xx = np.linspace(x.min(), x.max(), 100)
ax.plot(xx, np.polyval(np.polyfit(x, s[Y], 1), xx),
        color="#D97706")
ax.set(xlabel="log(1 + 부채비율)",
       ylabel="연율화 변동성 (%)",
       title="로그 부채비율과 변동성")
save(fig, "02_log_debt_scatter")

# 3. 집단별 분포
fig, ax = plt.subplots(figsize=(8, 6))
groups = [
    s.loc[s.debt_group == k, Y]
    for k in ["low_debt", "high_debt"]
]
ax.boxplot(groups, showmeans=True)
ax.set_xticks([1, 2], ["저부채", "고부채"])
ax.set_ylabel("연율화 변동성 (%)")
ax.set_title("고부채·저부채 집단 변동성 분포")
save(fig, "03_group_boxplot")

# 4. 평균과 중앙값
fig, ax = plt.subplots(figsize=(8, 5))
g = g.set_index("debt_group").loc[
    ["low_debt", "high_debt"]
]
x = np.arange(2)
for i, col in enumerate(["mean_volatility", "median_volatility"]):
    bars = ax.bar(x + (i-.5)*.32, g[col], .32,
                  label=["평균", "중앙값"][i])
    ax.bar_label(bars, fmt="%.2f")
ax.set_xticks(x, ["저부채", "고부채"])
ax.set_ylabel("연율화 변동성 (%)")
ax.legend()
ax.set_title("부채비율 집단별 변동성 비교")
save(fig, "04_group_comparison")

# 5. 4분면
fig, ax = plt.subplots(figsize=(10, 7))
for group, d in s.groupby("quadrant"):
    ax.scatter(d[X], d[Y], label=group, alpha=.8)
ax.axvline(s[X].median(), color="gray", ls="--")
ax.axhline(s[Y].median(), color="gray", ls="--")
for _, r in cases.iterrows():
    ax.annotate(r["name"], (r[X], r[Y]), fontsize=8,
                xytext=(4, 4), textcoords="offset points")
ax.set(xlabel="부채비율 (%)", ylabel="연율화 변동성 (%)",
       title="부채비율과 변동성 4분면")
ax.legend(fontsize=8)
save(fig, "05_quadrant")

# 6. 부채비율 4분위
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(q["debt_quartile"], q["mean_volatility"],
              color="#2563EB")
ax.bar_label(bars, fmt="%.2f")
ax.plot(q["debt_quartile"], q["median_volatility"],
        marker="o", color="#D97706", label="중앙값")
ax.set_ylabel("연율화 변동성 (%)")
ax.set_title("부채비율 4분위별 변동성")
ax.legend()
save(fig, "06_debt_quartiles")

# 7. 민감도 분석
fig, ax = plt.subplots(figsize=(10, 10))
y = np.arange(len(sen))
ax.scatter(sen["pearson"], y, label="Pearson")
ax.scatter(sen["spearman"], y, label="Spearman")
ax.axvline(0, color="gray", ls="--")
ax.set_yticks(y, sen["scenario"])
ax.invert_yaxis()
ax.set_xlabel("상관계수")
ax.set_title("분석 기준 변경에 따른 상관관계")
ax.legend()
save(fig, "07_sensitivity")

# 8. 상관계수 신뢰구간
fig, ax = plt.subplots(figsize=(8, 4))
for i, r in ci.iterrows():
    ax.errorbar(r["correlation"], i,
                xerr=[[r["correlation"]-r["ci_lower"]],
                      [r["ci_upper"]-r["correlation"]]],
                fmt="o", capsize=5)
ax.set_yticks(range(len(ci)), ci["method"])
ax.axvline(0, color="gray", ls="--")
ax.set_xlabel("상관계수 및 95% 부트스트랩 신뢰구간")
ax.set_title("부채비율과 변동성의 상관관계")
save(fig, "08_correlation_ci")

# 9. 변동성 측정 방식 변경
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(alt))
ax.bar(x-.18, alt["pearson"], .36, label="Pearson")
ax.bar(x+.18, alt["spearman"], .36, label="Spearman")
ax.set_xticks(x, ["절대수익률", "하락 RMS",
                 "상승 RMS", "하락 빈도"])
ax.axhline(0, color="gray")
ax.set_ylabel("상관계수")
ax.set_title("변동성 측정 방식별 부채비율과의 관계")
ax.legend()
save(fig, "09_alternative_volatility")

# 10. 통제 회귀분석
d = reg.loc[
    reg["variable"].isin(["debt_ratio", "log_debt"])
    & ~reg["model"].str.endswith("_same_sample")
].copy()

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(d["model"], d["p_value"],
               color=np.where(d["p_value"] < .05,
                              "#2563EB", "#9CA3AF"))
ax.bar_label(bars, fmt="%.4f")
ax.axvline(.05, color="#D97706", ls="--",
           label="5% 유의수준")
ax.set_xlabel("p-value (HC3)")
ax.set_title("회귀모형별 부채비율의 통계적 유의성")
ax.legend()
save(fig, "10_controlled_regression")

# 11. 대표 기업 비교
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
d = cases.sort_values(X)
axes[0].barh(d["name"], d[X], color="#2563EB")
axes[0].set_title("초기 부채비율 (%)")
axes[1].barh(d["name"], d[Y], color="#D97706")
axes[1].set_title("연율화 변동성 (%)")
fig.suptitle("대표 기업의 부채비율과 변동성")
save(fig, "11_representative_cases")

# 12. 개별 종목 제외 분석
fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(loo["pearson"], loo["spearman"],
           alpha=.7, color="#2563EB")
ax.scatter(.3390, .4172, color="#D97706",
           marker="*", s=180, label="전체 표본")
ax.set(xlabel="Pearson", ylabel="Spearman",
       title="종목 하나씩 제외한 상관계수")
ax.legend()
save(fig, "12_leave_one_out")

print("\n===== F4-1 시각화 완료 =====")
files = sorted(F.glob("F4_1_*.png"))
print("그래프 수:", len(files))
print("저장 위치:", F)
