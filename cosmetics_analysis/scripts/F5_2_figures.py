
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project/cosmetics_analysis"
D = ROOT / "data"
R = ROOT / "results"
F = ROOT / "figures"
F.mkdir(exist_ok=True)

# 한글 폰트 설정
fonts = {f.name for f in font_manager.fontManager.ttflist}

for font in [
    "NanumGothic", "NanumBarunGothic",
    "Noto Sans CJK KR", "Malgun Gothic"
]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.default"] = "regular"
plt.rcParams["figure.dpi"] = 120

BLUE = "#4477AA"
ORANGE = "#EE7733"
GREEN = "#228833"
RED = "#CC3311"

def read(name):
    return pd.read_csv(
        R / f"F5_2_{name}.csv",
        dtype={"code": str}
    )

def save(fig, name):
    path = F / f"F5_2_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("저장:", path.name)

def style(ax, title, ylabel=None):
    ax.set_title(title, fontsize=14, pad=15)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

def labels(ax, bars):
    ax.bar_label(
        bars, fmt="%.2f",
        padding=4, fontsize=9
    )

def horizontal(ax, names, values):
    values = np.asarray(values)
    ax.barh(
        names, values,
        color=np.where(values >= 0, GREEN, RED)
    )
    ax.axvline(0, color="black", lw=.8)
    ax.invert_yaxis()

panel = pd.read_parquet(
    D / "F5_2_analysis_panel.parquet"
)

change = read("financial_changes")
gov = read("governance_sensitivity")
joint = read("joint_profitability_summary")
stocks = read("joint_profitability_stocks")
turn = read("negative_roe_turnaround_summary")
corr = read("matched_financial_correlations")
diff = read("correlation_difference")
revision = read("historical_financial_revisions")
revision_test = read("financial_revision_sensitivity")
action = read("corporate_action_stock_summary")
action_test = read("corporate_action_sensitivity")
existing = read("existing_action_sensitivity")

# 01. 초기 ROE 집단별 평균 및 중앙값
g = panel.groupby("roe_group").cumulative_return.agg(
    ["mean", "median"]
).reindex(["positive", "negative"])

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(2)

labels(ax, ax.bar(
    x-.18, g["mean"], .36,
    label="평균", color=BLUE
))

labels(ax, ax.bar(
    x+.18, g["median"], .36,
    label="중앙값", color=ORANGE
))

ax.set_xticks(x, ["ROE 양수", "ROE 음수"])
ax.axhline(0, color="black", lw=.8)
ax.legend()
style(ax, "초기 ROE 부호별 누적수익률", "수익률 (%)")
save(fig, "01_roe_group_returns")

# 02. 집단별 수익률 분포
fig, ax = plt.subplots(figsize=(8, 5))

groups = [
    panel.loc[
        panel.roe_group.eq(k), "cumulative_return"
    ].dropna()
    for k in ["positive", "negative"]
]

ax.boxplot(groups, positions=[1, 2], showfliers=False)

rng = np.random.default_rng(42)

for i, (v, c) in enumerate(zip(groups, [BLUE, ORANGE]), 1):
    ax.scatter(
        i+rng.uniform(-.08, .08, len(v)),
        v, color=c, s=55, alpha=.8
    )

ax.set_xticks([1, 2], ["ROE 양수", "ROE 음수"])
ax.axhline(0, color="black", lw=.8)
style(ax, "ROE 집단별 수익률 분포", "수익률 (%)")
save(fig, "02_roe_return_distribution")

# 03. 전체 16개 기업 수익률
p = panel.sort_values(
    "cumulative_return", ascending=False
)

fig, ax = plt.subplots(figsize=(10, 8))

ax.barh(
    p.name, p.cumulative_return,
    color=p.roe_group.map({
        "positive": BLUE,
        "negative": ORANGE
    })
)

ax.axvline(0, color="black", lw=.8)
ax.invert_yaxis()

from matplotlib.patches import Patch

ax.legend(handles=[
    Patch(color=BLUE, label="초기 ROE 양수"),
    Patch(color=ORANGE, label="초기 ROE 음수")
])

ax.set_xlabel("누적수익률 (%)")
style(ax, "초기 저PBR 기업별 누적수익률")
save(fig, "03_company_returns")

# 04. 초기 ROE와 수익률
fig, ax = plt.subplots(figsize=(9, 6))

for k, c in [
    ("positive", BLUE),
    ("negative", ORANGE)
]:
    z = panel.loc[panel.roe_group.eq(k)]

    ax.scatter(
        z.roe, z.cumulative_return,
        color=c, s=65, alpha=.8, label=k
    )

    for _, r in z.iterrows():
        ax.annotate(
            r["name"],
            (r.roe, r.cumulative_return),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8
        )

ax.axvline(0, color="gray", lw=.8)
ax.axhline(0, color="gray", lw=.8)
ax.set_xlabel("초기 ROE (%)")
style(ax, "초기 ROE와 누적수익률", "수익률 (%)")
save(fig, "04_initial_roe_scatter")

# 05. 지배구조 관련 기업 제외
names = {
    "all": "전체",
    "end_date_matched": "종료일 일치",
    "exclude_wonik": "원익 제외",
    "exclude_kolmar_holdings": "콜마홀딩스 제외",
    "exclude_jayjun": "제이준 제외",
    "exclude_wonik_kolmar": "원익·콜마홀딩스 제외",
    "exclude_governance_cases": "지배구조 3개사 제외",
    "exclude_governance_and_cosnine": "3개사·코스나인 제외",
    "exclude_governance_cosnine_chinese": "중국 기업까지 제외"
}

fig, ax = plt.subplots(figsize=(10, 7))

horizontal(
    ax,
    gov.scenario.map(names),
    -gov.mean_gap
)

ax.set_xlabel("음수 집단 - 양수 집단 (%p)")
style(ax, "지배구조 관련 기업 제외 민감도")
save(fig, "05_governance_sensitivity")

# 06. 평균 수익률 차이 신뢰구간
fig, ax = plt.subplots(figsize=(10, 7))

y = np.arange(len(gov))

ax.errorbar(
    gov.mean_gap, y,
    xerr=[
        gov.mean_gap-gov.ci_lower,
        gov.ci_upper-gov.mean_gap
    ],
    fmt="o", color=BLUE, capsize=4
)

ax.axvline(0, color="black", linestyle="--")
ax.set_yticks(y, gov.scenario.map(names))
ax.invert_yaxis()
ax.set_xlabel("양수 집단 - 음수 집단 (%p)")
style(ax, "집단 간 평균 수익률 차이와 95% 신뢰구간")
save(fig, "06_group_difference_ci")

# 07. ROE 부호 변화 유형
z = change.dropna(
    subset=["roe", "final_roe", "cumulative_return"]
).copy()

z["transition"] = (
    np.where(z.roe > 0, "양수", "음수")
    + pd.Series(" → ", index=z.index)
    + np.where(z.final_roe > 0, "양수", "비양수")
)

g = z.groupby("transition").cumulative_return.agg(
    ["mean", "median", "count"]
).sort_values("mean", ascending=False)

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(g))

labels(ax, ax.bar(
    x-.18, g["mean"], .36,
    color=BLUE, label="평균"
))

labels(ax, ax.bar(
    x+.18, g["median"], .36,
    color=ORANGE, label="중앙값"
))

ax.set_xticks(x, [
    f"{k}\n(n={n})"
    for k, n in zip(g.index, g["count"])
])

ax.axhline(0, color="black", lw=.8)
ax.legend()
style(ax, "ROE 부호 변화와 누적수익률", "수익률 (%)")
save(fig, "07_roe_transition_returns")

# 08. ROE 변화량 산점도
fig, ax = plt.subplots(figsize=(10, 6))

ax.scatter(
    z.roe_change, z.cumulative_return,
    color=BLUE, s=65
)

for _, r in z.iterrows():
    ax.annotate(
        r["name"],
        (r.roe_change, r.cumulative_return),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8
    )

ax.axvline(0, color="gray", lw=.8)
ax.axhline(0, color="gray", lw=.8)
ax.set_xlabel("ROE 변화량 (%p)")
style(ax, "ROE 변화량과 누적수익률", "수익률 (%)")
save(fig, "08_roe_change_scatter")

# 09. 수익성 변화 사분면
fig, ax = plt.subplots(figsize=(11, 7))

sc = ax.scatter(
    stocks.margin_change,
    stocks.roe_change,
    c=stocks.cumulative_return,
    cmap="RdYlGn",
    s=100, edgecolor="gray"
)

for _, r in stocks.iterrows():
    ax.annotate(
        r["name"],
        (r.margin_change, r.roe_change),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8
    )

ax.axvline(0, color="gray", linestyle="--")
ax.axhline(0, color="gray", linestyle="--")
ax.set_xlabel("영업이익률 변화량 (%p)")
fig.colorbar(sc, ax=ax, label="누적수익률 (%)")
style(ax, "ROE와 영업이익률 동시 개선", "ROE 변화량 (%p)")
save(fig, "09_profitability_quadrant")

# 10. 수익성 개선 유형별 수익률
group_names = {
    "both_improved": "모두 개선",
    "roe_only_improved": "ROE만 개선",
    "margin_only_improved": "영업이익률만 개선",
    "neither_improved": "모두 미개선"
}

g = joint.loc[joint.scenario.eq("all")].copy()

fig, ax = plt.subplots(figsize=(9, 5))

horizontal(
    ax,
    [
        f"{group_names[k]} (n={n})"
        for k, n in zip(g.profitability_group, g.stocks)
    ],
    g.mean_return
)

ax.set_xlabel("평균 누적수익률 (%)")
style(ax, "수익성 개선 유형별 주가 성과")
save(fig, "10_joint_profitability_returns")

# 11. 초기 음수 기업의 회복 유형
turn_names = {
    "roe_positive_margin_improved": "ROE 양전·이익률 개선",
    "roe_positive_margin_not_improved": "ROE 양전·이익률 미개선",
    "roe_nonpositive_margin_improved": "ROE 비양수·이익률 개선",
    "roe_nonpositive_margin_not_improved": "ROE 비양수·이익률 미개선"
}

fig, ax = plt.subplots(figsize=(10, 5))

horizontal(
    ax,
    [
        f"{turn_names[k]} (n={n})"
        for k, n in zip(turn.turnaround_type, turn.stocks)
    ],
    turn.mean_return
)

ax.set_xlabel("평균 누적수익률 (%)")
style(ax, "초기 ROE 음수 기업의 회복 유형")
save(fig, "11_negative_roe_turnaround")

# 12. 동일 표본 상관계수 비교
metric_names = {
    "roe": "초기 ROE",
    "operating_margin": "초기 영업이익률",
    "roe_change": "ROE 변화량",
    "margin_change": "영업이익률 변화량"
}

scenario_names = {
    "matched_all": "동일 표본",
    "exclude_wonik": "원익 제외",
    "exclude_governance": "지배구조 기업 제외",
    "financial_2023_only": "2023년 결산기 통일"
}

g = corr.pivot(
    index="scenario",
    columns="metric",
    values="spearman"
).rename(
    index=scenario_names,
    columns=metric_names
)

fig, ax = plt.subplots(figsize=(11, 6))

g.plot.bar(
    ax=ax,
    color=[BLUE, ORANGE, GREEN, RED],
    rot=0
)

ax.axhline(0, color="black", lw=.8)
ax.legend(fontsize=9)
style(ax, "동일 표본 재무지표별 상관관계", "Spearman 상관계수")
save(fig, "12_matched_correlations")

# 13. 상관계수 차이 부트스트랩
g = diff.loc[diff.metric.eq("roe")].copy()

fig, ax = plt.subplots(figsize=(9, 5))
y = np.arange(len(g))

ax.errorbar(
    g.difference, y,
    xerr=[
        g.difference-g.ci_lower,
        g.ci_upper-g.difference
    ],
    fmt="o", color=BLUE, capsize=5
)

ax.set_yticks(y, g.scenario.map(scenario_names))
ax.invert_yaxis()
ax.axvline(0, color="black", linestyle="--")
ax.set_xlabel("변화량 상관계수 - 초기 상관계수")
style(ax, "ROE 상관계수 차이의 95% 신뢰구간")
save(fig, "13_correlation_difference_ci")

# 14. 과거 재무제표 수치 변경
g = revision.loc[
    revision.any_revision.astype(str).str.lower().eq("true")
].copy()

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(g))

for j, (col, label, color) in enumerate([
    ("roe_revision", "ROE", BLUE),
    ("margin_revision", "영업이익률", ORANGE),
    ("debt_revision", "부채비율", GREEN)
]):
    ax.bar(
        x+(j-1)*.24, g[col], .24,
        label=label, color=color
    )

ax.set_xticks(x, g.name, rotation=15)
ax.axhline(0, color="black", lw=.8)
ax.legend()
style(ax, "동일 결산기 재무제표 수치 변경", "변경량 (%p)")
save(fig, "14_historical_financial_revisions")

# 15. 기업행위 후보 발생 현황
g = action.sort_values(
    "action_candidate_days", ascending=False
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    g.name, g.action_candidate_days,
    color=BLUE
)

ax.invert_yaxis()
ax.set_xlabel("후보 발생 일수")
style(ax, "기업별 기업행위 및 기준가격 점검 후보")
save(fig, "15_corporate_action_candidates")

# 16. 최종 민감도 종합
items = [
    ("전체", gov.loc[gov.scenario.eq("all")]),
    (
        "재무 수치 변경 기업 제외",
        revision_test.loc[
            revision_test.scenario.eq("exclude_any_revision")
        ]
    ),
    (
        "1%p 이상 변경 기업 제외",
        revision_test.loc[
            revision_test.scenario.eq("exclude_material_revision")
        ]
    ),
    (
        "주식 수 변화 후보 제외",
        action_test.loc[
            action_test.scenario.eq("exclude_share_change_candidates")
        ]
    ),
    (
        "F5-1 전체 후보 활용",
        existing.loc[
            existing.scenario.eq(
                "F5_1_corporate_action_panel:candidate"
            )
        ]
    ),
    (
        "F5-1 기업행위 분해 자료 활용",
        existing.loc[
            existing.scenario.eq(
                "F5_1_corporate_action_decomposition:corporate_action_flag"
            )
        ]
    ),
    (
        "지배구조 기업·코스나인 제외",
        gov.loc[
            gov.scenario.eq("exclude_governance_and_cosnine")
        ]
    )
]

names_final = []
values_final = []

for label, df in items:
    if len(df):
        names_final.append(label)
        values_final.append(-df.mean_gap.iloc[0])

fig, ax = plt.subplots(figsize=(11, 6))

horizontal(ax, names_final, values_final)
ax.set_xlabel("음수 집단 - 양수 집단 (%p)")
style(ax, "F5-2 최종 민감도 분석 종합")
save(fig, "16_final_sensitivity")

print("\n===== F5-2 시각화 완료 =====")
print("저장 위치:", F)

files = sorted(F.glob("F5_2_*.png"))

print("그래프 수:", len(files))

for path in files:
    print(
        path.name,
        f"({path.stat().st_size/1024:.1f} KB)"
    )
