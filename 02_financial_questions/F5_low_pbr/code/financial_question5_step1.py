from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.home() / "stock_project"
OUT = ROOT / "financial_question5"
OUT.mkdir(parents=True, exist_ok=True)

BASE = pd.Timestamp("2024-04-16")
END = pd.Timestamp("2026-09-02")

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


print("===== 1. 주가 데이터 읽기 =====", flush=True)

price = pd.read_parquet(
    ROOT / "corrected/price_trading_days.parquet",
    columns=[
        "date", "folder_date", "code", "name",
        "market", "sector", "close",
        "pbr", "mktcap_100mn"
    ]
)

price["date"] = pd.to_datetime(
    price["date"], errors="coerce"
)

price["folder_date"] = pd.to_datetime(
    price["folder_date"], errors="coerce"
)

price["code"] = (
    price["code"].astype(str)
    .str.strip()
    .str.replace(r"\.0$", "", regex=True)
    .str.zfill(6)
)

for c in ["close", "pbr", "mktcap_100mn"]:
    price[c] = pd.to_numeric(
        price[c], errors="coerce"
    )

print("전체 주가 행:", len(price))

base = price[
    (price["date"] == BASE)
    & (price["folder_date"] <= BASE)
].copy()

base = (
    base.sort_values(["code", "folder_date"])
    .drop_duplicates("code", keep="last")
)

print("기준일 종목:", len(base))

print("\n===== 기준일 시장 구분 =====")
print(base["market"].value_counts(dropna=False))

print("\n===== 2. 분석 대상 선정 =====")

market_mask = (
    base["market"].astype(str)
    .str.contains(
        r"코스피|코스닥|KOSPI|KOSDAQ",
        case=False,
        regex=True,
        na=False
    )
)

base = base[market_mask].copy()

print("코스피·코스닥 종목:", len(base))

if base.empty:
    raise RuntimeError("시장 구분 확인 필요")

# 업종 정보 확보
sector_valid = (
    base["sector"].notna()
    & ~base["sector"].astype(str).str.strip().isin(
        ["", "nan", "None", "-", "N/A"]
    )
)

print("업종 정보 누락:", int((~sector_valid).sum()))

base = base[sector_valid].copy()

print("업종 정보 확보 종목:", len(base))
print("PBR 누락:", base["pbr"].isna().sum())
print("PBR 0:", (base["pbr"] == 0).sum())
print("PBR 음수:", (base["pbr"] < 0).sum())

# 양의 PBR과 유효 주가 확보
base = base[
    np.isfinite(base["pbr"])
    & (base["pbr"] > 0)
    & np.isfinite(base["close"])
    & (base["close"] > 0)
].copy()

# 금융업종 분류
base["is_financial"] = (
    base["sector"].astype(str)
    .str.contains(
        r"은행|증권|보험|카드|금융|캐피탈|리츠",
        regex=True,
        na=False
    )
)

# 종목명 기반 우선주 후보
base["is_preferred_candidate"] = (
    base["name"].astype(str)
    .str.contains(
        r"(?:우|우B|우C|[0-9]+우[A-Z]?)$",
        regex=True,
        na=False
    )
)

base["is_low_pbr"] = base["pbr"] < 1

print("\n===== 3. 기준일 PBR 분포 =====")

print("유효 PBR 종목:", len(base))
print("전체 업종:", base["sector"].nunique())
print("저PBR 종목:", base["is_low_pbr"].sum())
print("PBR 1 이상 종목:", (~base["is_low_pbr"]).sum())

print(
    "전체 저PBR 비율(%):",
    round(base["is_low_pbr"].mean() * 100, 4)
)

print("금융업종 종목:", base["is_financial"].sum())

print(
    "우선주 후보:",
    base["is_preferred_candidate"].sum()
)

print("\n===== PBR 기초통계 =====")
print(base["pbr"].describe().round(4))

# 기준일 전체 유효 PBR 종목 저장
save_csv(base, "step1_baseline_pbr_all.csv")

base.to_parquet(
    OUT / "step1_baseline_pbr_all.parquet",
    index=False
)

low = base[base["is_low_pbr"]].copy()

save_csv(low, "step1_low_pbr_stocks.csv")

low.to_parquet(
    OUT / "step1_low_pbr_stocks.parquet",
    index=False
)


def sector_summary(df, threshold=1.0):

    d = df.copy()

    d["low"] = d["pbr"] < threshold

    total_low = d["low"].sum()
    market_ratio = d["low"].mean()

    s = (
        d.groupby("sector")
        .agg(
            n_stocks=("code", "nunique"),
            n_low=("low", "sum"),
            pbr_median=("pbr", "median"),
            pbr_mean=("pbr", "mean")
        )
        .reset_index()
    )

    s["n_other"] = s["n_stocks"] - s["n_low"]

    s["low_ratio_pct"] = (
        s["n_low"] / s["n_stocks"] * 100
    )

    s["share_of_all_low_pct"] = (
        s["n_low"] / total_low * 100
        if total_low > 0 else np.nan
    )

    # 전체 시장 대비 저PBR 집중도
    s["concentration_ratio"] = (
        (s["n_low"] / s["n_stocks"]) / market_ratio
        if market_ratio > 0 else np.nan
    )

    return s


summary = sector_summary(base)

summary = summary.sort_values(
    "n_low", ascending=False
)

save_csv(summary, "step1_sector_pbr_summary_all.csv")

# 비율 비교 시 소수 종목 업종의 영향 완화
main = summary[
    summary["n_stocks"] >= 5
].copy()

save_csv(main, "step1_sector_pbr_summary_main.csv")

print("\n===== 4. 업종별 저PBR 종목 수 상위 15개 =====")

show = [
    "sector", "n_stocks", "n_low",
    "low_ratio_pct", "share_of_all_low_pct",
    "concentration_ratio"
]

print(
    summary[show]
    .head(15)
    .round(4)
    .to_string(index=False)
)

print("\n===== 5. 업종별 저PBR 비율 상위 15개 =====")
print("최소 5종목 충족 업종:", len(main))

print(
    main.sort_values(
        "low_ratio_pct", ascending=False
    )[show]
    .head(15)
    .round(4)
    .to_string(index=False)
)

print("\n===== 저PBR 비율 하위 10개 업종 =====")

print(
    main.sort_values("low_ratio_pct")
    [show]
    .head(10)
    .round(4)
    .to_string(index=False)
)

print("\n===== 6. 저PBR 종목의 업종 집중도 =====")

for n in [5, 10, 15]:

    share = (
        summary.head(n)["share_of_all_low_pct"].sum()
    )

    print(
        f"상위 {n}개 업종의 저PBR 종목 비중:",
        round(share, 4), "%"
    )

print("\n===== 금융업종과 비금융업종 비교 =====")

finance_summary = (
    base.groupby("is_financial")
    .agg(
        n_stocks=("code", "nunique"),
        n_low=("is_low_pbr", "sum"),
        pbr_median=("pbr", "median")
    )
    .reset_index()
)

finance_summary["low_ratio_pct"] = (
    finance_summary["n_low"]
    / finance_summary["n_stocks"] * 100
)

print(
    finance_summary.round(4).to_string(index=False)
)

save_csv(
    finance_summary,
    "step1_financial_nonfinancial.csv"
)

print("\n===== 7. 민감도 분석 =====")

settings = [
    ("기본: PBR 1 미만", base, 1.0, 5),

    ("PBR 0.7 미만", base, 0.7, 5),

    (
        "금융업종 제외",
        base[~base["is_financial"]],
        1.0, 5
    ),

    (
        "우선주 후보 제외",
        base[~base["is_preferred_candidate"]],
        1.0, 5
    ),

    ("최소 10종목", base, 1.0, 10)
]

sensitivity = []
rankings = []

basic_rank = (
    main.sort_values(
        ["low_ratio_pct", "sector"],
        ascending=[False, True]
    )
    .head(10)["sector"]
    .tolist()
)

for label, df, threshold, min_stocks in settings:

    s = sector_summary(df, threshold)

    eligible = s[
        s["n_stocks"] >= min_stocks
    ].copy()

    eligible = eligible.sort_values(
        ["low_ratio_pct", "sector"],
        ascending=[False, True]
    )

    top10 = eligible.head(10)["sector"].tolist()

    overlap = len(
        set(top10) & set(basic_rank)
    )

    sensitivity.append({
        "definition": label,
        "n_stocks": len(df),
        "n_low": int((df["pbr"] < threshold).sum()),
        "low_ratio_pct": (
            (df["pbr"] < threshold).mean() * 100
        ),
        "n_eligible_sectors": len(eligible),
        "top10_overlap": overlap,
        "top3_sectors": ", ".join(top10[:3])
    })

    eligible["definition"] = label
    rankings.append(eligible)

sensitivity = pd.DataFrame(sensitivity)

print(
    sensitivity.round(4).to_string(index=False)
)

save_csv(sensitivity, "step1_sensitivity.csv")

save_csv(
    pd.concat(rankings, ignore_index=True),
    "step1_sensitivity_sector_rankings.csv"
)

# 그림 1. 업종별 저PBR 종목 수
top = (
    summary.head(15)
    .sort_values("n_low")
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    top["sector"],
    top["n_low"],
    color="#5684AE"
)

ax.set_xlabel("저PBR 종목 수")
ax.set_title("업종별 저PBR 종목 수 상위 15개")

for i, v in enumerate(top["n_low"]):
    ax.text(v, i, f" {v}", va="center")

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step1_low_pbr_count.png",
    bbox_inches="tight"
)
plt.close(fig)

# 그림 2. 업종 내 저PBR 비율
top = (
    main.sort_values(
        "low_ratio_pct", ascending=False
    )
    .head(15)
    .sort_values("low_ratio_pct")
)

market_ratio = base["is_low_pbr"].mean() * 100

fig, ax = plt.subplots(figsize=(11, 7))

ax.barh(
    top["sector"],
    top["low_ratio_pct"],
    color="#5684AE"
)

ax.axvline(
    market_ratio,
    color="#C44E52",
    linestyle="--",
    label=f"전체 시장: {market_ratio:.1f}%"
)

for i, (_, row) in enumerate(top.iterrows()):
    ax.text(
        row["low_ratio_pct"],
        i,
        f" {row['low_ratio_pct']:.1f}%"
        f" ({int(row['n_low'])}/{int(row['n_stocks'])})",
        va="center",
        fontsize=9
    )

ax.set_xlim(0, 120)
ax.set_xlabel("업종 내 저PBR 종목 비율 (%)")
ax.set_title("저PBR 비율 상위 15개 업종")
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step1_low_pbr_ratio.png",
    bbox_inches="tight"
)
plt.close(fig)

# 그림 3. 저PBR 종목의 업종별 누적 집중도
ordered = summary.sort_values(
    "n_low", ascending=False
).reset_index(drop=True)

ordered["cumulative_share"] = (
    ordered["share_of_all_low_pct"].cumsum()
)

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    np.arange(1, len(ordered) + 1),
    ordered["cumulative_share"],
    color="#356C9B",
    linewidth=2
)

for n in [5, 10, 15]:
    if n <= len(ordered):

        y = ordered.loc[n - 1, "cumulative_share"]

        ax.scatter(n, y, color="#C44E52")

        ax.annotate(
            f"{n}개: {y:.1f}%",
            (n, y),
            xytext=(5, -15),
            textcoords="offset points"
        )

ax.set_xlabel("저PBR 종목 수 기준 상위 업종 수")
ax.set_ylabel("전체 저PBR 종목 누적 비중 (%)")
ax.set_title("저PBR 종목의 업종별 집중도")
ax.set_ylim(0, 105)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "step1_low_pbr_concentration.png",
    bbox_inches="tight"
)
plt.close(fig)

# 그림 4. 민감도 분석
fig, ax = plt.subplots(figsize=(10, 5))

ax.barh(
    sensitivity["definition"],
    sensitivity["top10_overlap"],
    color="#91B8A5"
)

ax.set_xlim(0, 10.8)
ax.set_xticks(range(11))
ax.invert_yaxis()

for i, v in enumerate(sensitivity["top10_overlap"]):
    ax.text(v, i, f" {v}/10", va="center")

ax.set_xlabel("기본 분석 상위 10개 업종과 일치하는 수")
ax.set_title("저PBR 업종 순위의 민감도 분석")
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

