from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.home() / "stock_project"
OUT = ROOT / "common1_analysis"
SRC = ROOT / "corrected" / "price_trading_days.parquet"

a = pd.read_csv(OUT / "initial_ranking.csv", dtype={"code": str})
b = pd.read_csv(OUT / "final_ranking.csv", dtype={"code": str})

for x in (a, b):
    x["code"] = x["code"].str.zfill(6)
    x["sector"] = x["sector"].fillna("업종 미분류")

# 1. 업종별 시가총액 합계 순위
def sector_ranking(x, suffix):
    result = (
        x.groupby("sector", as_index=False)
        .agg(
            total_cap=("mktcap_100mn", "sum"),
            stock_count=("code", "nunique")
        )
        .sort_values(
            ["total_cap", "sector"],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )
    result[f"rank_{suffix}"] = np.arange(1, len(result)+1)
    return result.rename(columns={
        "total_cap": f"cap_{suffix}",
        "stock_count": f"count_{suffix}"
    })

sa = sector_ranking(a, "initial")
sb = sector_ranking(b, "final")

sector = sa.merge(sb, on="sector", how="outer")

sector["rank_change"] = (
    sector["rank_final"] - sector["rank_initial"]
)

sector["abs_rank_change"] = sector["rank_change"].abs()

sector = sector.sort_values(
    "rank_final", na_position="last"
)

sector.to_csv(
    OUT / "sector_marketcap_rank_change.csv",
    index=False, encoding="utf-8-sig"
)

# 2. 상위 30위 업종 구성
def top30_sector(x, label):
    return (
        x.nsmallest(30, "rank")
        .groupby("sector")
        .size()
        .rename(label)
    )

composition = pd.concat([
    top30_sector(a, "initial_count"),
    top30_sector(b, "final_count")
], axis=1).fillna(0).astype(int)

composition["count_change"] = (
    composition["final_count"] -
    composition["initial_count"]
)

composition = composition.sort_values(
    ["count_change", "final_count"],
    ascending=[False, False]
)

composition.to_csv(
    OUT / "top30_sector_composition.csv",
    encoding="utf-8-sig"
)

# 3. 기간 중 순위 변화
df = pd.read_parquet(
    SRC,
    columns=[
        "date", "code", "name", "market",
        "sector", "mktcap_100mn"
    ]
)

df["date"] = pd.to_datetime(df["date"])
df["code"] = df["code"].astype(str).str.zfill(6)
df["mktcap_100mn"] = pd.to_numeric(
    df["mktcap_100mn"], errors="coerce"
)

df = df[
    df["mktcap_100mn"].gt(0) &
    df["date"].notna()
].copy()

market = df["market"].fillna("").astype(str).str.upper()

df = df[
    market.str.contains(
        "코스피|코스닥|KOSPI|KOSDAQ",
        regex=True
    )
].copy()

name = df["name"].fillna("").astype(str)

excluded = name.str.contains(
    r"ETF|ETN|스팩|SPAC|리츠|인프라|"
    r"KODEX|TIGER|RISE|ACE |SOL |"
    r"PLUS |TIMEFOLIO|HANARO|KOSEF|"
    r"KBSTAR|ARIRANG",
    case=False, regex=True
)

preferred = name.str.contains(
    r"(?:우|우B|우C|우선주|[0-9]+우B?)$",
    regex=True
)

df = df[~excluded & ~preferred].copy()

df = (
    df.sort_values(
        ["date", "code", "mktcap_100mn"],
        ascending=[True, True, False]
    )
    .drop_duplicates(["date", "code"])
)

start = pd.Timestamp("2024-04-15")
end = pd.Timestamp("2026-09-02")

# 각 분기의 마지막 유효 관측일
period = df[
    df["date"].between(start, end)
].copy()

period["quarter"] = period["date"].dt.to_period("Q")

quarter_dates = (
    period.groupby("quarter")["date"]
    .max()
    .tolist()
)

dates = sorted(set([start, end] + quarter_dates))

initial_codes = set(a.head(30)["code"])

records = []
ranks = []

for day in dates:
    x = period[period["date"] == day].copy()
    x = x.sort_values(
        ["mktcap_100mn", "code"],
        ascending=[False, True]
    ).reset_index(drop=True)

    x["rank"] = np.arange(1, len(x)+1)

    top = set(x.head(30)["code"])

    records.append({
        "date": day.date().isoformat(),
        "observed_stocks": len(x),
        "initial_top30_stayed": len(top & initial_codes),
        "initial_top30_retention_pct":
            len(top & initial_codes) / 30 * 100
    })

    tracked = x[x["code"].isin(initial_codes)].copy()
    tracked["date"] = day.date().isoformat()

    ranks.append(
        tracked[["date", "code", "name", "rank"]]
    )

pd.DataFrame(records).to_csv(
    OUT / "quarterly_top30_retention.csv",
    index=False, encoding="utf-8-sig"
)

pd.concat(ranks, ignore_index=True).to_csv(
    OUT / "quarterly_initial_top30_ranks.csv",
    index=False, encoding="utf-8-sig"
)

print("\n===== 업종별 시가총액 순위 변화 =====")
print(
    sector[
        ["sector", "rank_initial", "rank_final",
         "rank_change", "count_initial", "count_final"]
    ].head(25).to_string(index=False)
)

print("\n===== 상위 30위 업종 구성 변화 =====")
print(composition.to_string())

print("\n===== 분기별 초기 상위 30위 유지 =====")
print(pd.DataFrame(records).to_string(index=False))

print("\n저장 완료:", OUT)
