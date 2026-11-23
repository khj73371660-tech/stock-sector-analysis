from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.home() / "stock_project"
SRC = ROOT / "corrected" / "price_trading_days.parquet"
OUT = ROOT / "common1_analysis"
OUT.mkdir(exist_ok=True)

df = pd.read_parquet(SRC)

needed = ["date", "code", "name", "market",
          "sector", "mktcap_100mn"]
missing = [c for c in needed if c not in df.columns]
if missing:
    raise ValueError(f"필수 컬럼 없음: {missing}")

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["code"] = df["code"].astype(str).str.zfill(6)
df["mktcap_100mn"] = pd.to_numeric(
    df["mktcap_100mn"], errors="coerce"
)

df = df.dropna(subset=["date", "mktcap_100mn"])
df = df[df["mktcap_100mn"] > 0].copy()

# 시장명 정규화
def normalize_market(x):
    s = str(x).upper().replace(" ", "")
    if "KOSPI" in s or "코스피" in s:
        return "KOSPI"
    if "KOSDAQ" in s or "코스닥" in s:
        return "KOSDAQ"
    return "OTHER"

df["market_clean"] = df["market"].map(normalize_market)

# KOSDAQ을 KOSPI보다 먼저 확인해야 함
df.loc[
    df["market"].astype(str).str.upper().str.contains(
        "KOSDAQ|코스닥", regex=True, na=False
    ),
    "market_clean"
] = "KOSDAQ"

df = df[df["market_clean"].isin(["KOSPI", "KOSDAQ"])]

# 보통주 후보 필터: 상품 및 우선주 제외
name = df["name"].fillna("").astype(str)
sector = df["sector"].fillna("").astype(str)

excluded_name = name.str.contains(
    r"ETF|ETN|스팩|SPAC|리츠|인프라|"
    r"KODEX|TIGER|RISE|ACE |SOL |"
    r"PLUS |TIMEFOLIO|HANARO|KOSEF|"
    r"KBSTAR|ARIRANG",
    case=False, regex=True
)

# 일반적인 우선주 명칭 패턴
preferred = name.str.contains(
    r"(?:우|우B|우C|우선주|[0-9]+우B?)$",
    regex=True
)

df = df[~excluded_name & ~preferred].copy()

# 동일 날짜·종목 중복 확인
dups = df.duplicated(["date", "code"]).sum()
print("중복 날짜-종목 행:", dups)

df = df.sort_values(
    ["date", "code", "mktcap_100mn"],
    ascending=[True, True, False]
).drop_duplicates(["date", "code"], keep="first")

# 양 시장 모두 존재하고 종목 수가 충분한 날짜
coverage = (
    df.groupby(["date", "market_clean"])["code"]
      .nunique()
      .unstack(fill_value=0)
)

for m in ["KOSPI", "KOSDAQ"]:
    if m not in coverage:
        coverage[m] = 0

# 초기 코스피 단독 수집일 배제
valid = coverage[
    (coverage["KOSPI"] >= 500) &
    (coverage["KOSDAQ"] >= 500)
]

if len(valid) < 2:
    raise RuntimeError(
        "양 시장의 종목 수가 충분한 비교 날짜가 없습니다. "
        "market 컬럼 값을 확인해야 합니다."
    )

start, end = valid.index.min(), valid.index.max()

def snapshot(day):
    x = df[df["date"] == day].copy()
    x = x.sort_values(
        ["mktcap_100mn", "code"],
        ascending=[False, True]
    )
    x["rank"] = np.arange(1, len(x) + 1)
    return x[
        ["code", "name", "sector", "market_clean",
         "mktcap_100mn", "rank"]
    ]

a = snapshot(start)
b = snapshot(end)

a.to_csv(OUT / "initial_ranking.csv",
         index=False, encoding="utf-8-sig")
b.to_csv(OUT / "final_ranking.csv",
         index=False, encoding="utf-8-sig")

# 상위 30위 유지 및 신규 진입
initial_top = a.head(30)
final_top = b.head(30)

initial_codes = set(initial_top["code"])
final_codes = set(final_top["code"])

stayed = initial_codes & final_codes
entered = final_codes - initial_codes
exited = initial_codes - final_codes

initial_top[
    initial_top["code"].isin(stayed)
].to_csv(
    OUT / "stayed_top30.csv",
    index=False, encoding="utf-8-sig"
)

final_top[
    final_top["code"].isin(entered)
].to_csv(
    OUT / "entered_top30.csv",
    index=False, encoding="utf-8-sig"
)

initial_top[
    initial_top["code"].isin(exited)
].to_csv(
    OUT / "exited_top30.csv",
    index=False, encoding="utf-8-sig"
)

# 업종별 신규 진입
new_sector = (
    final_top[final_top["code"].isin(entered)]
    .groupby("sector")
    .size()
    .reset_index(name="entered_count")
    .sort_values("entered_count", ascending=False)
)

new_sector.to_csv(
    OUT / "new_entries_by_sector.csv",
    index=False, encoding="utf-8-sig"
)

# 양 시점 모두 관측된 종목의 순위 변화
merged = a.merge(
    b, on="code", suffixes=("_initial", "_final")
)

merged["rank_change"] = (
    merged["rank_final"] - merged["rank_initial"]
)
merged["abs_rank_change"] = merged["rank_change"].abs()

sector_move = (
    merged.groupby("sector_initial")
    .agg(
        stock_count=("code", "size"),
        mean_abs_rank_change=("abs_rank_change", "mean"),
        median_abs_rank_change=("abs_rank_change", "median"),
        mean_signed_rank_change=("rank_change", "mean")
    )
    .reset_index()
    .rename(columns={"sector_initial": "sector"})
    .sort_values("mean_abs_rank_change", ascending=False)
)

sector_move.to_csv(
    OUT / "sector_rank_movement.csv",
    index=False, encoding="utf-8-sig"
)

merged.to_csv(
    OUT / "individual_rank_changes.csv",
    index=False, encoding="utf-8-sig"
)

# 정의 변경: 상위 20, 30, 50위
sensitivity = []

for n in [20, 30, 50]:
    left = set(a.head(n)["code"])
    right = set(b.head(n)["code"])
    overlap = len(left & right)

    sensitivity.append({
        "top_n": n,
        "stayed": overlap,
        "entered": n - overlap,
        "retention_pct": overlap / n * 100
    })

pd.DataFrame(sensitivity).to_csv(
    OUT / "top_n_sensitivity.csv",
    index=False, encoding="utf-8-sig"
)

print("\n===== 공통 질문 1번 분석 결과 =====")
print("비교 시작:", start.date())
print("비교 종료:", end.date())
print("초기 종목 수:", len(a))
print("최종 종목 수:", len(b))
print("상위 30위 유지:", len(stayed))
print("상위 30위 신규 진입:", len(entered))
print("상위 30위 이탈:", len(exited))
print("상위 30위 유지율:", f"{len(stayed)/30*100:.2f}%")

print("\n===== 신규 진입 종목 =====")
print(
    final_top[final_top["code"].isin(entered)]
    [["rank", "name", "sector", "mktcap_100mn"]]
    .to_string(index=False)
)

print("\n===== 신규 진입 업종 =====")
print(new_sector.to_string(index=False))

print("\n===== 업종별 순위 이동 상위 15개 =====")
print(sector_move.head(15).to_string(index=False))

print("\n===== 상위 N개 기준 비교 =====")
print(pd.DataFrame(sensitivity).to_string(index=False))

print("\n결과 저장:", OUT)
