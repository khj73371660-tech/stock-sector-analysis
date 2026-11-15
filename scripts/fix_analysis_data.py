from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from lxml import html
import pandas as pd
import re

ROOT = Path("/mnt/data/stock")
PROJECT = Path.home() / "stock_project"
PRICE_DIR = PROJECT / "full_data" / "price"
OUT_DIR = PROJECT / "corrected"
CORRECTED_DIR = OUT_DIR / "price"

CORRECTED_DIR.mkdir(parents=True, exist_ok=True)

def parse_market_cap(raw):
    if not raw:
        return None

    s = re.sub(r"\s+", " ", str(raw)).strip()
    nums = re.findall(r"\d[\d,]*", s)

    if not nums:
        return None

    values = [int(x.replace(",", "")) for x in nums]

    if "조" in s:
        jo = values[0]
        eok = values[1] if len(values) > 1 else 0
        return jo * 10000 + eok

    return values[0]

def extract_one(args):
    folder_date, code = args
    folder = ROOT / folder_date

    # 두 가지 파일명 규칙 모두 지원
    candidates = [
        folder / f"{code}.html",
        *folder.glob(f"*_{code}.html")
    ]

    path = next((p for p in candidates if p.exists()), None)

    if path is None:
        return code, None, "missing_file"

    try:
        doc = html.fromstring(path.read_bytes())
        raw = doc.xpath("string(//*[@id='_market_sum'])")
        value = parse_market_cap(raw)

        if value is None:
            return code, None, "market_cap_empty"

        return code, value, None

    except Exception as e:
        return code, None, str(e)

files = sorted(PRICE_DIR.glob("*.parquet"))
all_prices = []
errors = []

for i, file in enumerate(files, 1):
    df = pd.read_parquet(file)
    folder_date = str(df["folder_date"].iloc[0])[:10]
    df["code"] = df["code"].astype(str).str.zfill(6)

    jobs = [(folder_date, code) for code in df["code"]]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(extract_one, jobs))

    cap_map = {}
    for code, value, error in results:
        if error:
            errors.append((folder_date, code, error))
        else:
            cap_map[code] = value

    df["mktcap_100mn"] = df["code"].map(cap_map)

    df.to_parquet(CORRECTED_DIR / file.name, index=False)
    all_prices.append(df)

    missing = df["mktcap_100mn"].isna().sum()

    print(
        f"[{i}/{len(files)}] {folder_date} 완료 "
        f"| {len(df):,}행 | 시가총액 누락 {missing:,}"
    )

price = pd.concat(all_prices, ignore_index=True)

OUT_DIR.mkdir(exist_ok=True)
price.to_parquet(OUT_DIR / "price_all_corrected.parquet", index=False)

price["date"] = pd.to_datetime(price["date"], errors="coerce")
price["folder_date"] = pd.to_datetime(
    price["folder_date"], errors="coerce"
)

price["_exact_date"] = (
    price["folder_date"] == price["date"]
).astype(int)

price = price.sort_values(
    ["date", "code", "_exact_date", "folder_date"],
    ascending=[True, True, False, False]
)

trading = price.drop_duplicates(
    ["date", "code"], keep="first"
).drop(columns=["_exact_date"])

trading.to_parquet(
    OUT_DIR / "price_trading_days.parquet",
    index=False
)

if errors:
    pd.DataFrame(
        errors,
        columns=["folder_date", "code", "error"]
    ).to_csv(
        OUT_DIR / "market_cap_errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n===== 최종 처리 결과 =====")
print("전체 행:", f"{len(price):,}")
print("시가총액 정상:", f"{price['mktcap_100mn'].notna().sum():,}")
print("시가총액 누락:", f"{price['mktcap_100mn'].isna().sum():,}")
print("오류 건수:", len(errors))
print("결과 위치:", OUT_DIR)
