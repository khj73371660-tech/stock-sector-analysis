from __future__ import annotations

import os
import re
import json
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from lxml import html

ROOT = Path("/mnt/data/stock")
OUT = Path.home() / "stock_project" / "full_data"
PRICE_DIR = OUT / "price"
FIN_DIR = OUT / "financial"
LOG_DIR = OUT / "logs"

for d in (PRICE_DIR, FIN_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

DATE_RE = re.compile(r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일")
NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

METRICS = [
    "매출액", "영업이익", "당기순이익", "영업이익률",
    "순이익률", "ROE(지배주주)", "부채비율", "당좌비율",
    "유보율", "EPS(원)", "PER(배)", "BPS(원)",
    "PBR(배)", "주당배당금(원)", "시가배당률(%)", "배당성향(%)"
]

def txt(node):
    return " ".join(node.xpath(".//text()")).strip()

def num(value):
    match = NUM_RE.search(value or "")
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None

def first(items, label):
    for x in items:
        if x.startswith(label + " "):
            return x[len(label):].strip()
    return ""

def parse_file(path):
    p = Path(path)
    folder_date = p.parent.name
    result = {
        "price": None,
        "financial": None,
        "error": None,
    }

    try:
        doc = html.fromstring(p.read_bytes())
        blind = [
            " ".join(x.text_content().split())
            for x in doc.xpath(
                "//dl[contains(concat(' ',normalize-space(@class),' '),' blind ')]/dd"
            )
        ]

        if not blind:
            raise ValueError("blind_block_missing")

        dm = DATE_RE.search(blind[0])
        if not dm:
            raise ValueError("date_missing")
        date = f"{int(dm.group(1)):04d}-{int(dm.group(2)):02d}-{int(dm.group(3)):02d}"

        name = first(blind, "종목명")
        code_raw = first(blind, "종목코드")
        cm = re.search(r"\b([0-9A-Z]{6})\b", code_raw)
        if not cm:
            raise ValueError("code_missing")
        code = cm.group(1)

        market_match = re.search(r"코스피|코스닥|코넥스", code_raw)

        price = {
            "date": date,
            "folder_date": folder_date,
            "code": code,
            "name": name,
            "market": market_match.group(0) if market_match else None,
            "close": num(first(blind, "현재가")),
            "prev_close": num(first(blind, "전일가")),
            "open": num(first(blind, "시가")),
            "high": num(first(blind, "고가")),
            "low": num(first(blind, "저가")),
            "volume": num(first(blind, "거래량")),
            "value_mn": num(first(blind, "거래대금")),
            "mktcap_100mn": num(doc.xpath("string(//*[@id='_market_sum'])")),
            "per": num(doc.xpath("string(//*[@id='_per'])")),
            "pbr": num(doc.xpath("string(//*[@id='_pbr'])")),
            "sector": " ".join(doc.xpath(
                "//div[contains(concat(' ',normalize-space(@class),' '),"
                "' trade_compare ')]//h4//a//text()"
            )).strip() or None,
        }

        if price["close"] is None:
            raise ValueError("close_missing")

        tables = doc.xpath(
            "//table[contains(concat(' ',normalize-space(@class),' '),"
            "' tb_type1_ifrs ')]"
        )

        if len(tables) != 1:
            raise ValueError(f"financial_table_count_{len(tables)}")

        rows = tables[0].xpath(".//tr")
        if len(rows) < 4:
            raise ValueError("financial_rows_too_few")

        period_cells = rows[1].xpath("./th")
        basis_cells = rows[2].xpath("./th | ./td")

        periods = [txt(x) for x in period_cells]
        bases = [txt(x) for x in basis_cells]

        if len(periods) != 10:
            raise ValueError(f"period_count_{len(periods)}")

        if len(bases) != len(periods):
            raise ValueError("accounting_basis_count_mismatch")

        financial = {
            "date": date,
            "folder_date": folder_date,
            "code": code,
            "name": name,
        }

        for i, period in enumerate(periods):
            typ = "annual" if i < 4 else "quarter"
            financial[f"{typ}_period_{i+1 if typ == 'annual' else i-3}"] = period
            financial[f"{typ}_basis_{i+1 if typ == 'annual' else i-3}"] = bases[i]
            financial[f"{typ}_estimate_{i+1 if typ == 'annual' else i-3}"] = "(E)" in period

        found = set()
        for row in rows[3:]:
            labels = row.xpath("./th")
            values = row.xpath("./td")
            if not labels:
                continue

            metric = txt(labels[0])
            if metric not in METRICS:
                continue

            if len(values) != len(periods):
                raise ValueError(f"value_count_mismatch_{metric}_{len(values)}")

            found.add(metric)

            for i, cell in enumerate(values):
                typ = "annual" if i < 4 else "quarter"
                idx = i + 1 if typ == "annual" else i - 3
                raw = txt(cell)
                financial[f"{typ}_{metric}_{idx}"] = num(raw)
                financial[f"{typ}_{metric}_raw_{idx}"] = raw

        if found != set(METRICS):
            missing = sorted(set(METRICS) - found)
            raise ValueError("financial_metrics_missing:" + ",".join(missing))

        canonical = json.dumps(financial, ensure_ascii=False, sort_keys=True, default=str)
        financial["financial_hash"] = hashlib.sha256(canonical.encode()).hexdigest()

        result["price"] = price
        result["financial"] = financial

    except Exception as exc:
        if "price" in locals() and price.get("close") is not None:
            result["price"] = price

        result["error"] = {
            "folder_date": folder_date,
            "file": p.name,
            "reason": f"{type(exc).__name__}: {exc}"[:300],
        }

    return result

def process_day(day_path):
    day = Path(day_path)
    price_out = PRICE_DIR / f"{day.name}.parquet"
    fin_out = FIN_DIR / f"{day.name}.parquet"
    log_out = LOG_DIR / f"{day.name}.jsonl"

    if price_out.exists() and fin_out.exists() and log_out.exists():
        return day.name, "skip", 0, 0

    files = sorted(day.glob("*.html"))
    prices, financials, errors = [], [], []

    for path in files:
        r = parse_file(path)
        if r["price"] is not None:
            prices.append(r["price"])
        if r["financial"] is not None:
            financials.append(r["financial"])
        if r["error"] is not None:
            errors.append(r["error"])

    def save_atomic(df, target):
        tmp = target.with_name("." + target.name + f".{os.getpid()}.tmp")
        try:
            df.to_parquet(tmp, index=False, engine="pyarrow")
            tmp.replace(target)
        finally:
            if tmp.exists():
                tmp.unlink()

    save_atomic(pd.DataFrame(prices), price_out)
    save_atomic(pd.DataFrame(financials), fin_out)

    tmp_log = log_out.with_name("." + log_out.name + f".{os.getpid()}.tmp")
    try:
        with tmp_log.open("w", encoding="utf-8") as f:
            for e in errors:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        tmp_log.replace(log_out)
    finally:
        if tmp_log.exists():
            tmp_log.unlink()

    return day.name, "done", len(prices), len(errors)

def main():
    days = sorted(
        p for p in ROOT.iterdir()
        if p.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.name)
    )

    print(f"전체 날짜 폴더: {len(days):,}")
    print(f"전체 HTML 파일: {sum(1 for d in days for _ in d.glob('*.html')):,}")
    print(f"저장 위치: {OUT}")
    print("처리를 시작합니다.", flush=True)

    workers = 8
    pending = [
        d for d in days
        if not (
            (PRICE_DIR / f"{d.name}.parquet").exists()
            and (FIN_DIR / f"{d.name}.parquet").exists()
            and (LOG_DIR / f"{d.name}.jsonl").exists()
        )
    ]

    print(f"이미 완료: {len(days)-len(pending):,}")
    print(f"처리 대상: {len(pending):,}", flush=True)

    done = skipped = failed = total_price = total_errors = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_day, str(d)): d.name for d in pending}
        for i, future in enumerate(as_completed(futures), 1):
            day = futures[future]
            try:
                name, status, n, e = future.result()
                if status == "done":
                    done += 1
                else:
                    skipped += 1
                total_price += n
                total_errors += e
                print(
                    f"[{i}/{len(pending)}] {name} {status}"
                    f" | 주가 {n:,} | 오류 {e:,}",
                    flush=True
                )
            except Exception as exc:
                failed += 1
                print(f"[{i}/{len(pending)}] {day} ERROR {exc}", flush=True)

    print("\n===== 전체 처리 결과 =====")
    print("완료 날짜:", done)
    print("건너뛴 날짜:", skipped)
    print("실패 날짜:", failed)
    print("이번 실행 주가 행:", f"{total_price:,}")
    print("이번 실행 오류 파일:", f"{total_errors:,}")
    print("주가 Parquet:", len(list(PRICE_DIR.glob("*.parquet"))))
    print("재무 Parquet:", len(list(FIN_DIR.glob("*.parquet"))))
    print("오류 로그:", len(list(LOG_DIR.glob("*.jsonl"))))

if __name__ == "__main__":
    main()
