from pathlib import Path
import pandas as pd

project = Path.home() / "stock_project"
source = project / "full_data"
output = project / "analysis"

output.mkdir(exist_ok=True)

def combine(folder, output_name, label):
    files = sorted(folder.glob("*.parquet"))

    print(f"\n===== {label} 통합 =====")
    print("파일 수:", len(files))

    if not files:
        raise RuntimeError(f"{folder}에 Parquet 파일이 없습니다.")

    frames = []

    for i, path in enumerate(files, 1):
        df = pd.read_parquet(path)

        # 날짜 폴더 정보가 없으면 파일명에서 보충
        if "folder_date" not in df.columns:
            df["folder_date"] = path.stem

        frames.append(df)

        if i % 100 == 0:
            print(f"읽기 진행: {i}/{len(files)}")

    combined = pd.concat(frames, ignore_index=True)

    destination = output / output_name
    combined.to_parquet(destination, index=False, compression="snappy")

    print("총 행 수:", f"{len(combined):,}")
    print("컬럼 수:", len(combined.columns))
    print("컬럼:", list(combined.columns))
    print("날짜 수:", combined["folder_date"].nunique())
    print("고유 종목 수:", combined["code"].nunique()
          if "code" in combined.columns else "code 컬럼 없음")
    print("저장:", destination)

    return combined

# 1. 주가 통합
price = combine(
    source / "price",
    "price_all.parquet",
    "주가 데이터"
)

# 2. 재무제표 통합
financial = combine(
    source / "financial",
    "financial_all.parquet",
    "재무제표 데이터"
)

# 3. 연결 가능 여부 확인
print("\n===== 주가·재무제표 연결 점검 =====")

keys = ["folder_date", "code"]

if not all(k in price.columns for k in keys):
    print("주가 데이터에 연결 키가 없어 병합하지 않았습니다.")

elif not all(k in financial.columns for k in keys):
    print("재무 데이터에 연결 키가 없어 병합하지 않았습니다.")

else:
    price_dup = price.duplicated(keys).sum()
    finance_dup = financial.duplicated(keys).sum()

    print("주가 중복 키:", f"{price_dup:,}")
    print("재무 중복 키:", f"{finance_dup:,}")

    price_keys = price[keys].drop_duplicates()
    finance_keys = financial[keys].drop_duplicates()

    matched = price_keys.merge(finance_keys, on=keys, how="inner")

    print("주가 고유 종목-날짜:", f"{len(price_keys):,}")
    print("재무 고유 종목-날짜:", f"{len(finance_keys):,}")
    print("공통 종목-날짜:", f"{len(matched):,}")
    print("주가 기준 재무 연결률:",
          f"{len(matched) / len(price_keys) * 100:.2f}%"
          if len(price_keys) else "계산 불가")

    # 양쪽 모두 종목-날짜당 한 행일 때만 병합
    if price_dup == 0 and finance_dup == 0:
        joined = price.merge(
            financial,
            on=keys,
            how="left",
            suffixes=("_price", "_finance"),
            validate="one_to_one"
        )

        joined_path = output / "stock_master_all.parquet"
        joined.to_parquet(
            joined_path,
            index=False,
            compression="snappy"
        )

        print("\n병합 완료:", joined_path)
        print("병합 행 수:", f"{len(joined):,}")
    else:
        print(
            "\n중복 키가 있어 자동 병합은 보류했습니다."
            "\n주가와 재무제표 통합본은 각각 안전하게 저장했습니다."
        )

print("\n===== 작업 완료 =====")
print("결과 폴더:", output)
