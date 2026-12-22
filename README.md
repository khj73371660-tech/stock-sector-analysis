# 국내 주식시장 구조와 화장품 업종 재무 특성 분석

전북대학교 통계학과 · 2026년 기말 프로젝트

- 분석 자료 기간: 2024.03.27 ~ 2026.09.02
- 1차 발표: 국내 주식시장 전체를 대상으로 공통 질문 Q1~Q4 분석
- 2차 발표: 화장품 업종 기업을 대상으로 재무제표 질문 F1~F5 분석

## 최종 보고서

**[최종 통합 보고서 열기](report/report.md)**

보고서에는 아홉 질문의 분석 정의·선행연구·자료·결과·비교·한계와 민감도, 화장품 업종의 시장 내 위치, 중간시험 산업·종목 보고서와의 비교, 재현 안내 및 AI 사용 기록을 수록했다.

## 아홉 질문의 핵심 결론

| 질문 | 핵심 결과와 한 문장 결론 |
|---|---|
| Q1 | 시작 시점 상위 30개 중 19개(63.33%)가 최종에도 유지됐고, 신규 진입은 전기장비·조선에 상대적으로 집중됐다. |
| Q2 | 13개 업종 중 반도체 누적수익률은 +305.12%, 화학은 -27.09%였으며, 누적 성과 격차는 2026.06.25 이후 일부 축소됐다. |
| Q3 | 업종 간 평균 상관은 0.4986이었고 급변일 0.8242, 보통 날 0.2508이었으나 Forbes–Rigobon 보정은 적용하지 않았다. |
| Q4 | 거래량 급증 당일 수익률 중앙값은 +3.818%였지만 이후 20거래일 중앙값은 -1.375%로 지속 상승은 확인되지 않았다. |
| F1 | 화장품 54개 기업에서 초기 영업이익률과 누적수익률의 Pearson 상관은 0.1798이었고, 제닉 제외 시 일부 집단 평균 비교가 역전됐다. |
| F2 | 화장품 62개 기업에서 최초 관측 이벤트 595건을 찾았으며, 공식 발표일과 대조한 16건의 평균 시차는 29.31일이었다. |
| F3 | 182건·27개 기업의 평균 sAPE는 38.93%, 중앙값은 17.56%였고 과대추정 비중은 58.24%였다. |
| F4 | 화장품 54개 기업의 부채비율과 연율화 변동성 Pearson 상관은 0.3390이었으나 급락기에 고부채 기업의 추가 변동성 증가가 더 크다는 가설은 지지되지 않았다. |
| F5 | 화장품 54개 기업 중 저PBR 비중은 29.63%에서 46.30%로 증가했고, 초기 저PBR 16개 중 종료 시점 해소 기업은 2개였다. |

## 질문별 상세 자료

### 1차 발표 · 국내 주식시장 전체

| 질문 | 상세 보고서 | 코드·그림 |
|---|---|---|
| Q1. 시가총액 순위 변화 | [Q1 보고서](01_common_questions/Q1_market_cap/README.md) | [Q1 자료 폴더](01_common_questions/Q1_market_cap/) |
| Q2. 업종 간 수익률 격차 | [Q2 보고서](01_common_questions/Q2_sector_returns/README.md) | [Q2 자료 폴더](01_common_questions/Q2_sector_returns/) |
| Q3. 업종 간 동행성 | [Q3 보고서](01_common_questions/Q3_sector_correlation/README.md) | [Q3 자료 폴더](01_common_questions/Q3_sector_correlation/) |
| Q4. 거래량과 가격의 관계 | [Q4 보고서](01_common_questions/Q4_volume_price/README.md) | [Q4 자료 폴더](01_common_questions/Q4_volume_price/) |

### 2차 발표 · 화장품 업종

| 질문 | 상세 보고서 | 코드·결과·그림 |
|---|---|---|
| F1. 영업이익률과 주가 성과 | [F1 종합 보고서](cosmetics_analysis/reports/F1_summary.md) | [F1 세부 보고서](cosmetics_analysis/reports/) |
| F2. 실적 정보와 주가 반응 | [F2 종합 보고서](cosmetics_analysis/reports/F2_summary.md) | [F2 세부 보고서](cosmetics_analysis/reports/) |
| F3. 실적 추정 오차 | [F3 종합 보고서](cosmetics_analysis/reports/F3_summary.md) | [F3 세부 보고서](cosmetics_analysis/reports/) |
| F4. 부채비율과 변동성 | [F4 종합 보고서](cosmetics_analysis/reports/F4_summary.md) | [F4 세부 보고서](cosmetics_analysis/reports/) |
| F5. 저PBR 기업의 변화 | [F5 종합 보고서](cosmetics_analysis/reports/F5_summary.md) | [F5 세부 보고서](cosmetics_analysis/reports/) |

화장품 업종의 통합 분석은 [F1~F5 종합 보고서](cosmetics_analysis/reports/F1_F5_summary.md), 코드와 결과 CSV는 [scripts](cosmetics_analysis/scripts/) 및 [results](cosmetics_analysis/results/), 그림은 [figures](cosmetics_analysis/figures/)에서 확인할 수 있다.

## 분석 코드와 그림의 대응

| 분석 | 주요 코드 | 주요 결과 위치 |
|---|---|---|
| Q1 | `common1_code/analyze_common1.py`, `analyze_common1_additional.py` | `Q1_market_cap/` 그림 및 서버의 `common1_analysis/` |
| Q2 | `common2_code/analyze_sector_returns_v4.py`, `analyze_sector_gap.py`, `sector_sensitivity.py` | `Q2_sector_returns/` 그림 및 서버 산출 CSV |
| Q3 | `common3_code/prepare_sector_returns.py`, `analyze_common3_top13.py`, `analyze_rolling_correlation.py`, `analyze_market_shock.py` | `Q3_sector_correlation/` 그림 및 서버 산출 CSV |
| Q4 | `code/analyze_common4_volume.py`, `common4_definition_comparison.py`, `common4_final_figure.py` | `Q4_volume_price/figures/` 및 서버 산출 CSV |
| F1 | `F1_1_margin_return.py`, `F1_2_margin_change.py`, 각 validation·figures 스크립트 | `cosmetics_analysis/results/F1_*.csv`, `figures/F1_*.png` |
| F2 | `F2_1_event_analysis.py`, `F2_2_*.py`, `F2_3_*.py` | `results/F2_*.csv`, `figures/F2_*.png` |
| F3 | `F3_1_*.py`, `F3_2_*.py`, `F3_3_*.py` | `results/F3_*.csv`, `figures/F3_*.png` |
| F4 | `F4_1_*.py`, `F4_2_*.py` | `results/F4_*.csv`, `figures/F4_*.png` |
| F5 | `F5_1_*.py`, `F5_2_*.py`, `F5_3_*.py` | `results/F5_*.csv`, `figures/F5_*.png` |

## 실행 및 재현 안내

1. Python 환경에 분석 코드에서 사용하는 패키지(주요 패키지: pandas, numpy, pyarrow, matplotlib, scipy 등)를 설치한다.
2. 교수 제공 네이버 금융 HTML 원자료를 별도로 준비한다. 원자료 HTML 및 대용량 Parquet 통합 자료는 용량·재배포 문제로 이 저장소에 포함하지 않았다.
3. 기존 코드의 입력 경로는 `Path.home() / "stock_project"` 및 `cosmetics_analysis/data/`를 기준으로 작성된 경우가 있으므로, 실행 환경에 맞게 데이터 경로를 설정하거나 코드의 경로 상수를 수정한다.
4. 주가·재무 통합 Parquet를 먼저 준비한 뒤 각 질문 폴더의 분석 스크립트를 실행한다. 화장품 분석은 F1→F2→F3→F4→F5 순서로 실행하고, 각 질문의 결과 CSV와 그림을 확인한다.
5. 각 스크립트의 출력 파일명과 저장 경로는 코드 상단의 `OUT`, `DATA`, `ROOT` 변수를 확인한다.

**재현성 한계:** 현재 저장소에는 질문별 코드와 그림, 화장품 분석 결과 CSV가 포함되어 있지만 원본 HTML과 일부 서버 전용 중간 Parquet/CSV는 공개하지 않았다. 일부 공통 질문의 결과 CSV도 저장소에 포함되어 있지 않다. 따라서 저장소만으로 원자료부터 모든 결과를 즉시 재생성할 수 있는 상태는 아니며, 원자료와 서버 전용 중간 자료를 별도로 준비해야 한다. 패키지 버전이 고정된 `requirements.txt`도 아직 제공하지 않는다. Q1의 업종별 평균 절대 종목 순위 이동은 코드에 계산 절차가 있으나 그 결과 CSV의 공개본은 없어 보고서에서 해당 수치를 새로 제시하지 않았다.

## 분석 범위 주의

- Q1~Q4는 전체 시장 또는 기준일에 선정한 13개 업종을 대상으로 한 1차 발표 분석이다.
- F1~F5는 2차 발표에서 선정한 화장품 업종 기업만을 대상으로 한다.
- `02_financial_questions/`에는 이전 전체 업종 재무 분석 자료가 남아 있으므로, 현재 최종 보고서의 화장품 F1~F5 결과와 혼동하지 않는다.
