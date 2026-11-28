# 정부의 이념 성향과 국정 지지율에 따라 한국인의 일본·중국 호감도는 달라지는가?

CAS1100-01 프로젝트 · 김정우 (2024121001)

## 실행 환경
- Python 3.10 이상
- 패키지: `pandas`, `numpy`, `scipy`, `matplotlib` (statsmodels 불필요 — 회귀/HAC 표준오차 직접 구현)

```bash
git clone https://github.com/2024121001/cas1100-project
cd cas1100-project
pip install -r requirements.txt
python main.py
```

한글 그래프를 위해 Noto Sans CJK / 나눔고딕 / 맑은 고딕 / AppleGothic 중 하나가 필요합니다(자동 탐색, 없으면 경고 후 진행).

## 폴더 구조
```
data/
  gallup_approval_quarterly.csv   # 한국갤럽 분기별 직무 긍정률 (52행)
  hrc_favorability.csv            # 한국리서치 일본·중국·미국 감정온도 (46개 조사 시점)
  events.csv                      # 외교 사건 구간 (직접 생성)
  merged_dataset.csv              # main.py 실행 시 자동 생성되는 분석용 결합 데이터
src/
  preprocess.py   # 적재·검증·시점 정렬·신규 컬럼·사건 더미
  stats.py        # Welch t, 순열검정, OLS + Newey-West 표준오차
  analysis.py     # 가설 1~3 검증, 정부 내 비교, 사건 사례
  plots.py        # 그래프 4종
main.py           # 전체 파이프라인 실행
output/           # 결과표(csv), results.txt, fig1~fig4.png
```

## 출처
- 한국갤럽 데일리 오피니언 제678호 「역대 대통령 직무 수행 평가 1988-2026」
- 한국리서치 「여론 속의 여론」 제376-2호(2026.4.22) 주요 5개국 호감도 추이표, 제390-2호(2026.7.29) 결과표
