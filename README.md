# AI 기반 침수 예측 (AI-Flood-Prediction)

서울시 자치구별 **강수량**과 **하수관로 수위** 시계열 데이터를 이용해 도시 침수 발생 여부를 예측하는 LSTM 모델과, 예측 결과를 제공하는 간단한 API 서버입니다. (PBL-1 프로젝트)

![Early Warning Demo](early_warning_demo.png)

## 개요

- **입력:** 침수 시점 직전 24시간(10분 간격 × 144 step)의 `[강수량, 하수관로 수위]` 시계열 → `(144, 2)`
- **출력:** 침수 발생 확률 (0~1, 임계값 0.5로 이진 분류)
- **라벨:**
  - Positive(1): 침수흔적도 기반 실제 침수 발생 시점·위치
  - Negative(0): 침수 이력이 있는 격자에서 무작위로 뽑은, 침수가 없었던 시점
- **데이터 출처:** 기상청 초단기실황 API(1시간 강수량 RN1), 서울시 하수관로 수위 현황(2020–2024), 침수흔적도

## 모델

```
LSTM(64) → Dropout(0.2) → Dense(1, sigmoid)
optimizer=adam, loss=binary_crossentropy
```

- 5-Fold 교차검증 + EarlyStopping(patience=5), epochs=50, batch_size=64
- 입력은 StandardScaler로 정규화

## 결과

| 지표 | 값 |
|---|---|
| ROC AUC | 0.9983 |
| 정상(0) 정답률 | 0.99 (1543 / 1552) |
| 침수(1) 정답률 | 0.96 (1492 / 1552) |

| ROC Curve | Confusion Matrix (5-fold) |
|---|---|
| ![ROC](roc_curve_loaded.png) | ![CM](code/confusion_matrix_custom_20251207_050632.png) |

자치구별 정확도 (테스트셋) — 상세 수치: [`district_accuracy_result.csv`](district_accuracy_result.csv)

![District Accuracy](district_accuracy.png)

### 조기 경보

테스트셋의 침수 사례 1,552건에 대해 시점별로 예측 확률을 계산한 결과, 평균 예측 확률이 t=142에서 임계값 0.5를 넘어, 침수 발생 시점(t=143)보다 약 10분 앞서 경보를 낼 수 있음을 확인했습니다 (`code/early_warning_visualization.py`).

## 폴더 구조

```
.
├── app/                         # 예측 결과 서빙
│   ├── main.py                  # FastAPI 서버 (GET /predict/{district}, port 8001)
│   ├── batch_predict.py         # 구별 최신 데이터 예측 → SQLite(risk_scores) 저장
│   └── test.py                  # 시뮬레이션 데이터로 API 호출 테스트
├── code/                        # 데이터 수집·전처리·학습·평가
│   ├── get_rainfall.py          # 침수 사례별 24시간 강수량 수집 (기상청 API)
│   ├── get0label.py             # Negative(0) 샘플 생성
│   ├── preprocessing.ipynb      # 침수흔적도 ↔ 기상청 격자 매핑
│   ├── add_water-level.ipynb    # 하수관로 수위 데이터 병합
│   ├── PBL_preprocessing.ipynb  # LSTM 입력 시퀀스(X, y) 생성
│   ├── train.py                 # LSTM 5-Fold 학습
│   ├── test.py                  # 평가 (ROC, 자치구별 정확도)
│   ├── early_warning_visualization.py  # 조기 경보 시각화
│   ├── best_model.keras         # 최종 모델
│   └── lstm_y_*.csv, output.csv # 라벨 및 결과 데이터
├── checkpoint/                  # Fold별 best 모델 (best_model_fold_1~5.keras)
├── check_db.py                  # 구별 Positive/Negative 샘플 예측 → SQLite(risk_samples) 저장
├── check.py                     # DB 내용 확인
└── flood_db.sqlite              # 예측 결과 DB
```

## 실행 방법

```bash
pip install -r requirements.txt

# 1) 학습
python code/train.py

# 2) 평가
python code/test.py

# 3) 예측 결과를 DB에 저장한 뒤 API 서버 실행
python check_db.py
python app/main.py        # http://localhost:8001/predict/동작구
```

데이터 수집 스크립트(`get_rainfall.py`, `get0label.py`)는 기상청 API 키가 필요합니다.

```bash
export KMA_SERVICE_KEY="발급받은_키"
```

> 코드 안의 데이터·모델 경로(`/home/sjh/workspace/PBL-1/...`)는 실행 환경에 맞게 수정해야 합니다.

## 데이터

원본 및 중간 데이터(강수량, 하수관로 수위, 침수흔적도, 자치구별 `.pkl` 청크, `lstm_X_*.csv` 등)는 용량이 커서(수 GB) 저장소에 포함하지 않았습니다.
