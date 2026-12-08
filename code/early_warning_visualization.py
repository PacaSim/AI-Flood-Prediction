"""
조기 경보 시각화 코드
Test set 전체에서 침수가 발생한 케이스들의 평균 예측 확률을 보여주는 그래프
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# GPU 로그 레벨 조정
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 한글 폰트 설정 (matplotlib에서 한글 표시)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# ==============================
# 설정
# ==============================
DATA_PATH_X = '/home/sjh/workspace/PBL-1/code/lstm_X_integrated.csv'
DATA_PATH_Y = '/home/sjh/workspace/PBL-1/code/lstm_y_integrated.csv'
MODEL_PATH = '/home/sjh/workspace/PBL-1/code/best_model.keras'
TIME_STEPS = 144
FEATURES = 2
TEST_SIZE = 0.2
RANDOM_STATE = 42
OUTPUT_PATH = 'early_warning_demo.png'

def load_and_split_data():
    """데이터 로드 및 train/test 분리"""
    print("[INFO] Loading data...")
    df_X = pd.read_csv(DATA_PATH_X)
    df_y = pd.read_csv(DATA_PATH_Y)

    X_data = df_X.values
    y_data = df_y.values.ravel()

    # Train/Test 분리 (80:20)
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_data
    )

    print(f"[INFO] Train set: {len(X_train)} samples")
    print(f"[INFO] Test set: {len(X_test)} samples")
    print(f"[INFO] Train flood cases: {np.sum(y_train == 1)}")
    print(f"[INFO] Test flood cases: {np.sum(y_test == 1)}")

    return X_train, X_test, y_train, y_test, df_X.columns

def select_all_flood_cases(y_test):
    """Test set에서 실제 침수가 발생한 모든 케이스 선택"""
    flood_indices = np.where(y_test == 1)[0]

    if len(flood_indices) == 0:
        raise ValueError("No flood cases (label=1) found in test set!")

    print(f"[INFO] Found {len(flood_indices)} flood cases in test set")
    return flood_indices

def extract_time_series(X_row, columns):
    """
    X 데이터에서 강우량과 하수관로 수위 시계열 추출

    X_row shape: (288,) -> rain_t0, sewer_t0, rain_t1, sewer_t1, ..., rain_t143, sewer_t143
    """
    # 144 time steps, 2 features로 reshape
    reshaped = X_row.reshape(TIME_STEPS, FEATURES)

    rainfall = reshaped[:, 0]  # rain 데이터 (t0 ~ t143)
    sewer_level = reshaped[:, 1]  # sewer 데이터 (t0 ~ t143)

    return rainfall, sewer_level

def compute_progressive_predictions(X_row, model, scaler):
    """
    시간에 따른 예측 확률 계산 (조기 경보 시뮬레이션)

    t=144에서 침수 발생
    각 시점 t에서, 과거 144 time steps를 사용하여 예측

    예:
    - t=144: [t0 ~ t143] 데이터로 예측 -> 이것이 실제 침수 시점의 예측
    - t=143: [t0 ~ t142, padding] 데이터로 예측
    - t=100: [t0 ~ t99, padding] 데이터로 예측

    단, 최소 24 time steps 이상의 데이터가 있어야 예측 가능하다고 가정
    """

    # 원본 데이터 reshape
    full_sequence = X_row.reshape(TIME_STEPS, FEATURES)

    # 예측 확률 저장
    predictions = []
    time_points = []

    # t=24부터 t=144까지 예측 (최소 24 time steps 필요)
    for t in range(24, TIME_STEPS + 1):
        # 현재 시점까지의 데이터 추출
        current_data = full_sequence[:t, :]  # shape: (t, 2)

        # 144 time steps로 패딩 (뒷부분을 0으로 채움)
        if t < TIME_STEPS:
            padding = np.zeros((TIME_STEPS - t, FEATURES))
            padded_sequence = np.vstack([current_data, padding])
        else:
            padded_sequence = current_data

        # 정규화
        padded_flat = padded_sequence.reshape(-1)  # (288,)
        scaled = scaler.transform(padded_flat.reshape(1, -1))  # (1, 288)

        # LSTM 입력 형태로 변환
        lstm_input = scaled.reshape(1, TIME_STEPS, FEATURES)  # (1, 144, 2)

        # 예측
        pred_prob = model.predict(lstm_input, verbose=0)[0][0]

        predictions.append(pred_prob)
        time_points.append(t)

    return np.array(time_points), np.array(predictions)

def create_visualization(rainfall_mean, rainfall_std, time_points, predictions_mean, predictions_std,
                        num_cases, save_path):
    """
    Test set 전체 침수 케이스의 평균 및 통계 시각화
    - 평균 강우량 + 표준편차 범위 (왼쪽 y축)
    - 평균 예측 확률 + 신뢰구간 (오른쪽 y축)
    - 조기 경보 영역 강조
    """

    fig, ax1 = plt.subplots(figsize=(14, 6))

    # 배경색 설정 (깔끔한 흰색)
    fig.patch.set_facecolor('white')
    ax1.set_facecolor('#f8f9fa')

    time_axis = np.arange(TIME_STEPS)

    # ============ 1. 평균 강우량 + 표준편차 범위 (왼쪽 y축) ============
    color_rain = '#2E86DE'
    ax1.set_xlabel('Time Step (10 min intervals)', fontsize=14, fontweight='bold', labelpad=10)
    ax1.set_ylabel('Rainfall (mm)', color=color_rain, fontsize=14, fontweight='bold', labelpad=10)

    # 평균 강우량
    ax1.bar(time_axis, rainfall_mean, color=color_rain, alpha=0.6, width=1.0, label='Mean Rainfall')

    # 표준편차 범위 (에러바)
    ax1.errorbar(time_axis[::12], rainfall_mean[::12], yerr=rainfall_std[::12],
                fmt='none', ecolor=color_rain, alpha=0.4, capsize=3, capthick=1.5)

    ax1.tick_params(axis='y', labelcolor=color_rain, labelsize=11)
    ax1.tick_params(axis='x', labelsize=11)
    ax1.set_ylim([0, max(rainfall_mean + rainfall_std) * 1.2])

    # ============ 2. 평균 예측 확률 + 신뢰구간 (오른쪽 y축) ============
    ax2 = ax1.twinx()
    color_pred = '#10AC84'
    ax2.set_ylabel('Flood Probability', color=color_pred, fontsize=14, fontweight='bold', labelpad=10)

    # 평균 예측 확률
    ax2.plot(time_points, predictions_mean, color=color_pred, linewidth=3.5,
             marker='o', markersize=5, label=f'Mean Flood Probability (n={num_cases})', alpha=1.0, zorder=5)

    # 신뢰구간 (평균 ± 표준편차)
    ax2.fill_between(time_points,
                     np.maximum(predictions_mean - predictions_std, 0),
                     np.minimum(predictions_mean + predictions_std, 1.0),
                     color=color_pred, alpha=0.2, label='±1 Std Dev', zorder=4)

    ax2.tick_params(axis='y', labelcolor=color_pred, labelsize=11)
    ax2.set_ylim([0, 1.05])
    ax2.grid(True, alpha=0.15, linestyle='--', linewidth=0.8, zorder=0)

    # 임계값 선 (0.5)
    ax2.axhline(y=0.5, color='#636e72', linestyle='--', linewidth=2.5,
                alpha=0.7, label='Threshold (0.5)', zorder=3)

    # ============ 조기 경보 영역 강조 ============
    early_warning_indices = np.where(predictions_mean > 0.5)[0]
    if len(early_warning_indices) > 0:
        first_warning_idx = early_warning_indices[0]
        first_warning_time = time_points[first_warning_idx]
        lead_time = TIME_STEPS - 1 - first_warning_time

        # 조기 경보 영역 배경색
        ax1.axvspan(first_warning_time, TIME_STEPS-1,
                    color='#FFEAA7', alpha=0.35, zorder=1)

        # 첫 경보 시점 표시
        ax1.axvline(x=first_warning_time, color='#FD79A8', linestyle='-',
                    linewidth=3, alpha=0.9, label=f'First Warning (t={first_warning_time})', zorder=4)

        print(f"\n[RESULT] Average early warning detected at t={first_warning_time}")
        print(f"[RESULT] Average lead time before flood: {lead_time} time steps ({lead_time * 10} minutes)")
        print(f"[RESULT] Average prediction probability at first warning: {predictions_mean[first_warning_idx]:.4f}")

    # 범례 (깔끔하게 정리)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
              loc='upper left', fontsize=11, framealpha=0.95,
              edgecolor='gray', fancybox=True, shadow=True)

    # 제목
    ax1.set_title(f'Early Warning System for Flood Prediction (Test Set, N={num_cases} flood cases)',
                  fontsize=17, fontweight='bold', pad=15)

    # 레이아웃 조정
    fig.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n[INFO] Visualization saved to: {save_path}")
    plt.show()

def main():
    # 1. 데이터 로드 및 train/test 분리
    X_train, X_test, y_train, y_test, columns = load_and_split_data()

    # 2. Test set에서 모든 침수 케이스 선택
    flood_indices = select_all_flood_cases(y_test)

    # 3. 모델 로드
    print(f"\n[INFO] Loading model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)

    # 4. 스케일러 준비 (train set으로 fit)
    print(f"\n[INFO] Fitting scaler on train set...")
    scaler = StandardScaler()
    scaler.fit(X_train)

    # 5. 모든 침수 케이스에 대해 예측 수행
    print(f"\n[INFO] Computing predictions for all {len(flood_indices)} flood cases in test set...")

    all_predictions = []
    all_rainfalls = []
    all_sewer_levels = []

    for i, flood_idx in enumerate(flood_indices):
        if (i + 1) % 10 == 0:
            print(f"  - Processing case {i+1}/{len(flood_indices)}...")

        X_flood = X_test[flood_idx]

        # 시계열 데이터 추출
        rainfall, sewer_level = extract_time_series(X_flood, columns)
        all_rainfalls.append(rainfall)
        all_sewer_levels.append(sewer_level)

        # 시간에 따른 예측 확률 계산
        time_points, predictions = compute_progressive_predictions(X_flood, model, scaler)
        all_predictions.append(predictions)

    # 6. 통계 계산 (평균 및 표준편차)
    print(f"\n[INFO] Computing statistics across all flood cases...")

    all_predictions = np.array(all_predictions)  # shape: (num_cases, num_time_points)
    all_rainfalls = np.array(all_rainfalls)  # shape: (num_cases, TIME_STEPS)

    predictions_mean = np.mean(all_predictions, axis=0)
    predictions_std = np.std(all_predictions, axis=0)

    rainfall_mean = np.mean(all_rainfalls, axis=0)
    rainfall_std = np.std(all_rainfalls, axis=0)

    print(f"  - Mean rainfall range: [{rainfall_mean.min():.2f}, {rainfall_mean.max():.2f}] mm")
    print(f"  - Mean prediction range: [{predictions_mean.min():.4f}, {predictions_mean.max():.4f}]")
    print(f"  - Final prediction (at t=143): {predictions_mean[-1]:.4f} ± {predictions_std[-1]:.4f}")

    # 7. 시각화
    print(f"\n[INFO] Creating visualization...")
    create_visualization(rainfall_mean, rainfall_std, time_points, predictions_mean, predictions_std,
                        len(flood_indices), OUTPUT_PATH)

    print("\n[INFO] Process completed successfully!")
    print(f"[INFO] Analyzed {len(flood_indices)} flood cases from test set")

if __name__ == "__main__":
    main()
