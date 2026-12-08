import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split, KFold 
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import time # 파일명에 타임스탬프 추가를 위해 import

# GPU 로그 레벨 조정 (2: WARNING 숨김)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 전역 변수 설정 (데이터세트의 클래스 개수에 맞게 수정)
CLASSES = ['Normal (0)', 'Flooding (1)'] 

def plot_confusion_matrix(y_true, y_pred, title='Confusion Matrix', save_path=None):
    """Confusion Matrix 시각화 및 저장 (이진 분류 기준)"""
    cm = confusion_matrix(y_true, y_pred)
    
    # 3개 클래스 (Negative, Equivocal, Positive)인 경우를 대비하여 len(np.unique(y_true))로 축 레이블을 설정하는 것이 더 일반적입니다.
    # 현재는 2개 클래스(0, 1) 이진 분류로 가정합니다.
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, 
                xticklabels=CLASSES, yticklabels=CLASSES) 

    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path) 
        print(f"[INFO] Confusion Matrix saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()

def create_lstm_model(TIME_STEPS, FEATURES):
    """LSTM 모델 정의 함수"""
    model = Sequential([
        LSTM(64, input_shape=(TIME_STEPS, FEATURES), return_sequences=False),
        Dropout(0.2),
        Dense(1, activation='sigmoid') # 이진 분류 (0/1)
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def main():
    # ---------------------------------------------------------
    # 1. 데이터 로드 및 초기 분리 (Test Set 20% 분리)
    # ---------------------------------------------------------
    print("[INFO] Loading data...")
    df_X = pd.read_csv('/home/sjh/workspace/PBL-1/code/lstm_X_integrated.csv')
    df_y = pd.read_csv('/home/sjh/workspace/PBL-1/code/lstm_y_integrated.csv')
    
    y_data = df_y.values.ravel() 

    # 전체 데이터에서 Test Set 20%를 먼저 분리
    X_train_val_raw, X_test_raw, y_train_val, y_test = train_test_split(
        df_X.values, y_data, test_size=0.2, random_state=42, shuffle=True, stratify=y_data
    )
    
    print(f"Total Samples: {len(df_X)}")
    print(f"Test Set Samples (20%): {len(X_test_raw)}")
    print(f"Train/Validation Samples (80%): {len(X_train_val_raw)}")

    # 스케일러 정의 및 학습/검증 데이터에 fit
    scaler = StandardScaler()
    X_train_val_scaled = scaler.fit_transform(X_train_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # LSTM 입력 변환을 위한 상수 설정
    TIME_STEPS = 144
    FEATURES = 2
    
    # Test Set의 LSTM 형태 변환
    X_test = X_test_scaled.reshape(-1, TIME_STEPS, FEATURES)
    
    # Cross-Validation에 사용될 데이터
    X_cv = X_train_val_scaled
    y_cv = y_train_val

    # ---------------------------------------------------------
    # 2. 5-Fold Cross-Validation 설정 및 수행
    # ---------------------------------------------------------
    N_SPLITS = 5
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    
    # 결과 저장용 리스트
    test_acc_list = []
    
    # !!! Confusion Matrix Aggregation을 위한 변수 추가 !!!
    # 모든 Fold의 Test Set 예측 결과를 누적합니다.
    y_pred_list_for_aggregation = [] 
    y_true_final = y_test # Test Set의 실제 레이블은 모든 Fold에서 동일

    print(f"\n[INFO] Starting {N_SPLITS}-Fold Cross-Validation...")

    for fold, (train_index, val_index) in enumerate(kf.split(X_cv, y_cv)):
        print(f"\n--- Starting Fold {fold + 1}/{N_SPLITS} ---")
        
        # Fold별 데이터 분리 및 형태 변환 (생략)
        X_train_raw_fold, X_val_raw_fold = X_cv[train_index], X_cv[val_index]
        y_train_fold, y_val_fold = y_cv[train_index], y_cv[val_index]
        X_train_fold = X_train_raw_fold.reshape(-1, TIME_STEPS, FEATURES)
        X_val_fold = X_val_raw_fold.reshape(-1, TIME_STEPS, FEATURES)

        # 모델 정의 및 학습 (생략)
        tf.keras.backend.clear_session()
        model = create_lstm_model(TIME_STEPS, FEATURES)
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        checkpoint_path = f'best_model_fold_{fold + 1}.keras'
        checkpoint = ModelCheckpoint(
            filepath=checkpoint_path, monitor='val_loss', save_best_only=True, verbose=0
        )

        model.fit(
            X_train_fold, y_train_fold,
            epochs=50, batch_size=64,
            validation_data=(X_val_fold, y_val_fold),
            callbacks=[early_stopping, checkpoint], verbose=1
        )
        print(f"[INFO] Best model for Fold {fold + 1} saved to: {checkpoint_path}")
        
        # Test Set에 대해 성능 평가 및 예측
        best_model = tf.keras.models.load_model(checkpoint_path)
        loss, acc = best_model.evaluate(X_test, y_test, verbose=0)
        print(f"Fold {fold + 1} - Test Accuracy: {acc:.4f}")
        test_acc_list.append(acc)

        # 예측 수행 및 Aggregation 리스트에 추가
        y_pred_prob = best_model.predict(X_test)
        y_pred_fold = (y_pred_prob > 0.5).astype(int).ravel()
        
        # !!! Fold별 예측 결과를 Aggregation 리스트에 추가
        y_pred_list_for_aggregation.append(y_pred_fold) 
        
    # ---------------------------------------------------------
    # 3. 최종 결과 출력 및 Aggregated Confusion Matrix 생성
    # ---------------------------------------------------------
    
    # 3-1. 정확도 및 Classification Report 평균
    print("\n" + "="*50)
    print(f"✨ Final {N_SPLITS}-Fold Cross-Validation Result ✨")
    print("="*50)
    
    avg_acc = np.mean(test_acc_list)
    std_acc = np.std(test_acc_list)
    
    print(f"Average Test Accuracy (across {N_SPLITS} folds): {avg_acc:.4f} \u00B1 {std_acc:.4f}")
    
    y_pred_matrix = np.array(y_pred_list_for_aggregation).T # Shape: (Test Samples, N_SPLITS)
    
    y_pred_final_aggregated = (np.mean(y_pred_matrix, axis=1) > 0.5).astype(int) 

    # 최종 Classification Report
    print("\n--- Aggregated Classification Report (on independent Test Set) ---")
    print(classification_report(y_true_final, y_pred_final_aggregated, target_names=CLASSES))

    # 3-3. 최종 Confusion Matrix 저장
    print("\n[INFO] Saving aggregated confusion matrix plot...")
    
    # 저장 파일명에 타임스탬프 추가
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_path_final = f'confusion_matrix_aggregated_{timestamp}.png'
    
    plot_confusion_matrix(y_true_final, 
                          y_pred_final_aggregated, 
                          title=f'Aggregated Confusion Matrix (5 Folds)', 
                          save_path=save_path_final)

    print("\n[INFO] All processes completed.")

if __name__ == "__main__":
    main()