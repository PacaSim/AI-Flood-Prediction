import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# GPU 로그 레벨 조정
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 한글 폰트 설정 (matplotlib 시각화 시 깨짐 방지, 시스템에 맞는 폰트 필요)
# 리눅스/우분투 환경 가정 (NanumGothic)
plt.rcParams['font.family'] = 'NanumGothic'
plt.rcParams['axes.unicode_minus'] = False

def plot_confusion_matrix(y_true, y_pred, title='Confusion Matrix', save_path=None):
    """Confusion Matrix 시각화"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.xticks([0.5, 1.5], ['Normal (0)', 'Flooding (1)'])
    plt.yticks([0.5, 1.5], ['Normal (0)', 'Flooding (1)'])
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"[INFO] Confusion Matrix saved to: {save_path}")
    else:
        plt.show()
    plt.close()

def plot_roc_curve(y_true, y_pred_prob, title='ROC Curve', save_path=None):
    """ROC Curve 시각화 및 AUROC 계산"""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"[INFO] ROC Curve saved to: {save_path}")
    else:
        plt.show()
    plt.close()
    
    return roc_auc

def plot_district_accuracy(accuracy_df, save_path=None):
    """[추가] 구청별 정확도 바 차트 시각화"""
    plt.figure(figsize=(12, 6))
    sns.barplot(x='District', y='Accuracy', data=accuracy_df, palette='viridis')
    plt.axhline(y=accuracy_df['Accuracy'].mean(), color='r', linestyle='--', label='Average Acc')
    
    plt.title('Accuracy by District (Test Set)')
    plt.xlabel('District')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.1)
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"[INFO] District Accuracy Plot saved to: {save_path}")
    else:
        plt.show()
    plt.close()

def main():
    # ---------------------------------------------------------
    # 1. 데이터 로드 및 전처리
    # ---------------------------------------------------------
    print("[INFO] Loading data for preprocessing...")
    df_X = pd.read_csv('/home/sjh/workspace/PBL-1/code/lstm_X_integrated_district.csv')
    df_y = pd.read_csv('/home/sjh/workspace/PBL-1/code/lstm_y_integrated_district.csv')

    # [수정] df_y에서 라벨과 구청명 분리
    # lstm_y_integrated.csv에 'label', 'district' 컬럼이 있다고 가정
    y_labels = df_y['label'].values
    districts = df_y['district'].values  # 구청명 배열

    # [수정] Train/Test Split 시 구청 정보(districts)도 함께 Split
    # random_state를 고정했으므로 학습 때와 동일하게 섞입니다.
    X_train_raw, X_test_raw, y_train, y_test, dist_train, dist_test = train_test_split(
        df_X.values, y_labels, districts, test_size=0.2, random_state=42, shuffle=True
    )

    # Scaler Fit & Transform
    scaler = StandardScaler()
    scaler.fit(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # Reshape for LSTM
    TIME_STEPS = 144
    FEATURES = 2
    X_test = X_test_scaled.reshape(-1, TIME_STEPS, FEATURES)

    # ---------------------------------------------------------
    # 2. 모델 로드
    # ---------------------------------------------------------
    model_path = '/home/sjh/workspace/PBL-1/checkpoint/best_model.keras'
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        return

    print(f"[INFO] Loading model from {model_path}...")
    loaded_model = load_model(model_path)

    # ---------------------------------------------------------
    # 3. 예측 및 평가
    # ---------------------------------------------------------
    print("[INFO] Predicting...")
    y_pred_prob = loaded_model.predict(X_test).ravel() 
    y_pred = (y_pred_prob > 0.5).astype(int)

    # (1) 기본 Accuracy 평가
    loss, acc = loaded_model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[RESULT] Total Test Accuracy: {acc:.4f}")

    # (2) Classification Report
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))

    # (3) Confusion Matrix
    plot_confusion_matrix(y_test, y_pred, save_path='confusion_matrix_loaded.png')

    # (4) AUROC
    roc_auc = plot_roc_curve(y_test, y_pred_prob, save_path='roc_curve_loaded.png')
    print(f"[RESULT] AUROC Score: {roc_auc:.4f}")
    
    # ---------------------------------------------------------
    # [추가] 4. 구청별 정확도 분석
    # ---------------------------------------------------------
    print("\n=== District-wise Accuracy Analysis ===")
    
    # 결과 데이터프레임 생성
    result_df = pd.DataFrame({
        'District': dist_test,
        'True': y_test,
        'Pred': y_pred
    })
    
    # 구청별 정확도 계산
    # (맞춘 개수 / 전체 개수)
    district_acc = result_df.groupby('District').apply(
        lambda x: (x['True'] == x['Pred']).mean()
    ).reset_index(name='Accuracy')
    
    # 데이터 개수도 확인하기 위해 count 추가
    district_count = result_df['District'].value_counts().reset_index()
    district_count.columns = ['District', 'Count']
    
    # 정확도와 개수 병합 및 정렬
    final_stats = pd.merge(district_acc, district_count, on='District')
    final_stats = final_stats.sort_values(by='Accuracy', ascending=False)
    
    print(final_stats)
    
    # CSV 저장
    final_stats.to_csv("district_accuracy_result.csv", index=False)
    print("\n[INFO] District accuracy data saved to 'district_accuracy_result.csv'")
    
    # 시각화
    plot_district_accuracy(final_stats, save_path='district_accuracy.png')

    print("\n[INFO] All evaluation processes completed.")

if __name__ == "__main__":
    main()