import pandas as pd
import numpy as np
import tensorflow as tf
import sqlite3

# --- 설정 ---
TARGET_DISTRICTS = ['동작구', '영등포구', '서초구']
DB_PATH = "flood_db.sqlite"
MODEL_PATH = "/home/sjh/workspace/PBL-1/checkpoint/best_model.keras"
FILE_X_PATH = '/home/sjh/workspace/PBL-1/code/lstm_X_integrated_district.csv'
FILE_Y_PATH = '/home/sjh/workspace/PBL-1/code/lstm_y_integrated_district.csv'

# Y 파일에서 정답 클래스(0, 1, 2)가 들어있는 컬럼명
# (확인 후 수정 필요: 'class', 'target', 'label' 등)
LABEL_COLUMN = 'label' 

def save_samples_to_db():
    print("📂 데이터 로딩 중...")
    
    df_X = pd.read_csv(FILE_X_PATH)
    df_y = pd.read_csv(FILE_Y_PATH)
    
    if len(df_X) != len(df_y):
        print("❌ 행 개수 불일치")
        return

    # X, District, Label 합치기
    # 필요한 컬럼만 선택해서 병합
    df_merged = pd.concat([df_X, df_y[['district', LABEL_COLUMN]]], axis=1)
    
    model = tf.keras.models.load_model(MODEL_PATH)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 테이블 생성 (구조 변경: type 컬럼 추가, district는 PK 아님)
    cursor.execute("DROP TABLE IF EXISTS risk_samples") # 기존 테이블 삭제 후 재생성
    cursor.execute('''
        CREATE TABLE risk_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            district TEXT,
            sample_type TEXT, 
            score REAL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    print("🚀 샘플링 및 예측 시작...")
    
    for district in TARGET_DISTRICTS:
        # 1. 해당 구 데이터 필터링
        district_df = df_merged[df_merged['district'] == district]
        
        # 2. Positive(침수)와 Negative(정상) 샘플 하나씩 추출
        # 가정: 0=Negative, 2=Positive (데이터에 따라 1이 Positive일 수도 있음)
        samples = {
            'Positive': district_df[district_df[LABEL_COLUMN] == 1],
            'Negative': district_df[district_df[LABEL_COLUMN] == 0]
        }
        
        for sample_type, sample_rows in samples.items():
            if len(sample_rows) == 0:
                print(f"⚠️ {district} - {sample_type} 데이터가 없습니다.")
                continue
            
            # 첫 번째 데이터 하나만 가져옴
            target_row = sample_rows.iloc[0]
            
            # Feature 추출 (district, label 컬럼 제외)
            feature_values = target_row.drop(['district', LABEL_COLUMN]).values.astype(float)
            
            # Reshape (1, 144, 2)
            input_tensor = feature_values.reshape(1, -1, 2)
            
            # 예측
            prediction = model.predict(input_tensor, verbose=0)
            risk_score = float(prediction[0][0])
            
            # DB 저장
            cursor.execute('''
                INSERT INTO risk_samples (district, sample_type, score)
                VALUES (?, ?, ?)
            ''', (district, sample_type, risk_score))
            
            print(f"✅ {district} [{sample_type}]: 예측값 {risk_score:.4f}")

    conn.commit()
    conn.close()
    print("💾 DB 저장 완료!")

if __name__ == "__main__":
    save_samples_to_db()