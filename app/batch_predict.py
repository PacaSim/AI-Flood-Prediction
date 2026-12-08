import pandas as pd
import numpy as np
import tensorflow as tf
import sqlite3

# 1. 설정
TARGET_DISTRICTS = ['동작구', '영등포구', '서초구']
DB_PATH = "flood_db.sqlite"
MODEL_PATH = "/home/sjh/workspace/PBL-1/checkpoint/best_model.keras"

# 파일 경로 설정
FILE_X_PATH = '/home/sjh/workspace/PBL-1/code/lstm_X_integrated_district.csv'
FILE_Y_PATH = '/home/sjh/workspace/PBL-1/code/lstm_y_integrated_district.csv'

# 모델 학습 때 사용한 Feature 컬럼명
FEATURE_COLUMNS = ['rainfall', 'water_level'] 

def save_predictions_to_db():
    print("데이터 파일 로딩 중...")
    
    # 데이터 로드
    df_X = pd.read_csv(FILE_X_PATH)
    df_y = pd.read_csv(FILE_Y_PATH)
    
    # 데이터 병합 (X + District)
    if len(df_X) != len(df_y):
        print(f"❌ 오류: 행 개수 불일치 (X: {len(df_X)}, y: {len(df_y)})")
        return

    # X 데이터 옆에 'district' 컬럼만 딱 붙임
    df_merged = pd.concat([df_X, df_y[['district']]], axis=1)
    
    # 모델 로드
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        return

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # score 컬럼은 원래 REAL이지만, 정수(0 또는 1)를 넣어도 SQLite는 문제없이 저장합니다.
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS risk_scores (
            district TEXT PRIMARY KEY,
            score INTEGER, 
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    print("🚀 구별 예측 시작 (Threshold: 0.5)...")
    
    for district in TARGET_DISTRICTS:
        # 1. 해당 구의 데이터 필터링
        district_df = df_merged[df_merged['district'] == district]
        
        if len(district_df) == 0:
            print(f"⚠️ {district}: 데이터 없음")
            continue
            
        # 2. 가장 최근 데이터 1줄(Row)만 가져오기
        last_row = district_df.iloc[-1]
        
        # 3. 'district' 컬럼을 제외하고 순수 Feature 값만 추출
        feature_values = last_row.drop('district').values.astype(float)
        
        # 4. 차원 변환 (Reshape)
        try:
            input_tensor = feature_values.reshape(1, -1, 2)
            
            # 5. 예측 및 Thresholding 적용
            prediction = model.predict(input_tensor, verbose=0)
            raw_prob = float(prediction[0][0]) # 모델이 뱉은 확률값 (0.0 ~ 1.0)
            
            # [수정됨] 0.5 기준으로 0 또는 1로 변환
            risk_score = 1 if raw_prob >= 0.5 else 0
            
            # 6. DB 저장
            cursor.execute('''
                INSERT OR REPLACE INTO risk_scores (district, score)
                VALUES (?, ?)
            ''', (district, risk_score))
            
            print(f"✅ {district}: 예측확률({raw_prob:.4f}) -> 결과값 {risk_score} 저장 완료")
            
        except ValueError as ve:
            print(f"❌ {district} 데이터 형태 에러: {ve}")
            print(f"   (가져온 데이터 개수: {len(feature_values)}개)")

    conn.commit()
    conn.close()
    print("💾 DB 업데이트 완료!")

if __name__ == "__main__":
    save_predictions_to_db()