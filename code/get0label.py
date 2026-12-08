import pandas as pd
import requests
import time
import json
import random
from datetime import datetime, timedelta

# --- [사용자 설정] ---
SERVICE_KEY = "YOUR_SERVICE_KEY_HERE"
INPUT_CSV = "/home/sjh/workspace/PBL-1/data/with_grid/final_flood_with_grid.csv"
OUTPUT_CSV = "negative_samples_label_0.csv"
TARGET_SAMPLE_COUNT = 9381
SAMPLING_START_DATE = datetime(2013, 1, 1)
SAMPLING_END_DATE = datetime(2024, 12, 31)
API_URL = "https://apihub.kma.go.kr/api/typ02/openApi/Vilage_2.0/getUltraSrtNcst"



def get_weather_data(base_date, base_time, nx, ny):
    """
    (이전과 동일) 1회 API 호출로 1시간 강수량(RN1)을 가져옵니다.
    API 제한을 준수하기 위해 0.05초 대기합니다.
    """
    params = {
        'serviceKey': SERVICE_KEY,
        'numOfRows': '100',
        'pageNo': '1',
        'dataType': 'JSON',
        'base_date': base_date,
        'base_time': base_time,
        'nx': str(nx),
        'ny': str(ny)
    }
    
    # API QPS
    time.sleep(0.05) 
    
    try:
        response = requests.get(API_URL, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if data['response']['header']['resultCode'] == '00':
                items = data['response']['body']['items']['item']
                for item in items:
                    if item['category'] == 'RN1':
                        return item['obsrValue']
                return "0" # RN1 데이터 없는 경우 (강수없음)
            else:
                if data['response']['header']['resultCode'] == '03': # NODATA_ERROR
                    return "0" 
                print(f"  [API Warn] {data['response']['header']['resultMsg']} (Date: {base_date}, Time: {base_time})")
                return None # API 오류 시 None 반환
        else:
            print(f"  [HTTP Error] Status Code: {response.status_code} (Date: {base_date}, Time: {base_time})")
            return None # HTTP 오류 시 None 반환
            
    except Exception as e:
        print(f"  [Request Error] {e} (Date: {base_date}, Time: {base_time})")
        return None # 기타 오류 시 None 반환


def get_24hr_rain_sum(base_datetime_t0, nx, ny):
    total_rain = 0.0
    
    for i in range(25): # t-0 부터 t-24 까지 총 25회
        target_time = base_datetime_t0 - timedelta(hours=i)
        base_date_api = target_time.strftime('%Y%m%d')
        base_time_api = target_time.strftime('%H00') 
        
        rn1_value_str = get_weather_data(base_date_api, base_time_api, nx, ny)
        
        if rn1_value_str is None:
            return None 
        
        try:
            total_rain += float(rn1_value_str)
        except ValueError:
            continue # "자료없음" 등의 문자열이 오면 0으로 처리

    return total_rain


def load_positive_data_helpers(filepath):
    print(f"Loading positive data from {filepath} for location/time validation...")
    try:
        df = pd.read_csv(filepath, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='cp949')
    except FileNotFoundError:
        print(f"Error: Input file not found at {filepath}")
        return None, None
        
    # 1. 샘플링할 '위치' 목록 생성
    df_unique_locs = df[['격자 X', '격자 Y']].drop_duplicates()
    # (nx, ny) 튜플의 리스트로 변환
    unique_locations = [tuple(x) for x in df_unique_locs.to_numpy()]
    
    # 2. 중복 검사를 위한 '룩업 셋(Set)' 생성 (검색 속도가 매우 빠름)
    positive_lookup = set()
    for index, row in df.iterrows():
        try:
            date_str = str(int(row['침수시작년월일']))
            time_val = str(int(row['침수시작시간']))
            
            if len(time_val) <= 2:
                time_str_hour = time_val.zfill(2) # '3' -> '03'
            else:
                time_str_hour = time_val.zfill(4)[:2] # '930' -> '09'
            
            nx = int(row['격자 X'])
            ny = int(row['격자 Y'])
            
            # (X좌표, Y좌표, 'YYYYMMDD', 'HH')
            key = (nx, ny, date_str, time_str_hour)
            positive_lookup.add(key)
        except:
            continue # 원본 데이터에 형식이 안맞는 것이 있다면 스킵

    print(f"Loaded {len(unique_locations)} unique locations.")
    print(f"Loaded {len(positive_lookup)} positive flood events for lookup.")
    return unique_locations, positive_lookup


def main():
    # 1. 원본 침수 데이터 로드 (위치 샘플링 + 중복 검사용)
    unique_locations, positive_lookup = load_positive_data_helpers(INPUT_CSV)
    if unique_locations is None:
        return

    # 2. [재시작 기능] 기존에 생성된 '미발생' 샘플이 있다면 불러오기
    negative_samples_list = []
    try:
        df_existing = pd.read_csv(OUTPUT_CSV)
        negative_samples_list = df_existing.to_dict('records')
        print(f"Resuming... Found {len(negative_samples_list)} existing negative samples in {OUTPUT_CSV}")
    except FileNotFoundError:
        print(f"Starting new negative sampling. Target: {TARGET_SAMPLE_COUNT} samples.")

    # 3. 날짜 샘플링을 위한 범위 설정
    total_days_in_range = (SAMPLING_END_DATE - SAMPLING_START_DATE).days
    
    total_attempts = 0

    # 4. 목표 수량(TARGET_SAMPLE_COUNT)에 도달할 때까지 무한 반복
    while len(negative_samples_list) < TARGET_SAMPLE_COUNT:
        
        total_attempts += 1
        
        
        # (1) 침수 이력이 있는 (nx, ny) 중 하나를 무작위 선택
        nx, ny = random.choice(unique_locations)
        
        # (2) 시간 샘플링: 설정된 날짜/시간 범위에서 무작위 시점 선택
        random_day_offset = random.randint(0, total_days_in_range)
        random_hour = random.randint(0, 23)
        sampled_dt_t0 = SAMPLING_START_DATE + timedelta(days=random_day_offset, hours=random_hour)

        # --- [검증 단계] ---
        
        # (3) 중복 검증: (위치, 날짜, 시간)이 '침수 발생' 데이터에 있는지 확인
        date_str_key = sampled_dt_t0.strftime('%Y%m%d')
        hour_str_key = sampled_dt_t0.strftime('%H')
        lookup_key = (nx, ny, date_str_key, hour_str_key)
        
        if lookup_key in positive_lookup:
            if total_attempts % 100 == 0:
                print(f"[Attempt {total_attempts}] Skipped: Positive flood case found.")
            continue # -> 침수 사례이므로 Label 0으로 부적합. 다시 샘플링.

        # (4) 강수량 필터링: API 호출로 24시간 총 강수량 확인
        print(f"\n[Attempt {total_attempts}] Checking sample (Loc: {nx},{ny} Time: {sampled_dt_t0})...")
        
        total_rain = get_24hr_rain_sum(sampled_dt_t0, nx, ny)

        if total_rain is None:
            print("  -> Skipped: API Error during rain check (e.g., 401 Unauthorized). Check SERVICE_KEY.")
            # 401 오류 등이 계속되면 스크립트 중지
            if input("Continue? (y/n): ").lower() != 'y':
                break
            continue

        if total_rain == 0:
            if total_attempts % 100 == 0:
                 print(f"  -> Skipped: No rain (Total Rain = 0).")
            continue # -> 비가 안 왔으므로 학습에 부적합. 다시 샘플링.

        # --- [샘플 추가 및 저장] ---
        
        # (5) 최종 통과: (중복X, 강수량>0)
        print(f"  *** SUCCESS! Found sample {len(negative_samples_list) + 1} / {TARGET_SAMPLE_COUNT} ***")
        print(f"  -> (Total Rain: {total_rain:.2f}mm)")
        
        new_sample = {
            '침수시작년월일': sampled_dt_t0.strftime('%Y%m%d'),
            '침수시작시간': sampled_dt_t0.strftime('%H%M'), # 00분으로 저장
            '격자 X': nx,
            '격자 Y': ny
        }
        negative_samples_list.append(new_sample)

        # [중요] 스크립트가 중단되어도 데이터를 잃지 않도록 10개마다 저장
        if len(negative_samples_list) % 10 == 0:
            print(f"--- Saving progress ({len(negative_samples_list)} samples) to {OUTPUT_CSV} ---")
            pd.DataFrame(negative_samples_list).to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

    # 최종 저장
    print(f"--- Final Save. Total {len(negative_samples_list)} samples saved to {OUTPUT_CSV} ---")
    pd.DataFrame(negative_samples_list).to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    print("Label 0 negative sampling complete.")

if __name__ == "__main__":
    main()