import os
import pandas as pd
import requests
import time
import json
from datetime import datetime, timedelta

# --- 설정 ---
SERVICE_KEY = os.environ.get("KMA_SERVICE_KEY", "YOUR_SERVICE_KEY_HERE")  # 기상청 API 키는 환경변수로 설정
INPUT_CSV = "/home/sjh/workspace/PBL-1/data/with_grid/final_flood_with_grid.csv" 
OUTPUT_CSV = "training_data_with_weather_sequence_24hr.csv"
API_URL = "https://apihub.kma.go.kr/api/typ02/openApi/VilageFcstInfoService_2.0/getUltraSrtNcst"

LOOKBACK_HOURS = 24 


def get_weather_data(base_date, base_time, nx, ny):
    """
    초단기실황조회 API를 호출하여 RN1 (1시간 강수량) 값을 반환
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
    
    try:
        response = requests.get(API_URL, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            
            if data['response']['header']['resultCode'] == '00':
                items = data['response']['body']['items']['item']
                for item in items:
                    if item['category'] == 'RN1':
                        return item['obsrValue']
                return "0" 
            else:
                if data['response']['header']['resultCode'] == '03': 
                    return "0" 
                print(f"  [API Error] {data['response']['header']['resultMsg']} (Date: {base_date}, Time: {base_time})")
                return None
        else:
            print(f"  [HTTP Error] Status Code: {response.status_code} (Date: {base_date}, Time: {base_time})")
            return None
            
    except Exception as e:
        print(f"  [Request Error] {e} (Date: {base_date}, Time: {base_time})")
        return None

def main():
    print(f"Reading input CSV: {INPUT_CSV}")
    try:
        df = pd.read_csv(INPUT_CSV, encoding='utf-8') 
    except FileNotFoundError:
        print(f"Error: Input file not found at {INPUT_CSV}")
        return
    except UnicodeDecodeError:
        print("Error: Encoding mismatch. Trying 'cp949' encoding...")
        try:
            df = pd.read_csv(INPUT_CSV, encoding='cp949')
        except Exception as e:
            print(f"Error reading CSV with 'cp949': {e}")
            return
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    # CSV 열 이름 매핑
    DATE_COLUMN_NAME = '침수시작년월일'
    TIME_COLUMN_NAME = '침수시작시간'
    NX_COLUMN_NAME = '격자 X'
    NY_COLUMN_NAME = '격자 Y'
    
    print(f"CSV columns found: {list(df.columns)}")

    all_weather_data = []
    
    print(f"Starting API calls to fetch weather sequences (Lookback: {LOOKBACK_HOURS} hours)...")
    
    total_rows = len(df)
    for index, row in df.iterrows():
        
        try:
            date_val = row[DATE_COLUMN_NAME]
            time_val = row[TIME_COLUMN_NAME]
            nx_val = row[NX_COLUMN_NAME]
            ny_val = row[NY_COLUMN_NAME]
            
            print(f"\nProcessing row {index+1}/{total_rows}: (Date: {date_val}, Time: {time_val}, NX: {nx_val}, NY: {ny_val})")
            
            # 1. float -> int 로 변환 (소수점 버림)
            date_int = int(date_val)
            time_int = int(time_val)
            
            # 2. int -> str 로 변환
            date_str = str(date_int) # 예: 20130711.0 -> 20130711 -> '20130711'
            time_int_str = str(time_int) # 예: 12.0 -> 12 -> '12'

            # 3. 시간 형식 통일 (HHMM)
            if len(time_int_str) <= 2: 
                time_str = f"{time_int_str.zfill(2)}00" # '12' -> '1200', '3' -> '0300'
            else: 
                time_str = time_int_str.zfill(4) # '930' -> '0930'
                
            # 정시(HH00)
            event_time_str = f"{date_str}{time_str[:2]}00" 
            event_time_t0 = datetime.strptime(event_time_str, '%Y%m%d%H%M')

        except KeyError as e:
            print(f"  [Skipping Row] Column name error: {e}.")
            print(f"  -> Check if '{e.args[0]}' column exists in your CSV.")
            all_weather_data.append({})
            continue
        except ValueError:
            # 이 오류가 발생하는 근본 원인을 수정했으므로, 이제는 이 메시지가 뜨지 않아야 합니다.
            print(f"  [Skipping Row] Invalid date/time format after conversion: {date_val} / {time_val}")
            all_weather_data.append({})
            continue
        except Exception as e:
            print(f"  [Skipping Row] Unexpected error processing row: {e}")
            all_weather_data.append({})
            continue

        current_sequence_data = {} 

        for i in range(LOOKBACK_HOURS + 1): 
            
            target_time = event_time_t0 - timedelta(hours=i)
            base_date_api = target_time.strftime('%Y%m%d')
            base_time_api = target_time.strftime('%H00') 
            
            rn1_value = get_weather_data(base_date_api, base_time_api, nx_val, ny_val)
            
            column_name = f'RN1_t-{i}hr'
            current_sequence_data[column_name] = rn1_value
            
            if (i == 0) or (i % 6 == 0) or (i == LOOKBACK_HOURS):
                 print(f"  -> Fetched {column_name}: (Date: {base_date_api}, Time: {base_time_api}) = {rn1_value}")
            
            time.sleep(0.05) 
        
        all_weather_data.append(current_sequence_data)

    print("\nAPI calls complete.")
    
    df_weather = pd.DataFrame(all_weather_data, index=df.index)
    df_combined = pd.concat([df, df_weather], axis=1)
    
    df_combined.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    
    print(f"Successfully created new CSV with weather sequence data: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()