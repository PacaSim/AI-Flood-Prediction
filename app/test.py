import requests
import json
import numpy as np
import matplotlib.pyplot as plt # 그래프 확인용 (없으면 주석 처리)

# API 주소 (포트 확인: 8000 또는 8001)
URL = "http://127.0.0.1:8001/predict"

def generate_flood_data(steps=144):
    """
    24시간(10분 단위 144 step) 동안의 폭우 및 침수 상황을 시뮬레이션
    """
    data_list = []
    
    # 0~144 사이의 x축 생성
    x = np.linspace(0, 20, steps)
    
    # 1. 강수량 (Rainfall): 중간(10~14시간째)에 폭우가 쏟아지는 종 모양 분포
    # 가우시안 분포 형태 활용
    rainfall = 50 * np.exp(-(x - 10)**2 / 4) 
    # 약간의 노이즈(불규칙성) 추가 및 음수 제거
    rainfall += np.random.normal(0, 1, steps)
    rainfall = np.maximum(rainfall, 0)
    
    # 2. 수위 (Water Level): 강수량보다 조금 늦게 반응하여 상승 (Lag 효과)
    # 비가 온 뒤 누적되어 수위가 오르는 형태 시뮬레이션
    water_level = np.zeros(steps)
    current_water = 0.5 # 평상시 수위 0.5m
    
    for i in range(steps):
        # 수위는 전 시점 수위 + (현재 강수량의 일부 유입) - (자연 배수)
        inflow = rainfall[i] * 0.05  # 빗물 유입 계수
        outflow = current_water * 0.02 # 배수 계수
        
        current_water = current_water + inflow - outflow
        
        # 수위가 너무 낮아지지 않게 보정
        if current_water < 0.5: current_water = 0.5
        
        water_level[i] = current_water

    # 3. 데이터 포맷팅 (소수점 둘째자리까지)
    for r, w in zip(rainfall, water_level):
        data_list.append({
            "rainfall": round(float(r), 2),
            "water_level": round(float(w), 2)
        })
        
    return data_list

if __name__ == "__main__":
    # 1. 144개 데이터 생성
    print("🌊 144개의 시뮬레이션 데이터 생성 중...")
    history_data = generate_flood_data(144)
    
    # 생성된 데이터의 일부(앞, 뒤) 확인
    print(f"데이터 길이: {len(history_data)}")
    print(f"첫 3개: {history_data[:3]}")
    print(f"마지막 3개: {history_data[-3:]}")
    print("-" * 30)

    # 2. API 전송 payload 구성
    payload = {"history": history_data}

    # (옵션) JSON 파일로 저장해서 눈으로 보고 싶다면 주석 해제
    # with open("simulation_data.json", "w") as f:
    #     json.dump(payload, f, indent=2)

    # 3. 서버로 전송
    try:
        print(f"🚀 {URL} 로 데이터 전송 시작...")
        response = requests.post(URL, json=payload)
        
        if response.status_code == 200:
            result = response.json()
            print("\n✅ 예측 성공!")
            print(f"결과: {result}")
            print(f"예측된 침수 위험도(또는 수위): {result['prediction']}")
        else:
            print(f"\n❌ 오류 발생: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"\n❌ 연결 실패: 서버가 켜져 있는지 확인하세요.\n에러: {e}")