import sqlite3

# 설정
DB_PATH = "flood_db.sqlite"
TABLE_NAME = "risk_scores"

def show_all_data_basic():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # 데이터 조회
        cursor.execute(f"SELECT * FROM {TABLE_NAME}")
        rows = cursor.fetchall()
        
        # 컬럼 이름 조회 (헤더 출력을 위해)
        column_names = [description[0] for description in cursor.description]
        
        print(f"📊 테이블 '{TABLE_NAME}' 전체 데이터:")
        print(f"헤더: {column_names}")
        print("-" * 50)
        
        if not rows:
            print("데이터가 없습니다.")
        else:
            for row in rows:
                print(row)
                
        conn.close()
        
    except sqlite3.OperationalError:
        print(f"❌ 에러: 테이블 '{TABLE_NAME}'이 존재하지 않는 것 같습니다.")
    except Exception as e:
        print(f"❌ 에러 발생: {e}")

if __name__ == "__main__":
    show_all_data_basic()