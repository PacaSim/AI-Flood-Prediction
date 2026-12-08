import sqlite3
import uvicorn
from fastapi import FastAPI, HTTPException
from typing import List, Dict

app = FastAPI()
DB_PATH = "flood_db.sqlite"

@app.get("/predict/{district}")
async def get_district_samples(district: str):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row 
    cursor = conn.cursor()
    
    # 쿼리 실행
    cursor.execute(
        "SELECT sample_type, score FROM risk_samples WHERE district = ?", 
        (district,)
    )
    rows = cursor.fetchall()
    conn.close()
    
    if not rows:
        raise HTTPException(status_code=404, detail="데이터가 없습니다.")
    
    results = []
    for row in rows:
        results.append({
            "type": row["sample_type"],
            "score": row["score"]
        })
        
    return {
        "district": district,
        "results": results,
        "status": "success"
    }

# 이 부분이 있어야 'python main.py'로 실행됩니다.
if __name__ == "__main__":
    print("🚀 서버를 시작합니다: http://0.0.0.0:8001")
    uvicorn.run(app, host="0.0.0.0", port=8001)