# app/main.py
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.api.routers import router


# Tạo app FastAPI (giống @SpringBootApplication)
app = FastAPI(
    title="Fish Detect",
    description="Hệ thống phát hiện & theo dõi đường bơi cá thần tiên bằng ESP32-CAM + YOLOv8",
    version="1.0.0",
    docs_url="/docs",      # Swagger UI
    redoc_url="/redoc"     # ReDoc UI
)

# Mount static nếu sau này muốn thêm ảnh, video demo
# app.mount("/static", StaticFiles(directory="static"), name="static")

# Include tất cả route
app.include_router(router)

@app.get("/health")
async def health_check():
    return {"status": "ok", "project": "fish-detect", "camera_url": ""}

# Chạy bằng: poetry run dev  → uvicorn app.main:app --reload