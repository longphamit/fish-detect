# app/core/config.py
from pydantic_settings import BaseSettings
from typing import Optional
import os

class Settings(BaseSettings):
    # ==================== CẤU HÌNH CHÍNH ====================
    ESP32_CAM_URL: str = "webcam"   # sửa ở file .env
    MODEL_PATH: str = "weights/angelfish_yolov8n.pt"       # đường dẫn model YOLO

    # ==================== THÔNG TIN PROJECT ====================
    PROJECT_NAME: str = "Fish Detect"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "Đồ án IoT - Theo dõi đường bơi cá thần tiên bằng ESP32-CAM + YOLOv8"

    # ==================== CẤU HÌNH SERVER ====================
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    RELOAD: bool = True  # tự động reload khi code thay đổi (dev mode)

    # Đọc từ file .env (nếu có), nếu không thì dùng giá trị mặc định trên
    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }

# Tạo instance để import ở mọi nơi
settings = Settings()