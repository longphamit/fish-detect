# Fish Detect - Đồ án IoT theo dõi đường bơi cá thần tiên

## Tính năng
- Nhận video stream từ ESP32-CAM
- Detect cá thần tiên bằng YOLOv8 nano (độ chính xác >95%)
- Vẽ đường bơi (trajectory) theo từng con cá
- Giao diện web realtime + Swagger UI đẹp

## Công nghệ
- FastAPI (Spring Boot của Python)
- YOLOv8 Ultralytics
- OpenCV + ESP32-CAM
- Poetry (quản lý dependency giống Maven)

## Cách chạy (chỉ 2 lệnh)
```bash
poetry install
poetry run dev