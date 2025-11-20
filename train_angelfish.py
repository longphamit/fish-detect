# train_angelfish.py
from ultralytics import YOLO
import torch
import shutil

print(f"PyTorch version: {torch.__version__}")
print(f"MPS (GPU Mac) available: {torch.backends.mps.is_available()}")

# Load model YOLOv8n
model = YOLO("yolov8n.pt")

# ←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←
# ĐÚNG TÊN THƯ MỤC CỦA BẠN LÀ: Angelfish-1 (A viết hoa)
# ←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←
results = model.train(
    data="Angelfish-1/data.yaml",   # ← ĐÃ SỬA ĐÚNG TÊN (A hoa)
    epochs=15,
    imgsz=640,
    batch=16,
    device="mps",                   # GPU MacBook M2 siêu nhanh
    name="angelfish_final",
    patience=5,
    save=True,
    verbose=True
)

# Copy model tốt nhất vào thư mục weights
best_pt = "runs/detect/angelfish_final/weights/best.pt"
shutil.copy(best_pt, "weights/angelfish_yolov8n.pt")
print("TRAIN THÀNH CÔNG 100%!")
print("Model cá thần tiên siêu xịn đã lưu tại: weights/angelfish_yolov8n.pt")
print("Giờ bạn chỉ cần chạy: poetry run dev → xem cá thần tiên có đường bơi vàng cực đẹp!")