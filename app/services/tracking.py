# app/services/tracking.py – HIỂN THỊ TẤT CẢ ẢNH TRONG static/ CÙNG LÚC (GRID)
import cv2
import os
import numpy as np
from ultralytics import YOLO
from glob import glob

class AngelfishDetector:
    def __init__(self):
        print("Đang load model angelfish_yolov8n.pt của bạn...")
        self.model = YOLO("weights/angelfish_yolov8n.pt")
        print("Model loaded thành công!")

        # Lấy tất cả ảnh trong static/
        self.image_paths = sorted([
            f for f in glob("static/*.*")
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))
        ])

        if not self.image_paths:
            raise FileNotFoundError("Không tìm thấy ảnh nào trong thư mục static/")

        print(f"Đã tìm thấy {len(self.image_paths)} ảnh – sẽ hiển thị tất cả cùng lúc!")

    def create_grid_image(self):
        # Cài đặt grid: 3 cột hoặc 4 cột tùy ý
        cols = 3
        rows = (len(self.image_paths) + cols - 1) // cols

        # Đọc và resize tất cả ảnh về cùng kích thước
        target_size = (400, 300)  # width, height – đẹp vừa màn hình
        processed_images = []

        for path in self.image_paths:
            img = cv2.imread(path)
            if img is None:
                continue

            # Resize giữ tỷ lệ
            h, w = img.shape[:2]
            scale = min(target_size[0] / w, target_size[1] / h)
            new_w, new_h = int(w * scale), int(h * scale)
            img_resized = cv2.resize(img, (new_w, new_h))

            # Detect
            results = self.model(img_resized, conf=0.5, iou=0.6, verbose=False)[0]

            # Vẽ box + chữ
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = box.conf.item()
                cv2.rectangle(img_resized, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(img_resized, f"{conf:.2f}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Thêm tên file + số cá
            filename = os.path.basename(path)
            count = len(results.boxes)
            cv2.putText(img_resized, f"{filename}", (5, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(img_resized, f"{count} fish", (5, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            # Tạo nền đen nếu ảnh nhỏ hơn target
            canvas = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
            offset_x = (target_size[0] - new_w) // 2
            offset_y = (target_size[1] - new_h) // 2
            canvas[offset_y:offset_y+new_h, offset_x:offset_x+new_w] = img_resized

            processed_images.append(canvas)

        # Tạo grid
        grid = []
        for i in range(rows):
            row_images = processed_images[i*cols:(i+1)*cols]
            # Nếu thiếu ảnh thì thêm ảnh đen
            while len(row_images) < cols:
                row_images.append(np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8))
            row = np.hstack(row_images)
            grid.append(row)

        final_image = np.vstack(grid)

        # Thêm tiêu đề đẹp

        cv2.putText(final_image, "", (50, 50),
                    cv2.FONT_HERSHEY_COMPLEX, 1.5, (0, 255, 255), 4)

        return final_image

    def generate_frames(self):
        grid_image = self.create_grid_image()

        while True:
            ret, buffer = cv2.imencode('.jpg', grid_image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')