import cv2
import numpy as np
import paho.mqtt.client as mqtt
from ultralytics import YOLO
import threading
import time
from queue import Queue
from .centroid_tracker import CentroidTracker 
import math 
import json 
import csv 
from datetime import datetime 

class AngelfishMQTTTracker:
    def __init__(self):
        print("SINGLE ANGELFISH TRACKING + CENTROID DISPLAY - DUY LONG UIT 2025")

        # ... (Phần khởi tạo giữ nguyên) ...
        self.model = YOLO("weights/angelfish_yolov8n.pt")
        self.model(np.zeros((320, 320, 3), np.uint8), verbose=False) 
        print("Model ready!")

        self.current_frame = None
        self.display_frame = None
        self.mqtt_connected = False
        self.frame_queue = Queue(maxsize=2)
        
        # === VỊ TRÍ TƯƠNG ĐỐI VÀ TỌA ĐỘ ===
        self.frame_center = (0, 0) 
        self.fish_offset = (0, 0) 
        
        # === TRACKING + DISTANCE (Vẫn giữ biến để code chạy, nhưng không hiển thị) ===
        self.tracker = CentroidTracker(max_disappeared=15)
        self.main_fish_id = None
        self.previous_centroid = None
        self.total_distance_pixels = 0.0
        self.start_time = time.time()
        self.recording = True
        self.record_duration = 600
        self.cm_per_pixel = 0.08
        
        # === CẤU HÌNH CSV (Vẫn giữ để ghi đầy đủ dữ liệu) ===
        self.csv_file_name = f"tracking_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        self.csv_header = ['timestamp_iso', 'centroid_x', 'centroid_y', 
                           'offset_x', 'offset_y', 'total_distance_cm', 'tracking_id']
        self._initialize_csv() 

        # MQTT
        self.client = mqtt.Client()
        self.client.username_pw_set("duylong", "DuyLong123456")
        
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.connect("42.96.17.252", 1883, keepalive=60) 

        self.client.loop_start()

        threading.Thread(target=self.process_frames, daemon=True).start()
        time.sleep(2)

    ## --- PHƯƠNG THỨC HỖ TRỢ CSV (Giữ nguyên) ---
    def _initialize_csv(self):
        """Tạo file CSV mới và ghi header."""
        try:
            with open(self.csv_file_name, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.csv_header)
            print(f"✅ CSV file created: {self.csv_file_name}")
        except Exception as e:
            print(f"❌ Error initializing CSV file: {e}")

    def log_to_csv(self, data):
        """Ghi một dòng dữ liệu vào file CSV."""
        if not self.recording: 
            return

        row = [
            data['timestamp_iso'],
            data['centroid_x'],
            data['centroid_y'],
            data['offset_x'],
            data['offset_y'],
            data['total_distance_cm'],
            data['tracking_id']
        ]
        try:
            with open(self.csv_file_name, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row)
        except Exception as e:
            print(f"⚠️ Error writing to CSV: {e}") 

    ## --- PHƯƠNG THỨC MQTT CALLBACKS (Giữ nguyên) ---
    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self.mqtt_connected = True
            print("MQTT CONNECTED!")
            client.subscribe("fish/frame", qos=0) 
        else:
            print(f"MQTT failed: {rc}")

    def on_message(self, client, userdata, msg):
        if msg.topic != "fish/frame": return
        try:
            frame = cv2.imdecode(np.frombuffer(msg.payload, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                self.current_frame = frame
                try: 
                    self.frame_queue.put_nowait(frame)
                except: 
                    try: 
                        self.frame_queue.get_nowait()
                    except: 
                        pass
                    self.frame_queue.put_nowait(frame)
        except: 
            pass

    ## --- LUỒNG XỬ LÝ KHUNG HÌNH CHÍNH (TRACKING) ---
    def process_frames(self):
        print("Tracking + Centroid Display Thread STARTED")
        while True:
            try:
                frame = self.frame_queue.get(timeout=0.5)
                h, w = frame.shape[:2]
                
                # 1. TÍNH TOÁN TÂM KHUNG HÌNH 
                center_x_frame = w // 2
                center_y_frame = h // 2
                self.frame_center = (center_x_frame, center_y_frame)
                
                # Perform YOLO detection
                results = self.model(frame, conf=0.6, imgsz=320, verbose=False)[0]
                boxes = [tuple(map(int, box.xyxy[0].tolist())) for box in results.boxes]

                # Update tracker
                tracked_objects = self.tracker.update(boxes)

                annotated = frame.copy()
                main_centroid = None
                main_box = None
                
                # 2. XÁC ĐỊNH VÀ TÍNH TOÁN DỮ LIỆU CÁ CHÍNH
                if tracked_objects:
                    main_id = max(tracked_objects.items(), key=lambda x: x[0])[0] 
                    main_centroid = tracked_objects[main_id]
                    
                    for (x1,y1,x2,y2) in boxes:
                        cx = (x1+x2)//2
                        cy = (y1+y2)//2
                        if abs(cx - main_centroid[0]) < 30 and abs(cy - main_centroid[1]) < 30:
                            main_box = (x1,y1,x2,y2)
                            break
                    
                    # Tính khoảng cách (Cần thiết cho self.previous_centroid)
                    cx_fish, cy_fish = main_centroid
                    if self.previous_centroid:
                        dx_dist = cx_fish - self.previous_centroid[0]
                        dy_dist = cy_fish - self.previous_centroid[1]
                        self.total_distance_pixels += math.hypot(dx_dist, dy_dist)
                    
                    self.previous_centroid = main_centroid
                    
                    # Tính Offset (Cần thiết cho CSV/MQTT)
                    offset_x = cx_fish - center_x_frame
                    offset_y = cy_fish - center_y_frame
                    self.fish_offset = (offset_x, offset_y)
                    distance_cm = self.total_distance_pixels * self.cm_per_pixel
                    
                    # 3. CHUẨN BỊ VÀ GHI DỮ LIỆU (Vẫn ghi đầy đủ dữ liệu cho phân tích)
                    data = {
                        "timestamp_iso": datetime.now().isoformat(),
                        "centroid_x": cx_fish,
                        "centroid_y": cy_fish,
                        "offset_x": offset_x,
                        "offset_y": offset_y,
                        "total_distance_cm": distance_cm,
                        "tracking_id": main_id
                    }
                    
                    self.log_to_csv(data) 
                    self.client.publish("fish/coordinates", json.dumps(data), qos=0)
                    
                else:
                    self.previous_centroid = None
                    self.fish_offset = (0, 0)
                    cx_fish, cy_fish, main_id = None, None, None # Reset cho hiển thị

                # 4. VẼ LÊN FRAME (Visualization)
                
                # Vẽ Tâm Frame
                cv2.circle(annotated, self.frame_center, 10, (0, 0, 255), 2)
                cv2.putText(annotated, f"Center: {self.frame_center}", (10, h - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                if main_box:
                    x1,y1,x2,y2 = main_box
                    cv2.rectangle(annotated, (x1,y1), (x2,y2), (0,255,255), 3)
                    
                    # Vẽ Centroid
                    cv2.circle(annotated, main_centroid, 8, (0,0,255), -1)
                    
                    # Đường nối tâm frame và tâm cá
                    cv2.line(annotated, self.frame_center, main_centroid, (255, 0, 0), 2) 
                    
                    # HIỂN THỊ TỌA ĐỘ VÀ ID
                    # Hiển thị ID ngay trên bounding box
                    cv2.putText(annotated, f"ID: {main_id}", (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                    
                    # Hiển thị tọa độ (Cx, Cy) ở góc trên bên trái
                    cv2.putText(annotated, f"Centroid (X, Y): ({cx_fish}, {cy_fish})", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 2)

                # 5. KẾT THÚC GHI (Giữ nguyên)
                elapsed = time.time() - self.start_time
                if elapsed >= self.record_duration and self.recording:
                    self.recording = False
                    print("\n" + "="*65)
                    print("10 MINUTES DONE! Data saved.")
                    print(f"Data saved to: {self.csv_file_name}")
                    print("="*65 + "\n")

                self.display_frame = annotated

            except Exception as e:
                time.sleep(0.01)

    ## --- PHƯƠNG THỨC GENERATOR (Giữ nguyên) ---
    def generate_frames(self):
        while True:
            frame = None
            if self.display_frame is not None:
                frame = self.display_frame
            elif self.current_frame is not None:
                frame = self.current_frame
                
            if frame is None:
                frame = np.zeros((480,640,3), np.uint8)
                cv2.putText(frame, "WAITING...", (100,240), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,255), 4)

            status = "MQTT OK" if self.mqtt_connected else "MQTT LOST"
            color = (0,255,0) if self.mqtt_connected else (0,0,255)
            cv2.putText(frame, status, (10,460), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 3)

            ret, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            time.sleep(0.02)