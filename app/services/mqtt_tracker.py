# app/services/mqtt_tracker.py
import cv2
import numpy as np
import paho.mqtt.client as mqtt
from ultralytics import YOLO
import threading
import time

class AngelfishMQTTTracker:
    def __init__(self):
        print("Đang load model cá thần tiên...")
        self.model = YOLO("weights/angelfish_yolov8n.pt")
        print("Model loaded!")

        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.last_received = time.time()

        # MQTT config – DỰA CHÍNH XÁC BROKER CỦA BẠN
        self.mqtt_client = mqtt.Client()
        self.mqtt_client.username_pw_set(
            username="",                   # ← đổi nếu bạn đặt username khác
            password=""        # ← ĐỔI THÀNH PASSWORD THẬT CỦA BẠN
        )
        self.mqtt_client.on_connect = self.on_connect
        self.mqtt_client.on_message = self.on_message

        print("Đang kết nối MQTT broker...")
        self.mqtt_client.connect(
            host="42.96.17.252",
            port=1883,
            keepalive=60
        )

        # Chạy MQTT loop trong thread riêng
        threading.Thread(target=self.mqtt_client.loop_forever, daemon=True).start()

    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print("MQTT CONNECTED! Đang lắng nghe topic: fish/frame")
            client.subscribe("fish/frame")
        else:
            print(f"MQTT connect failed, code: {rc}")

    def on_message(self, client, userdata, msg):
        try:
            nparr = np.frombuffer(msg.payload, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is not None:
                with self.frame_lock:
                    self.latest_frame = frame.copy()
                self.last_received = time.time()
                print(f"Received frame: {frame.shape} | {len(msg.payload)} bytes")
        except Exception as e:
            print("Lỗi decode frame:", e)

    def generate_frames(self):
        while True:
            with self.frame_lock:
                frame = self.latest_frame.copy() if self.latest_frame is not None else None

            # Nếu lâu không nhận được frame → hiển thị trạng thái
            if frame is None or (time.time() - self.last_received > 5):
                img = np.zeros((480, 640, 3), np.uint8)
                text = "Waiting ESP32-CAM via MQTT..." if frame is None else "MQTT Lost – Reconnecting..."
                cv2.putText(img, text, (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
                cv2.putText(img, "Broker: 1371bdf4...s1.eu.hivemq.cloud", (30, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            else:
                # Detect cá thần tiên
                results = self.model(frame, conf=0.5, iou=0.6, verbose=False)[0]
                annotated = frame.copy()

                for box in results.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = box.conf.item()
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 5)
                    cv2.putText(annotated, f"Angelfish {conf:.2f}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 4)

                cv2.putText(annotated, f"Detected: {len(results.boxes)} fish | MQTT Cloud", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 0), 4)
                img = annotated

            ret, buffer = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')