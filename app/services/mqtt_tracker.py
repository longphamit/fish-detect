import cv2
import numpy as np
import paho.mqtt.client as mqtt
from ultralytics import YOLO
import threading
import time
from datetime import datetime
from queue import Queue


class AngelfishMQTTTracker:
    def __init__(self):
        print("KHỞI ĐỘNG HỆ THỐNG DETECT CÁ THẦN TIÊN – DUY LONG UIT 2025")

        # ✅ LOAD MODEL VỚI CẤU HÌNH SIÊU NHANH
        self.model = YOLO("weights/angelfish_yolov8n.pt")

        # Warm-up model (chạy 1 lần để compile)
        print("Đang warm-up model...")
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        self.model(dummy, conf=0.5, verbose=False)
        print("Model loaded & warmed up!")

        # Frame + trạng thái
        self.current_frame = None
        self.display_frame = None  # Frame để hiển thị (có box)
        self.last_time = time.time()
        self.frame_count = 0
        self.mqtt_connected = False

        # ✅ QUEUE NHẬN FRAME NHANH
        self.frame_queue = Queue(maxsize=2)  # Chỉ 2 frame

        # Stats
        self.detect_time = 0
        self.fish_count = 0

        # Tạo client MQTT
        self.client = mqtt.Client(client_id="FastAPI_DuyLong", clean_session=True)

        # Cấu hình tối ưu
        try:
            self.client.max_inflight_messages_set(50)
            self.client.max_queued_messages_set(0)
        except AttributeError:
            pass

        # Callback
        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect
        self.client.on_message = self.on_message

        # Kết nối
        print("Đang kết nối MQTT broker 42.96.17.252:1883...")
        try:
            self.client.connect("42.96.17.252", 1883, keepalive=60)
        except Exception as e:
            print(f"Kết nối thất bại: {e}")

        # ✅ DÙNG loop_start() THAY VÌ loop_forever() - QUAN TRỌNG!
        self.client.loop_start()
        print("MQTT loop started!")

        # ✅ THREAD DETECT RIÊNG - ƯU TIÊN CAO
        detect_thread = threading.Thread(target=self.process_frames, daemon=True)
        detect_thread.start()

        time.sleep(2)

    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self.mqtt_connected = True
            print("✅ MQTT KẾT NỐI THÀNH CÔNG!")
            client.subscribe("fish/frame", qos=0)
        else:
            self.mqtt_connected = False
            print(f"❌ MQTT THẤT BẠI! Mã: {rc}")

    def on_disconnect(self, client, userdata, rc):
        self.mqtt_connected = False
        print("⚠️ MQTT NGẮT KẾT NỐI!")

    def on_message(self, client, userdata, msg):
        """✅ CHỈ DECODE - KHÔNG BAO GIỜ BLOCK"""
        if msg.topic != "fish/frame":
            return

        # ✅ LOG NGAY ĐẦU - TRƯỚC KHI LÀM GÌ CẢ!
        self.frame_count += 1

        print(f"[{datetime.now().strftime('%H:%M:%S.%f')[:-3]}] "
              f"📥 MQTT #{self.frame_count} | {len(msg.payload) / 1024:.1f}KB | START")

        try:
            # Decode trong try-catch riêng
            t1 = time.time()
            nparr = np.frombuffer(msg.payload, np.uint8)
            print(f"  → np.frombuffer: {(time.time() - t1) * 1000:.1f}ms")

            t2 = time.time()
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            print(f"  → cv2.imdecode: {(time.time() - t2) * 1000:.1f}ms")

            if frame is None:
                print(f"  ⚠️ DECODE FAILED!")
                return

            print(f"  → Frame shape: {frame.shape}")

            # Cập nhật frame gốc
            self.current_frame = frame

            # Đẩy vào queue NON-BLOCKING
            try:
                self.frame_queue.put_nowait(frame)
                print(f"  ✅ Put to queue OK")
            except:
                # Queue đầy - bỏ frame cũ
                try:
                    self.frame_queue.get_nowait()
                    self.frame_queue.put_nowait(frame)
                    print(f"  ⚠️ Queue full, replaced old frame")
                except:
                    print(f"  ❌ Queue error!")

            print(f"  → TOTAL: {(time.time() - t1) * 1000:.1f}ms | DONE\n")

        except Exception as e:
            import traceback
            print(f"❌ EXCEPTION in on_message:")
            print(traceback.format_exc())
            print()

    def process_frames(self):
        """✅ XỬ LÝ DETECT - TỐI ƯU CỰC MẠNH"""
        print("🚀 Thread detect đã khởi động!")
        detect_count = 0

        while True:
            try:
                frame = self.frame_queue.get(timeout=0.5)
                detect_count += 1

                # ✅ CHỈ DETECT MỖI 5 FRAME (tăng từ 2 lên 5)
                if detect_count % 5 != 0:
                    continue

                start = time.time()

                # ✅ RESIZE NHỎ LẠI TRƯỚC KHI DETECT - QUAN TRỌNG!
                h, w = frame.shape[:2]

                # Nếu ảnh > 640px thì resize xuống
                if w > 640:
                    scale = 640 / w
                    small = cv2.resize(frame, (640, int(h * scale)))
                else:
                    small = frame
                    scale = 1.0

                # ✅ DETECT VỚI IMG SIZE NHỎ
                results = self.model(
                    small,
                    conf=0.6,  # Tăng threshold (0.5 → 0.6)
                    iou=0.5,  # NMS threshold
                    imgsz=320,  # ✅ QUAN TRỌNG: Resize về 320x320 để detect
                    verbose=False,
                    half=False  # Tắt FP16 nếu không có GPU
                )[0]

                self.detect_time = (time.time() - start) * 1000

                # Scale lại tọa độ box về kích thước gốc
                detected_frame = frame.copy()
                boxes = results.boxes
                self.fish_count = len(boxes)

                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                    # Scale về kích thước gốc
                    x1, y1, x2, y2 = int(x1 / scale), int(y1 / scale), int(x2 / scale), int(y2 / scale)
                    conf = box.conf.item()

                    # Vẽ box
                    cv2.rectangle(detected_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(detected_frame, f"{conf:.2f}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # Info text
                cv2.putText(detected_frame, f"Fish: {self.fish_count} | {self.detect_time:.0f}ms",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

                # Cập nhật frame có box
                self.display_frame = detected_frame

                if detect_count % 5 == 0:
                    print(f"🐟 Detect #{detect_count // 5} | {self.fish_count} fish | {self.detect_time:.0f}ms")

            except Exception as e:
                time.sleep(0.01)

    def generate_frames(self):
        """✅ HIỂN THỊ FRAME - ƯU TIÊN FRAME CÓ BOX"""
        while True:
            # Ưu tiên hiển thị frame đã detect, nếu không có thì dùng frame gốc
            if self.display_frame is not None:
                frame_to_show = self.display_frame
            elif self.current_frame is not None:
                frame_to_show = self.current_frame
            else:
                frame_to_show = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(frame_to_show, "WAITING ESP32-CAM...", (80, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)

            # Resize để hiển thị
            display = cv2.resize(frame_to_show, (640, 480))

            # Status
            status = "MQTT: OK" if self.mqtt_connected else "MQTT: LOST"
            color = (0, 255, 0) if self.mqtt_connected else (0, 0, 255)
            cv2.putText(display, status, (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Encode
            ret, buf = cv2.imencode('.jpg', display, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ret:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

            time.sleep(0.02)  # ~50 FPS display