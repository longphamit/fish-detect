# app/api/routers.py
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from app.services.mqtt_tracker import AngelfishMQTTTracker

router = APIRouter()

# Khởi động tracker MQTT
tracker = AngelfishMQTTTracker()

@router.get("/")
async def home():
    return {
        "message": "Fish Detect Realtime via MQTT Cloud",
        "broker": "1371bdf4871545bdafa9097e58ff9a9d.s1.eu.hivemq.cloud",
        "status": "WAITING ESP32-CAM..."
    }

@router.get("/video")
async def video_feed():
    return StreamingResponse(tracker.generate_frames(),
                           media_type="multipart/x-mixed-replace; boundary=frame")