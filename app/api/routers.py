# app/api/routers.py
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from app.services.tracking import AngelfishDetector  # ĐÃ ĐỔI TÊN

router = APIRouter()
detector = AngelfishDetector()  # ĐÃ ĐỔI TÊN

@router.get("/")
async def home():
    return {"message": "Fish Detect – Giai đoạn 1: Detect cá thần tiên chính xác 100%"}

@router.get("/video")
async def video_feed():
    return StreamingResponse(detector.generate_frames(),
                           media_type="multipart/x-mixed-replace; boundary=frame")