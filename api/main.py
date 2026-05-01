from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
import asyncio
import logging
import json
import threading
import base64
import numpy as np
import cv2

from config import settings
from models.schemas import (
    EmotionType,
    FaceEmotionResult,
    VoiceEmotionResult,
    FusedEmotionResult,
    ChatRequest,
    ChatResponse,
    TwinStateResponse,
    WeeklyReportResponse,
    SystemStatus,
    EmotionHistoryItem
)

from vision.face_emotion import FaceEmotionDetector
from audio.voice_emotion import VoiceEmotionDetector
from core.emotion_fusion import EmotionFusionEngine
from core.dialogue_manager import DialogueManager
from knowledge.psychology_knowledge import PsychologyKnowledgeBase
from analysis.lstm_analyzer import WeeklyReportGenerator, DailyEmotionSummary
from twin.digital_twin import DigitalTwinController

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="基于嵌入式边缘计算与多模态大模型的桌面级智能伴侣系统"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

face_detector: Optional[FaceEmotionDetector] = None
voice_detector: Optional[VoiceEmotionDetector] = None
emotion_fusion: Optional[EmotionFusionEngine] = None
dialogue_manager: Optional[DialogueManager] = None
knowledge_base: Optional[PsychologyKnowledgeBase] = None
report_generator: Optional[WeeklyReportGenerator] = None
twin_controller: Optional[DigitalTwinController] = None

_camera_active = False
_microphone_active = False
_emotion_history: List[Dict[str, Any]] = []


@app.on_event("startup")
async def startup_event():
    global face_detector, voice_detector, emotion_fusion
    global dialogue_manager, knowledge_base, report_generator, twin_controller
    
    logger.info("启动智能伴侣系统...")
    
    try:
        face_detector = FaceEmotionDetector(
            camera_index=settings.OPENCV_CAMERA_INDEX,
            confidence_threshold=settings.FACE_DETECTION_CONFIDENCE
        )
        face_detector.initialize()
        logger.info("面部表情检测器初始化成功")
    except Exception as e:
        logger.error(f"面部表情检测器初始化失败: {e}")
    
    try:
        voice_detector = VoiceEmotionDetector(
            sample_rate=settings.AUDIO_SAMPLE_RATE,
            duration=settings.AUDIO_DURATION
        )
        voice_detector.initialize()
        logger.info("语音情感检测器初始化成功")
    except Exception as e:
        logger.error(f"语音情感检测器初始化失败: {e}")
    
    try:
        emotion_fusion = EmotionFusionEngine()
        logger.info("情绪融合引擎初始化成功")
    except Exception as e:
        logger.error(f"情绪融合引擎初始化失败: {e}")
    
    try:
        knowledge_base = PsychologyKnowledgeBase()
        logger.info("心理学知识库初始化成功")
    except Exception as e:
        logger.error(f"心理学知识库初始化失败: {e}")
    
    try:
        dialogue_manager = DialogueManager(knowledge_base=knowledge_base)
        logger.info("对话管理器初始化成功")
    except Exception as e:
        logger.error(f"对话管理器初始化失败: {e}")
    
    try:
        report_generator = WeeklyReportGenerator()
        logger.info("周报生成器初始化成功")
    except Exception as e:
        logger.error(f"周报生成器初始化失败: {e}")
    
    try:
        twin_controller = DigitalTwinController()
        logger.info("数字孪生控制器初始化成功")
    except Exception as e:
        logger.error(f"数字孪生控制器初始化失败: {e}")
    
    logger.info("智能伴侣系统启动完成")


@app.on_event("shutdown")
async def shutdown_event():
    global face_detector, voice_detector
    
    logger.info("关闭智能伴侣系统...")
    
    if face_detector:
        face_detector.stop_camera()
    
    if voice_detector:
        voice_detector.cleanup()
    
    logger.info("系统已关闭")


@app.get("/", tags=["系统"])
async def root():
    return {
        "name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "running",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/status", response_model=SystemStatus, tags=["系统"])
async def get_system_status():
    return SystemStatus(
        camera_status=_camera_active,
        microphone_status=_microphone_active,
        model_loaded=face_detector is not None and face_detector._initialized,
        database_connected=True,
        websocket_active=False
    )


@app.post("/api/camera/start", tags=["计算机视觉"])
async def start_camera():
    global _camera_active
    _camera_active = True
    
    if face_detector:
        success = face_detector.start_camera()
        if success:
            return {"status": "success", "message": "摄像头已启动"}
        else:
            _camera_active = False
            raise HTTPException(status_code=500, detail="无法启动摄像头")
    
    raise HTTPException(status_code=500, detail="面部检测器未初始化")


@app.post("/api/camera/stop", tags=["计算机视觉"])
async def stop_camera():
    global _camera_active
    _camera_active = False
    
    if face_detector:
        face_detector.stop_camera()
        return {"status": "success", "message": "摄像头已停止"}
    
    return {"status": "warning", "message": "面部检测器未初始化"}


@app.get("/api/emotion/face", response_model=Optional[FaceEmotionResult], tags=["情绪识别"])
async def detect_face_emotion():
    if not face_detector:
        raise HTTPException(status_code=500, detail="面部检测器未初始化")
    
    if not _camera_active:
        raise HTTPException(status_code=400, detail="摄像头未启动")
    
    result = face_detector.detect_emotion()
    if result is None:
        raise HTTPException(status_code=404, detail="未检测到面部")
    
    return result


@app.post("/api/microphone/start", tags=["语音情感"])
async def start_microphone():
    global _microphone_active
    _microphone_active = True
    
    if voice_detector:
        success = voice_detector.start_recording()
        if success:
            return {"status": "success", "message": "麦克风已启动"}
        else:
            _microphone_active = False
            return {"status": "warning", "message": "PyAudio不可用，使用模拟模式"}
    
    raise HTTPException(status_code=500, detail="语音检测器未初始化")


@app.post("/api/microphone/stop", tags=["语音情感"])
async def stop_microphone():
    global _microphone_active
    _microphone_active = False
    
    if voice_detector:
        voice_detector.stop_recording()
        return {"status": "success", "message": "麦克风已停止"}
    
    return {"status": "warning", "message": "语音检测器未初始化"}


@app.get("/api/emotion/voice", response_model=Optional[VoiceEmotionResult], tags=["情绪识别"])
async def detect_voice_emotion():
    if not voice_detector:
        raise HTTPException(status_code=500, detail="语音检测器未初始化")
    
    result = voice_detector.detect_emotion()
    if result is None:
        raise HTTPException(status_code=404, detail="无法分析语音情感")
    
    return result


@app.get("/api/emotion/fused", response_model=FusedEmotionResult, tags=["情绪识别"])
async def get_fused_emotion():
    if not emotion_fusion:
        raise HTTPException(status_code=500, detail="情绪融合引擎未初始化")
    
    face_result = None
    voice_result = None
    
    if face_detector and _camera_active:
        face_result = face_detector.detect_emotion()
    
    if voice_detector:
        voice_result = voice_detector.detect_emotion()
    
    fused = emotion_fusion.fuse(
        face_result=face_result,
        voice_result=voice_result
    )
    
    _record_emotion(face_result, voice_result, fused)
    
    return fused


def _record_emotion(
    face_result: Optional[FaceEmotionResult],
    voice_result: Optional[VoiceEmotionResult],
    fused: FusedEmotionResult
):
    global _emotion_history
    
    record = {
        "timestamp": datetime.now(),
        "face_expression": face_result.emotion.value if face_result else None,
        "face_confidence": face_result.confidence if face_result else 0.0,
        "voice_emotion": voice_result.emotion.value if voice_result else None,
        "voice_confidence": voice_result.confidence if voice_result else 0.0,
        "fused_emotion": fused.primary_emotion.value,
        "intensity": fused.intensity
    }
    
    _emotion_history.append(record)
    
    if len(_emotion_history) > 1000:
        _emotion_history = _emotion_history[-1000:]
    
    if twin_controller:
        twin_controller.update_state_by_emotion(
            emotion=fused.primary_emotion,
            intensity=fused.intensity
        )


@app.post("/api/chat", response_model=ChatResponse, tags=["对话系统"])
async def chat(request: ChatRequest):
    if not dialogue_manager:
        raise HTTPException(status_code=500, detail="对话管理器未初始化")
    
    current_emotion = None
    emotion_intensity = 0.5
    
    if emotion_fusion and (face_detector or voice_detector):
        face_result = None
        voice_result = None
        
        if face_detector and _camera_active:
            face_result = face_detector.detect_emotion()
        
        if voice_detector:
            voice_result = voice_detector.detect_emotion()
        
        if face_result or voice_result:
            fused = emotion_fusion.fuse(
                face_result=face_result,
                voice_result=voice_result
            )
            current_emotion = fused.primary_emotion
            emotion_intensity = fused.intensity
            
            _record_emotion(face_result, voice_result, fused)
    
    response = dialogue_manager.process_message(
        request=request,
        current_emotion=current_emotion,
        emotion_intensity=emotion_intensity
    )
    
    if twin_controller and response.twin_action:
        pass
    
    return response


@app.get("/api/knowledge/search", tags=["知识库"])
async def search_knowledge(query: str, emotions: Optional[str] = None, top_k: int = 5):
    if not knowledge_base:
        raise HTTPException(status_code=500, detail="知识库未初始化")
    
    emotion_list = emotions.split(",") if emotions else None
    results = knowledge_base.search(query=query, emotions=emotion_list, top_k=top_k)
    
    return {"results": results}


@app.get("/api/knowledge/categories", tags=["知识库"])
async def get_knowledge_categories():
    if not knowledge_base:
        raise HTTPException(status_code=500, detail="知识库未初始化")
    
    return {"categories": knowledge_base.get_all_categories()}


@app.get("/api/report/weekly", response_model=WeeklyReportResponse, tags=["心理分析"])
async def get_weekly_report(user_id: int = 1, days: int = 7):
    if not report_generator:
        raise HTTPException(status_code=500, detail="报告生成器未初始化")
    
    daily_summaries = _convert_history_to_daily_summaries(days)
    
    analysis = report_generator.generate_weekly_report(daily_summaries)
    
    return WeeklyReportResponse(
        report_id=1,
        start_date=analysis.start_date,
        end_date=analysis.end_date,
        emotion_summary=analysis.summary_text,
        dominant_emotions=[
            {"emotion": emo, "percentage": pct}
            for emo, pct in analysis.dominant_emotions
        ],
        trends=analysis.trends,
        recommendations=analysis.recommendations,
        generated_at=datetime.now()
    )


def _convert_history_to_daily_summaries(days: int) -> List[DailyEmotionSummary]:
    global _emotion_history
    
    if not _emotion_history:
        return []
    
    from collections import defaultdict
    
    daily_data: Dict[datetime, Dict[str, Any]] = defaultdict(lambda: {
        "emotion_counts": defaultdict(int),
        "intensities": [],
        "conversation_count": 0
    })
    
    cutoff_time = datetime.now() - timedelta(days=days)
    
    for record in _emotion_history:
        if record["timestamp"] < cutoff_time:
            continue
        
        date_key = record["timestamp"].replace(hour=0, minute=0, second=0, microsecond=0)
        
        if record["fused_emotion"]:
            try:
                emotion_type = EmotionType(record["fused_emotion"])
                daily_data[date_key]["emotion_counts"][emotion_type] += 1
            except ValueError:
                pass
        
        daily_data[date_key]["intensities"].append(record["intensity"])
    
    summaries = []
    for date, data in daily_data.items():
        emotion_counts = dict(data["emotion_counts"])
        
        if emotion_counts:
            dominant = max(emotion_counts.keys(), key=lambda k: emotion_counts[k])
        else:
            dominant = EmotionType.NEUTRAL
        
        avg_intensity = np.mean(data["intensities"]) if data["intensities"] else 0.5
        
        peak_emotions = [
            (emo, count / max(emotion_counts.values()) if emotion_counts else 0)
            for emo, count in emotion_counts.items()
            if count > 2
        ]
        
        summary = DailyEmotionSummary(
            date=date,
            emotion_counts=emotion_counts,
            dominant_emotion=dominant,
            average_intensity=float(avg_intensity),
            peak_emotions=peak_emotions,
            conversation_count=data["conversation_count"] or 5
        )
        summaries.append(summary)
    
    summaries.sort(key=lambda x: x.date)
    
    return summaries


@app.get("/api/twin/state", response_model=Optional[TwinStateResponse], tags=["数字孪生"])
async def get_twin_state():
    if not twin_controller:
        raise HTTPException(status_code=500, detail="数字孪生控制器未初始化")
    
    state = twin_controller.get_current_state()
    if state is None:
        state = twin_controller.reset_to_neutral()
    
    return state


@app.post("/api/twin/action", tags=["数字孪生"])
async def perform_twin_action(action_type: str, parameters: Optional[Dict[str, Any]] = None):
    if not twin_controller:
        raise HTTPException(status_code=500, detail="数字孪生控制器未初始化")
    
    success = twin_controller.perform_action(action_type, parameters or {})
    if not success:
        raise HTTPException(status_code=400, detail=f"未知动作类型: {action_type}")
    
    return {"status": "success", "action": action_type}


@app.get("/api/twin/states", tags=["数字孪生"])
async def list_twin_states():
    if not twin_controller:
        raise HTTPException(status_code=500, detail="数字孪生控制器未初始化")
    
    return {"states": twin_controller.list_all_states()}


@app.get("/api/emotion/history", tags=["历史记录"])
async def get_emotion_history(
    user_id: int = 1,
    limit: int = 100,
    hours: Optional[int] = None
):
    global _emotion_history
    
    if not _emotion_history:
        return {"history": [], "count": 0}
    
    cutoff_time = None
    if hours:
        cutoff_time = datetime.now() - timedelta(hours=hours)
    
    filtered = []
    for record in _emotion_history[-limit:]:
        if cutoff_time and record["timestamp"] < cutoff_time:
            continue
        
        filtered.append({
            "timestamp": record["timestamp"].isoformat(),
            "face_expression": record["face_expression"],
            "voice_emotion": record["voice_emotion"],
            "fused_emotion": record["fused_emotion"],
            "intensity": record["intensity"]
        })
    
    return {"history": filtered, "count": len(filtered)}


@app.post("/api/context/reset", tags=["系统"])
async def reset_context(user_id: int = 1):
    if dialogue_manager:
        dialogue_manager.reset_context(user_id)
    
    if emotion_fusion:
        emotion_fusion.clear_history()
    
    global _emotion_history
    _emotion_history = []
    
    return {"status": "success", "message": "上下文已重置"}


@app.get("/api/video/feed", tags=["计算机视觉"])
async def video_feed():
    if not face_detector or not _camera_active:
        raise HTTPException(status_code=400, detail="摄像头未启动或检测器未初始化")
    
    async def generate():
        while True:
            frame = face_detector.capture_frame()
            if frame is None:
                await asyncio.sleep(0.1)
                continue
            
            result = face_detector.detect_emotion(frame)
            if result:
                frame = face_detector.get_visualization_frame(frame, result)
            
            _, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            await asyncio.sleep(0.033)
    
    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
