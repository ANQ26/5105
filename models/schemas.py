from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class EmotionType(str, Enum):
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    FEARFUL = "fearful"
    SURPRISED = "surprised"
    DISGUSTED = "disgusted"
    NEUTRAL = "neutral"
    ANXIOUS = "anxious"
    CALM = "calm"
    EXCITED = "excited"


class FaceEmotionResult(BaseModel):
    emotion: EmotionType
    confidence: float
    micro_expression_features: Optional[Dict[str, float]] = None
    face_bounding_box: Optional[Dict[str, int]] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class VoiceEmotionResult(BaseModel):
    emotion: EmotionType
    confidence: float
    audio_features: Optional[Dict[str, Any]] = None
    speech_text: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class FusedEmotionResult(BaseModel):
    primary_emotion: EmotionType
    secondary_emotions: List[EmotionType]
    confidence: float
    intensity: float
    face_contribution: float
    voice_contribution: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ChatMessage(BaseModel):
    role: str
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ChatRequest(BaseModel):
    message: str
    user_id: int = 1
    emotion_context: Optional[EmotionType] = None


class ChatResponse(BaseModel):
    response: str
    emotion_analysis: Optional[Dict[str, Any]] = None
    knowledge_reference: Optional[str] = None
    twin_action: Optional[str] = None


class WeeklyReportRequest(BaseModel):
    user_id: int = 1
    days: int = 7


class WeeklyReportResponse(BaseModel):
    report_id: int
    start_date: datetime
    end_date: datetime
    emotion_summary: str
    dominant_emotions: List[Dict[str, Any]]
    trends: List[Dict[str, Any]]
    recommendations: List[str]
    generated_at: datetime


class TwinStateResponse(BaseModel):
    state: str
    emotion: EmotionType
    expression: str
    movement: str
    light_color: str
    sound_pattern: str


class EmotionHistoryRequest(BaseModel):
    user_id: int = 1
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    limit: int = 100


class EmotionHistoryItem(BaseModel):
    id: int
    timestamp: datetime
    face_expression: str
    voice_emotion: str
    fused_emotion: str
    intensity: float


class SystemStatus(BaseModel):
    camera_status: bool
    microphone_status: bool
    model_loaded: bool
    database_connected: bool
    websocket_active: bool
