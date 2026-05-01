from pydantic_settings import BaseSettings
from typing import Optional
from pathlib import Path


class Settings(BaseSettings):
    PROJECT_NAME: str = "智能伴侣系统"
    VERSION: str = "1.0.0"
    
    BASE_DIR: Path = Path(__file__).resolve().parent
    
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/companion.db"
    
    FACE_EXPRESSION_MODEL: str = "emotion_model"
    VOICE_EMOTION_MODEL: str = "voice_emotion_model"
    
    OPENCV_CAMERA_INDEX: int = 0
    FACE_DETECTION_CONFIDENCE: float = 0.5
    
    RAG_CHUNK_SIZE: int = 1000
    RAG_CHUNK_OVERLAP: int = 200
    RAG_TOP_K: int = 5
    
    KNOWLEDGE_BASE_PATH: Path = BASE_DIR / "data" / "knowledge_base"
    
    AUDIO_SAMPLE_RATE: int = 22050
    AUDIO_DURATION: float = 3.0
    
    LSTM_HIDDEN_SIZE: int = 128
    LSTM_NUM_LAYERS: int = 2
    LSTM_INPUT_SIZE: int = 10
    
    EMOTION_HISTORY_DAYS: int = 7
    
    LOG_LEVEL: str = "INFO"
    
    WEBSOCKET_HOST: str = "localhost"
    WEBSOCKET_PORT: int = 8765
    
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    MODEL_CACHE_DIR: Optional[Path] = BASE_DIR / "models" / "cache"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
