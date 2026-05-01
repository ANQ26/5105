from sqlalchemy import Column, Integer, String, Float, DateTime, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    emotion_records = relationship("EmotionRecord", back_populates="user")
    conversations = relationship("Conversation", back_populates="user")
    weekly_reports = relationship("WeeklyReport", back_populates="user")


class EmotionRecord(Base):
    __tablename__ = "emotion_records"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    timestamp = Column(DateTime, default=datetime.utcnow)
    
    face_expression = Column(String(20))
    face_confidence = Column(Float)
    
    voice_emotion = Column(String(20))
    voice_confidence = Column(Float)
    
    fused_emotion = Column(String(20))
    fused_confidence = Column(Float)
    
    intensity = Column(Float, default=0.5)
    context = Column(Text, nullable=True)
    
    user = relationship("User", back_populates="emotion_records")


class Conversation(Base):
    __tablename__ = "conversations"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    timestamp = Column(DateTime, default=datetime.utcnow)
    
    user_message = Column(Text)
    assistant_response = Column(Text)
    
    emotion_context = Column(String(20), nullable=True)
    knowledge_used = Column(Text, nullable=True)
    
    user = relationship("User", back_populates="conversations")


class WeeklyReport(Base):
    __tablename__ = "weekly_reports"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    generated_at = Column(DateTime, default=datetime.utcnow)
    
    start_date = Column(DateTime)
    end_date = Column(DateTime)
    
    emotion_summary = Column(Text)
    dominant_emotions = Column(Text)
    trends = Column(Text)
    recommendations = Column(Text)
    raw_analysis = Column(Text)
    
    user = relationship("User", back_populates="weekly_reports")


class TwinState(Base):
    __tablename__ = "twin_states"
    
    id = Column(Integer, primary_key=True, index=True)
    state_name = Column(String(50), unique=True)
    emotion_trigger = Column(String(20))
    expression = Column(String(50))
    movement = Column(String(100))
    light_color = Column(String(10))
    sound_pattern = Column(String(50))
