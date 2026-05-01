from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import logging
import numpy as np

from models.schemas import (
    EmotionType, 
    FaceEmotionResult, 
    VoiceEmotionResult, 
    FusedEmotionResult
)

logger = logging.getLogger(__name__)


@dataclass
class EmotionHistory:
    timestamp: datetime
    face_emotion: Optional[EmotionType] = None
    face_confidence: float = 0.0
    voice_emotion: Optional[EmotionType] = None
    voice_confidence: float = 0.0


class EmotionFusionEngine:
    EMOTION_HIERARCHY = {
        EmotionType.HAPPY: ["positive", "high_arousal"],
        EmotionType.EXCITED: ["positive", "high_arousal"],
        EmotionType.CALM: ["positive", "low_arousal"],
        EmotionType.NEUTRAL: ["neutral", "medium_arousal"],
        EmotionType.SAD: ["negative", "low_arousal"],
        EmotionType.ANGRY: ["negative", "high_arousal"],
        EmotionType.FEARFUL: ["negative", "high_arousal"],
        EmotionType.ANXIOUS: ["negative", "medium_arousal"],
        EmotionType.SURPRISED: ["neutral", "high_arousal"],
        EmotionType.DISGUSTED: ["negative", "medium_arousal"]
    }
    
    EMOTION_SIMILARITY: Dict[EmotionType, Dict[EmotionType, float]] = {
        EmotionType.HAPPY: {
            EmotionType.EXCITED: 0.8,
            EmotionType.CALM: 0.6,
            EmotionType.NEUTRAL: 0.4
        },
        EmotionType.SAD: {
            EmotionType.ANXIOUS: 0.5,
            EmotionType.NEUTRAL: 0.3
        },
        EmotionType.ANGRY: {
            EmotionType.FEARFUL: 0.4,
            EmotionType.DISGUSTED: 0.5
        },
        EmotionType.FEARFUL: {
            EmotionType.ANXIOUS: 0.7,
            EmotionType.SURPRISED: 0.3
        },
        EmotionType.ANXIOUS: {
            EmotionType.SAD: 0.5,
            EmotionType.FEARFUL: 0.7
        }
    }
    
    def __init__(self):
        self.history: List[EmotionHistory] = []
        self.max_history_size: int = 100
        self.default_face_weight: float = 0.6
        self.default_voice_weight: float = 0.4
    
    def fuse(
        self,
        face_result: Optional[FaceEmotionResult] = None,
        voice_result: Optional[VoiceEmotionResult] = None,
        use_history: bool = True
    ) -> FusedEmotionResult:
        face_emotion = face_result.emotion if face_result else None
        face_conf = face_result.confidence if face_result else 0.0
        
        voice_emotion = voice_result.emotion if voice_result else None
        voice_conf = voice_result.confidence if voice_result else 0.0
        
        self._add_to_history(face_emotion, face_conf, voice_emotion, voice_conf)
        
        if face_emotion is None and voice_emotion is None:
            return FusedEmotionResult(
                primary_emotion=EmotionType.NEUTRAL,
                secondary_emotions=[],
                confidence=0.5,
                intensity=0.5,
                face_contribution=0.0,
                voice_contribution=0.0
            )
        
        emotion_scores: Dict[EmotionType, float] = {}
        face_weight, voice_weight = self._calculate_weights(face_conf, voice_conf)
        
        if face_emotion and face_conf > 0:
            face_score = face_conf * face_weight
            if face_emotion in emotion_scores:
                emotion_scores[face_emotion] += face_score
            else:
                emotion_scores[face_emotion] = face_score
            
            for similar_emo, sim_score in self.EMOTION_SIMILARITY.get(face_emotion, {}).items():
                secondary_score = face_score * sim_score * 0.5
                if similar_emo in emotion_scores:
                    emotion_scores[similar_emo] += secondary_score
                else:
                    emotion_scores[similar_emo] = secondary_score
        
        if voice_emotion and voice_conf > 0:
            voice_score = voice_conf * voice_weight
            if voice_emotion in emotion_scores:
                emotion_scores[voice_emotion] += voice_score
            else:
                emotion_scores[voice_emotion] = voice_score
            
            for similar_emo, sim_score in self.EMOTION_SIMILARITY.get(voice_emotion, {}).items():
                secondary_score = voice_score * sim_score * 0.5
                if similar_emo in emotion_scores:
                    emotion_scores[similar_emo] += secondary_score
                else:
                    emotion_scores[similar_emo] = secondary_score
        
        if use_history and len(self.history) >= 3:
            history_boost = self._calculate_history_boost()
            for emo, boost in history_boost.items():
                if emo in emotion_scores:
                    emotion_scores[emo] += boost * 0.2
        
        total_score = sum(emotion_scores.values())
        if total_score > 0:
            for emo in emotion_scores:
                emotion_scores[emo] /= total_score
        
        sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)
        
        primary_emotion = sorted_emotions[0][0]
        primary_confidence = sorted_emotions[0][1]
        
        secondary_emotions = [emo for emo, _ in sorted_emotions[1:3] if _ > 0.1]
        
        intensity = self._calculate_intensity(
            face_conf, voice_conf, 
            primary_emotion, 
            len(secondary_emotions)
        )
        
        return FusedEmotionResult(
            primary_emotion=primary_emotion,
            secondary_emotions=secondary_emotions,
            confidence=primary_confidence,
            intensity=intensity,
            face_contribution=face_weight if face_emotion else 0.0,
            voice_contribution=voice_weight if voice_emotion else 0.0
        )
    
    def _calculate_weights(self, face_conf: float, voice_conf: float) -> Tuple[float, float]:
        if face_conf <= 0 and voice_conf <= 0:
            return 0.5, 0.5
        
        if face_conf <= 0:
            return 0.0, 1.0
        
        if voice_conf <= 0:
            return 1.0, 0.0
        
        total_conf = face_conf + voice_conf
        face_weight = face_conf / total_conf
        voice_weight = voice_conf / total_conf
        
        if face_weight > 0.8:
            face_weight = 0.8
            voice_weight = 0.2
        elif voice_weight > 0.8:
            voice_weight = 0.8
            face_weight = 0.2
        
        return face_weight, voice_weight
    
    def _add_to_history(
        self,
        face_emotion: Optional[EmotionType],
        face_conf: float,
        voice_emotion: Optional[EmotionType],
        voice_conf: float
    ) -> None:
        history_item = EmotionHistory(
            timestamp=datetime.now(),
            face_emotion=face_emotion,
            face_confidence=face_conf,
            voice_emotion=voice_emotion,
            voice_confidence=voice_conf
        )
        
        self.history.append(history_item)
        
        if len(self.history) > self.max_history_size:
            self.history = self.history[-self.max_history_size:]
    
    def _calculate_history_boost(self) -> Dict[EmotionType, float]:
        if len(self.history) < 3:
            return {}
        
        recent_history = self.history[-5:]
        
        emotion_counts: Dict[EmotionType, float] = {}
        
        for item in recent_history:
            if item.face_emotion and item.face_confidence > 0.3:
                if item.face_emotion in emotion_counts:
                    emotion_counts[item.face_emotion] += item.face_confidence
                else:
                    emotion_counts[item.face_emotion] = item.face_confidence
            
            if item.voice_emotion and item.voice_confidence > 0.3:
                if item.voice_emotion in emotion_counts:
                    emotion_counts[item.voice_emotion] += item.voice_confidence * 0.7
                else:
                    emotion_counts[item.voice_emotion] = item.voice_confidence * 0.7
        
        total = sum(emotion_counts.values())
        if total > 0:
            for emo in emotion_counts:
                emotion_counts[emo] /= total
        
        return emotion_counts
    
    def _calculate_intensity(
        self,
        face_conf: float,
        voice_conf: float,
        primary_emotion: EmotionType,
        secondary_count: int
    ) -> float:
        base_intensity = (face_conf + voice_conf) / 2
        
        valence, arousal = self._get_valence_arousal(primary_emotion)
        
        if "high_arousal" in arousal:
            base_intensity *= 1.3
        elif "low_arousal" in arousal:
            base_intensity *= 0.8
        
        if secondary_count > 0:
            base_intensity *= 0.9
        
        intensity = max(0.0, min(1.0, base_intensity))
        
        return intensity
    
    def _get_valence_arousal(self, emotion: EmotionType) -> Tuple[str, List[str]]:
        traits = self.EMOTION_HIERARCHY.get(emotion, ["neutral", "medium_arousal"])
        valence = traits[0] if len(traits) > 0 else "neutral"
        arousal = traits[1:] if len(traits) > 1 else ["medium_arousal"]
        return valence, arousal
    
    def get_recent_emotions(self, minutes: int = 5) -> Dict[EmotionType, int]:
        from datetime import timedelta
        
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        emotion_counts: Dict[EmotionType, int] = {}
        
        for item in self.history:
            if item.timestamp >= cutoff_time:
                if item.face_emotion:
                    if item.face_emotion in emotion_counts:
                        emotion_counts[item.face_emotion] += 1
                    else:
                        emotion_counts[item.face_emotion] = 1
        
        return emotion_counts
    
    def clear_history(self) -> None:
        self.history = []
        logger.info("情绪历史已清除")
