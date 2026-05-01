import cv2
import numpy as np
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
import logging
from pathlib import Path

from models.schemas import EmotionType, FaceEmotionResult

logger = logging.getLogger(__name__)


@dataclass
class FaceBoundingBox:
    x: int
    y: int
    width: int
    height: int


@dataclass
class MicroExpressionFeatures:
    eyebrow_raise: float
    eye_widening: float
    mouth_stretch: float
    lip_press: float
    nose_wrinkle: float
    jaw_drop: float


class FaceEmotionDetector:
    EMOTION_LABELS = [
        EmotionType.ANGRY,
        EmotionType.DISGUSTED,
        EmotionType.FEARFUL,
        EmotionType.HAPPY,
        EmotionType.SAD,
        EmotionType.SURPRISED,
        EmotionType.NEUTRAL
    ]
    
    def __init__(self, camera_index: int = 0, confidence_threshold: float = 0.5):
        self.camera_index = camera_index
        self.confidence_threshold = confidence_threshold
        self.cap: Optional[cv2.VideoCapture] = None
        self.face_cascade: Optional[cv2.CascadeClassifier] = None
        self.emotion_model: Optional[Any] = None
        self._initialized = False
    
    def initialize(self) -> bool:
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            self._load_emotion_model()
            self._initialized = True
            logger.info("面部表情检测器初始化成功")
            return True
        except Exception as e:
            logger.error(f"面部表情检测器初始化失败: {e}")
            return False
    
    def _load_emotion_model(self) -> None:
        try:
            self.emotion_model = EmotionClassifierModel()
            logger.info("表情识别模型加载成功")
        except Exception as e:
            logger.warning(f"加载高级表情模型失败，使用基础分类器: {e}")
            self.emotion_model = None
    
    def start_camera(self) -> bool:
        if self._initialized is False:
            self.initialize()
        
        try:
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                logger.error("无法打开摄像头")
                return False
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            logger.info("摄像头启动成功")
            return True
        except Exception as e:
            logger.error(f"启动摄像头失败: {e}")
            return False
    
    def stop_camera(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("摄像头已关闭")
    
    def capture_frame(self) -> Optional[np.ndarray]:
        if self.cap is None or not self.cap.isOpened():
            return None
        
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        return frame
    
    def detect_face(self, frame: np.ndarray) -> Optional[FaceBoundingBox]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(faces) > 0:
            x, y, w, h = faces[0]
            return FaceBoundingBox(x=x, y=y, width=w, height=h)
        
        return None
    
    def extract_micro_expression_features(
        self, 
        frame: np.ndarray, 
        face_box: FaceBoundingBox
    ) -> MicroExpressionFeatures:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        face_roi = gray[face_box.y:face_box.y + face_box.height,
                       face_box.x:face_box.x + face_box.width]
        
        if face_roi.size == 0:
            return MicroExpressionFeatures(
                eyebrow_raise=0.0,
                eye_widening=0.0,
                mouth_stretch=0.0,
                lip_press=0.0,
                nose_wrinkle=0.0,
                jaw_drop=0.0
            )
        
        face_roi = cv2.resize(face_roi, (100, 100))
        
        upper_face = face_roi[:40, :]
        middle_face = face_roi[40:70, :]
        lower_face = face_roi[70:, :]
        
        eyebrow_raise = float(np.std(upper_face[:20, :]) / 255.0)
        eye_widening = float(np.std(upper_face[20:40, :]) / 255.0)
        nose_wrinkle = float(np.std(middle_face) / 255.0)
        mouth_stretch = float(np.std(lower_face[:, 20:80]) / 255.0)
        lip_press = float(1.0 - np.mean(lower_face[30:, :]) / 255.0)
        jaw_drop = float(np.std(lower_face[20:, 30:70]) / 255.0)
        
        return MicroExpressionFeatures(
            eyebrow_raise=max(0.0, min(1.0, eyebrow_raise)),
            eye_widening=max(0.0, min(1.0, eye_widening)),
            mouth_stretch=max(0.0, min(1.0, mouth_stretch)),
            lip_press=max(0.0, min(1.0, lip_press)),
            nose_wrinkle=max(0.0, min(1.0, nose_wrinkle)),
            jaw_drop=max(0.0, min(1.0, jaw_drop))
        )
    
    def classify_emotion_from_features(
        self, 
        features: MicroExpressionFeatures
    ) -> Tuple[EmotionType, float]:
        emotion_scores: Dict[EmotionType, float] = {}
        
        happiness_score = features.mouth_stretch * 0.6 + features.eyebrow_raise * 0.4
        emotion_scores[EmotionType.HAPPY] = happiness_score
        
        sadness_score = features.lip_press * 0.5 + (1.0 - features.eye_widening) * 0.5
        emotion_scores[EmotionType.SAD] = sadness_score
        
        anger_score = (features.nose_wrinkle * 0.4 + 
                      features.eyebrow_raise * 0.3 + 
                      features.lip_press * 0.3)
        emotion_scores[EmotionType.ANGRY] = anger_score
        
        fear_score = features.eye_widening * 0.5 + features.eyebrow_raise * 0.5
        emotion_scores[EmotionType.FEARFUL] = fear_score
        
        surprise_score = features.eye_widening * 0.4 + features.jaw_drop * 0.6
        emotion_scores[EmotionType.SURPRISED] = surprise_score
        
        disgust_score = features.nose_wrinkle * 0.6 + features.lip_press * 0.4
        emotion_scores[EmotionType.DISGUSTED] = disgust_score
        
        max_variation = max(
            abs(features.eyebrow_raise - 0.3),
            abs(features.eye_widening - 0.3),
            abs(features.mouth_stretch - 0.2),
            abs(features.lip_press - 0.3),
            abs(features.nose_wrinkle - 0.2),
            abs(features.jaw_drop - 0.1)
        )
        emotion_scores[EmotionType.NEUTRAL] = max(0.0, 1.0 - max_variation * 2)
        
        dominant_emotion = max(emotion_scores.keys(), key=lambda k: emotion_scores[k])
        confidence = emotion_scores[dominant_emotion]
        
        return dominant_emotion, min(1.0, max(0.0, confidence))
    
    def detect_emotion(self, frame: Optional[np.ndarray] = None) -> Optional[FaceEmotionResult]:
        if frame is None:
            frame = self.capture_frame()
            if frame is None:
                return None
        
        face_box = self.detect_face(frame)
        if face_box is None:
            return None
        
        micro_features = self.extract_micro_expression_features(frame, face_box)
        
        emotion, confidence = self.classify_emotion_from_features(micro_features)
        
        if confidence < self.confidence_threshold:
            emotion = EmotionType.NEUTRAL
        
        return FaceEmotionResult(
            emotion=emotion,
            confidence=confidence,
            micro_expression_features={
                'eyebrow_raise': micro_features.eyebrow_raise,
                'eye_widening': micro_features.eye_widening,
                'mouth_stretch': micro_features.mouth_stretch,
                'lip_press': micro_features.lip_press,
                'nose_wrinkle': micro_features.nose_wrinkle,
                'jaw_drop': micro_features.jaw_drop
            },
            face_bounding_box={
                'x': face_box.x,
                'y': face_box.y,
                'width': face_box.width,
                'height': face_box.height
            }
        )
    
    def get_visualization_frame(self, frame: np.ndarray, result: FaceEmotionResult) -> np.ndarray:
        if result.face_bounding_box:
            x = result.face_bounding_box['x']
            y = result.face_bounding_box['y']
            w = result.face_bounding_box['width']
            h = result.face_bounding_box['height']
            
            color = self._get_emotion_color(result.emotion)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            text = f"{result.emotion.value}: {result.confidence:.2f}"
            cv2.putText(frame, text, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return frame
    
    def _get_emotion_color(self, emotion: EmotionType) -> Tuple[int, int, int]:
        color_map = {
            EmotionType.HAPPY: (0, 255, 0),
            EmotionType.SAD: (255, 0, 0),
            EmotionType.ANGRY: (0, 0, 255),
            EmotionType.FEARFUL: (128, 0, 128),
            EmotionType.SURPRISED: (255, 255, 0),
            EmotionType.DISGUSTED: (165, 42, 42),
            EmotionType.NEUTRAL: (128, 128, 128),
            EmotionType.ANXIOUS: (255, 165, 0),
            EmotionType.CALM: (0, 191, 255),
            EmotionType.EXCITED: (255, 105, 180)
        }
        return color_map.get(emotion, (128, 128, 128))


class EmotionClassifierModel:
    def __init__(self):
        self._is_dummy = True
        logger.info("使用基础表情分类器（演示模式）")
    
    def predict(self, face_roi: np.ndarray) -> Tuple[int, float]:
        brightness = np.mean(face_roi)
        contrast = np.std(face_roi)
        
        if contrast > 50:
            if brightness > 120:
                return 3, 0.75
            else:
                return 4, 0.65
        elif brightness < 80:
            return 0, 0.60
        else:
            return 6, 0.80
