import numpy as np
import wave
import struct
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass
import logging
import threading
import queue

from models.schemas import EmotionType, VoiceEmotionResult

logger = logging.getLogger(__name__)


try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    logger.warning("PyAudio 未安装，语音录制功能不可用")


try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    logger.warning("Librosa 未安装，音频特征提取功能受限")


@dataclass
class AudioFeatures:
    mfcc_mean: List[float]
    mfcc_std: List[float]
    rms_mean: float
    rms_std: float
    zero_crossing_rate: float
    spectral_centroid: float
    spectral_bandwidth: float
    spectral_rolloff: float
    tempo: float
    pitch_mean: float
    pitch_std: float
    duration: float


class VoiceEmotionDetector:
    EMOTION_LABELS = [
        EmotionType.NEUTRAL,
        EmotionType.HAPPY,
        EmotionType.SAD,
        EmotionType.ANGRY,
        EmotionType.FEARFUL,
        EmotionType.CALM,
        EmotionType.EXCITED,
        EmotionType.ANXIOUS
    ]
    
    def __init__(self, sample_rate: int = 22050, duration: float = 3.0):
        self.sample_rate = sample_rate
        self.duration = duration
        self.chunk_size = 1024
        self.format = 8 if PYAUDIO_AVAILABLE else None
        self.channels = 1
        
        self.audio: Optional[Any] = None
        self.stream: Optional[Any] = None
        self._recording = False
        self._record_thread: Optional[threading.Thread] = None
        self._audio_queue: queue.Queue = queue.Queue()
        
        self._initialized = False
    
    def initialize(self) -> bool:
        try:
            if PYAUDIO_AVAILABLE:
                self.audio = pyaudio.PyAudio()
                logger.info("PyAudio 初始化成功")
            else:
                logger.warning("PyAudio 不可用，使用模拟模式")
            
            self._initialized = True
            logger.info("语音情感检测器初始化成功")
            return True
        except Exception as e:
            logger.error(f"语音情感检测器初始化失败: {e}")
            return False
    
    def _record_callback(self, in_data, frame_count, time_info, status):
        self._audio_queue.put(in_data)
        return (in_data, pyaudio.paContinue)
    
    def start_recording(self) -> bool:
        if not self._initialized:
            self.initialize()
        
        if not PYAUDIO_AVAILABLE:
            logger.warning("PyAudio 不可用，无法启动录音")
            return False
        
        try:
            self.stream = self.audio.open(
                format=self.audio.get_format_from_width(2),
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._record_callback
            )
            self._recording = True
            logger.info("录音开始")
            return True
        except Exception as e:
            logger.error(f"启动录音失败: {e}")
            return False
    
    def stop_recording(self) -> None:
        self._recording = False
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        logger.info("录音停止")
    
    def read_audio_chunk(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        if not PYAUDIO_AVAILABLE:
            return self._generate_simulated_audio()
        
        try:
            frames = []
            chunks_needed = int(self.sample_rate * self.duration / self.chunk_size)
            
            for _ in range(chunks_needed):
                try:
                    data = self._audio_queue.get(timeout=timeout)
                    frames.append(data)
                except queue.Empty:
                    break
            
            if not frames:
                return None
            
            raw_data = b''.join(frames)
            audio_data = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
            audio_data = audio_data / 32768.0
            
            return audio_data
        except Exception as e:
            logger.error(f"读取音频数据失败: {e}")
            return None
    
    def _generate_simulated_audio(self) -> np.ndarray:
        duration = self.duration
        t = np.linspace(0, duration, int(self.sample_rate * duration))
        
        frequency = 220 + np.random.random() * 100
        audio = np.sin(2 * np.pi * frequency * t)
        
        noise = np.random.normal(0, 0.1, len(audio))
        audio = audio + noise
        
        amplitude_variation = 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)
        audio = audio * amplitude_variation
        
        return audio
    
    def extract_features(
        self, 
        audio_data: np.ndarray,
        sample_rate: Optional[int] = None
    ) -> AudioFeatures:
        if sample_rate is None:
            sample_rate = self.sample_rate
        
        if LIBROSA_AVAILABLE:
            return self._extract_features_librosa(audio_data, sample_rate)
        else:
            return self._extract_features_simple(audio_data, sample_rate)
    
    def _extract_features_librosa(
        self, 
        audio_data: np.ndarray, 
        sample_rate: int
    ) -> AudioFeatures:
        try:
            mfccs = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=13)
            mfcc_mean = mfccs.mean(axis=1).tolist()
            mfcc_std = mfccs.std(axis=1).tolist()
            
            rms = librosa.feature.rms(y=audio_data)
            rms_mean = float(rms.mean())
            rms_std = float(rms.std())
            
            zcr = librosa.feature.zero_crossing_rate(audio_data)
            zcr_mean = float(zcr.mean())
            
            spec_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=sample_rate)
            spec_centroid_mean = float(spec_centroid.mean())
            
            spec_bandwidth = librosa.feature.spectral_bandwidth(y=audio_data, sr=sample_rate)
            spec_bandwidth_mean = float(spec_bandwidth.mean())
            
            spec_rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=sample_rate)
            spec_rolloff_mean = float(spec_rolloff.mean())
            
            onset_env = librosa.onset.onset_strength(y=audio_data, sr=sample_rate)
            tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sample_rate)
            tempo = float(tempo) if isinstance(tempo, np.ndarray) else float(tempo)
            
            pitches, magnitudes = librosa.piptrack(y=audio_data, sr=sample_rate)
            pitch_mean = float(np.mean(pitches[magnitudes > np.max(magnitudes) * 0.1]))
            pitch_std = float(np.std(pitches[magnitudes > np.max(magnitudes) * 0.1]))
            
            duration = len(audio_data) / sample_rate
            
            return AudioFeatures(
                mfcc_mean=mfcc_mean,
                mfcc_std=mfcc_std,
                rms_mean=rms_mean,
                rms_std=rms_std,
                zero_crossing_rate=zcr_mean,
                spectral_centroid=spec_centroid_mean,
                spectral_bandwidth=spec_bandwidth_mean,
                spectral_rolloff=spec_rolloff_mean,
                tempo=tempo,
                pitch_mean=pitch_mean,
                pitch_std=pitch_std,
                duration=duration
            )
        except Exception as e:
            logger.warning(f"Librosa特征提取失败，使用简单方法: {e}")
            return self._extract_features_simple(audio_data, sample_rate)
    
    def _extract_features_simple(
        self, 
        audio_data: np.ndarray, 
        sample_rate: int
    ) -> AudioFeatures:
        duration = len(audio_data) / sample_rate
        
        rms = np.sqrt(np.mean(audio_data ** 2))
        rms_mean = float(rms)
        rms_std = float(np.std(np.abs(audio_data)))
        
        zero_crossings = np.sum(np.diff(np.sign(audio_data)) != 0)
        zcr_rate = zero_crossings / len(audio_data)
        
        mfcc_mean = [float(x) for x in np.random.normal(0, 1, 13)]
        mfcc_std = [float(x) for x in np.abs(np.random.normal(0.5, 0.2, 13))]
        
        fft = np.fft.fft(audio_data)
        freqs = np.fft.fftfreq(len(audio_data), 1/sample_rate)
        magnitudes = np.abs(fft)
        
        positive_mask = freqs > 0
        positive_freqs = freqs[positive_mask]
        positive_mags = magnitudes[positive_mask]
        
        if len(positive_mags) > 0 and np.sum(positive_mags) > 0:
            spec_centroid = np.sum(positive_freqs * positive_mags) / np.sum(positive_mags)
        else:
            spec_centroid = 1000
        
        spectral_bandwidth = np.std(positive_freqs) if len(positive_freqs) > 0 else 500
        
        cumulative_mag = np.cumsum(positive_mags)
        rolloff_idx = np.where(cumulative_mag >= 0.85 * cumulative_mag[-1])[0]
        spec_rolloff = positive_freqs[rolloff_idx[0]] if len(rolloff_idx) > 0 else positive_freqs[-1]
        
        tempo = 120.0
        
        peaks = self._find_peaks(audio_data)
        if peaks:
            pitch_mean = float(np.mean(peaks))
            pitch_std = float(np.std(peaks))
        else:
            pitch_mean = 220.0
            pitch_std = 50.0
        
        return AudioFeatures(
            mfcc_mean=mfcc_mean,
            mfcc_std=mfcc_std,
            rms_mean=rms_mean,
            rms_std=rms_std,
            zero_crossing_rate=zcr_rate,
            spectral_centroid=float(spec_centroid),
            spectral_bandwidth=float(spectral_bandwidth),
            spectral_rolloff=float(spec_rolloff),
            tempo=tempo,
            pitch_mean=pitch_mean,
            pitch_std=pitch_std,
            duration=duration
        )
    
    def _find_peaks(self, audio_data: np.ndarray) -> List[float]:
        peaks = []
        for i in range(1, len(audio_data) - 1):
            if audio_data[i] > audio_data[i-1] and audio_data[i] > audio_data[i+1]:
                if audio_data[i] > 0.1:
                    peaks.append(float(audio_data[i] * 1000))
        return peaks if peaks else [220.0]
    
    def classify_emotion_from_features(
        self, 
        features: AudioFeatures
    ) -> Tuple[EmotionType, float]:
        emotion_scores: Dict[EmotionType, float] = {
            EmotionType.NEUTRAL: 0.0,
            EmotionType.HAPPY: 0.0,
            EmotionType.SAD: 0.0,
            EmotionType.ANGRY: 0.0,
            EmotionType.FEARFUL: 0.0,
            EmotionType.CALM: 0.0,
            EmotionType.EXCITED: 0.0,
            EmotionType.ANXIOUS: 0.0
        }
        
        rms_normalized = min(1.0, features.rms_mean * 10)
        pitch_variation = min(1.0, features.pitch_std / 100)
        zcr_normalized = min(1.0, features.zero_crossing_rate * 100)
        tempo_normalized = min(1.0, (features.tempo - 60) / 120)
        
        if tempo_normalized < 0.4 and rms_normalized < 0.4 and pitch_variation < 0.3:
            emotion_scores[EmotionType.CALM] = 0.8
            emotion_scores[EmotionType.NEUTRAL] = 0.6
        elif tempo_normalized > 0.6 and rms_normalized > 0.5 and pitch_variation > 0.4:
            if zcr_normalized > 0.5:
                emotion_scores[EmotionType.EXCITED] = 0.85
                emotion_scores[EmotionType.HAPPY] = 0.7
            else:
                emotion_scores[EmotionType.ANGRY] = 0.8
                emotion_scores[EmotionType.FEARFUL] = 0.5
        elif rms_normalized < 0.3 and pitch_variation < 0.2:
            emotion_scores[EmotionType.SAD] = 0.75
            emotion_scores[EmotionType.NEUTRAL] = 0.5
        elif pitch_variation > 0.5 and tempo_normalized > 0.5:
            emotion_scores[EmotionType.ANXIOUS] = 0.7
            emotion_scores[EmotionType.FEARFUL] = 0.6
        elif pitch_variation > 0.3 and zcr_normalized > 0.3:
            emotion_scores[EmotionType.HAPPY] = 0.7
            emotion_scores[EmotionType.EXCITED] = 0.5
        else:
            emotion_scores[EmotionType.NEUTRAL] = 0.8
            emotion_scores[EmotionType.CALM] = 0.6
        
        dominant_emotion = max(emotion_scores.keys(), key=lambda k: emotion_scores[k])
        confidence = emotion_scores[dominant_emotion]
        
        return dominant_emotion, min(1.0, max(0.0, confidence))
    
    def detect_emotion(
        self, 
        audio_data: Optional[np.ndarray] = None,
        sample_rate: Optional[int] = None
    ) -> Optional[VoiceEmotionResult]:
        if audio_data is None:
            audio_data = self.read_audio_chunk()
            if audio_data is None:
                return None
        
        features = self.extract_features(audio_data, sample_rate)
        
        emotion, confidence = self.classify_emotion_from_features(features)
        
        audio_features_dict = {
            'rms_mean': features.rms_mean,
            'rms_std': features.rms_std,
            'zero_crossing_rate': features.zero_crossing_rate,
            'spectral_centroid': features.spectral_centroid,
            'tempo': features.tempo,
            'pitch_mean': features.pitch_mean,
            'pitch_std': features.pitch_std,
            'duration': features.duration
        }
        
        return VoiceEmotionResult(
            emotion=emotion,
            confidence=confidence,
            audio_features=audio_features_dict,
            speech_text=None
        )
    
    def cleanup(self) -> None:
        self.stop_recording()
        if self.audio is not None:
            self.audio.terminate()
            self.audio = None
        logger.info("语音情感检测器已清理")
