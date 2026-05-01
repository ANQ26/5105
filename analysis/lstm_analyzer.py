from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
import numpy as np
import random

from models.schemas import EmotionType

logger = logging.getLogger(__name__)


@dataclass
class DailyEmotionSummary:
    date: datetime
    emotion_counts: Dict[EmotionType, int]
    dominant_emotion: EmotionType
    average_intensity: float
    peak_emotions: List[Tuple[EmotionType, float]]
    conversation_count: int


@dataclass
class WeeklyAnalysisResult:
    start_date: datetime
    end_date: datetime
    emotion_distribution: Dict[str, float]
    dominant_emotions: List[Tuple[str, float]]
    trends: List[Dict[str, Any]]
    emotional_variability: float
    recovery_events: List[Dict[str, Any]]
    stress_periods: List[Dict[str, Any]]
    recommendations: List[str]
    summary_text: str


class SimpleLSTMEmotionPredictor:
    def __init__(self, input_size: int = 10, hidden_size: int = 128, num_layers: int = 2):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self._weights: Dict[str, np.ndarray] = {}
        self._initialize_weights()
    
    def _initialize_weights(self) -> None:
        scale = 1.0 / np.sqrt(self.hidden_size)
        
        self._weights = {
            'W_ih': np.random.uniform(-scale, scale, (4 * self.hidden_size, self.input_size)),
            'W_hh': np.random.uniform(-scale, scale, (4 * self.hidden_size, self.hidden_size)),
            'b_ih': np.zeros(4 * self.hidden_size),
            'b_hh': np.zeros(4 * self.hidden_size),
            'W_out': np.random.uniform(-scale, scale, (len(EmotionType), self.hidden_size)),
            'b_out': np.zeros(len(EmotionType))
        }
        logger.info("简单LSTM模型权重初始化完成")
    
    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))
    
    def _tanh(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x)
    
    def _lstm_cell(
        self,
        x: np.ndarray,
        h_prev: np.ndarray,
        c_prev: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        gates = np.dot(self._weights['W_ih'], x) + self._weights['b_ih']
        gates += np.dot(self._weights['W_hh'], h_prev) + self._weights['b_hh']
        
        i_gate = self._sigmoid(gates[:self.hidden_size])
        f_gate = self._sigmoid(gates[self.hidden_size:2*self.hidden_size])
        c_gate = self._tanh(gates[2*self.hidden_size:3*self.hidden_size])
        o_gate = self._sigmoid(gates[3*self.hidden_size:])
        
        c_next = f_gate * c_prev + i_gate * c_gate
        h_next = o_gate * self._tanh(c_next)
        
        return h_next, c_next
    
    def predict_sequence(self, sequence: List[np.ndarray]) -> np.ndarray:
        h = np.zeros(self.hidden_size)
        c = np.zeros(self.hidden_size)
        
        for x in sequence:
            h, c = self._lstm_cell(x, h, c)
        
        output = np.dot(self._weights['W_out'], h) + self._weights['b_out']
        output = np.exp(output - np.max(output))
        output = output / np.sum(output)
        
        return output


class WeeklyReportGenerator:
    EMOTION_CATEGORIES = {
        "positive": [EmotionType.HAPPY, EmotionType.EXCITED, EmotionType.CALM],
        "negative": [EmotionType.SAD, EmotionType.ANGRY, EmotionType.FEARFUL, EmotionType.ANXIOUS, EmotionType.DISGUSTED],
        "neutral": [EmotionType.NEUTRAL, EmotionType.SURPRISED]
    }
    
    RECOMMENDATIONS_TEMPLATE = {
        "high_stress": [
            "建议每天安排10-15分钟的正念冥想时间",
            "考虑减少咖啡因摄入，尤其是在下午",
            "确保每晚7-8小时的高质量睡眠",
            "尝试渐进性肌肉放松练习来缓解紧张"
        ],
        "low_positive": [
            "尝试每天记录3件值得感恩的事情",
            "安排一些社交活动与朋友或家人相聚",
            "参与一些能带来成就感的小活动",
            "考虑培养一个新的兴趣爱好"
        ],
        "good_balance": [
            "继续保持当前的积极生活节奏",
            "可以尝试分享你的积极经验给他人",
            "考虑记录下让你感到快乐的时刻",
            "保持规律的运动和休息习惯"
        ],
        "variable_mood": [
            "尝试记录情绪日记，观察情绪变化的规律",
            "注意识别情绪变化的触发因素",
            "建立稳定的日常作息有助于情绪稳定",
            "考虑学习一些情绪调节技巧"
        ]
    }
    
    def __init__(self):
        self.lstm_model = SimpleLSTMEmotionPredictor()
        logger.info("LSTM心理状态分析器初始化完成")
    
    def _prepare_sequence_data(
        self,
        daily_summaries: List[DailyEmotionSummary]
    ) -> List[np.ndarray]:
        sequence = []
        
        for summary in daily_summaries:
            features = np.zeros(self.lstm_model.input_size)
            
            positive_count = sum(
                summary.emotion_counts.get(e, 0) 
                for e in self.EMOTION_CATEGORIES["positive"]
            )
            negative_count = sum(
                summary.emotion_counts.get(e, 0) 
                for e in self.EMOTION_CATEGORIES["negative"]
            )
            total_count = max(1, positive_count + negative_count + summary.emotion_counts.get(EmotionType.NEUTRAL, 0))
            
            features[0] = positive_count / total_count
            features[1] = negative_count / total_count
            features[2] = summary.average_intensity
            features[3] = summary.conversation_count / 10.0
            features[4] = 1.0 if summary.dominant_emotion in self.EMOTION_CATEGORIES["positive"] else 0.0
            features[5] = 1.0 if summary.dominant_emotion in self.EMOTION_CATEGORIES["negative"] else 0.0
            features[6] = len(summary.peak_emotions) / 5.0
            features[7] = np.random.random() * 0.1
            features[8] = np.random.random() * 0.1
            features[9] = np.random.random() * 0.1
            
            sequence.append(features)
        
        return sequence
    
    def analyze_emotion_trends(
        self,
        daily_summaries: List[DailyEmotionSummary]
    ) -> Tuple[List[Dict[str, Any]], float]:
        if not daily_summaries:
            return [], 0.5
        
        trends = []
        
        positive_ratios = []
        negative_ratios = []
        intensities = []
        
        for summary in daily_summaries:
            positive_count = sum(
                summary.emotion_counts.get(e, 0) 
                for e in self.EMOTION_CATEGORIES["positive"]
            )
            negative_count = sum(
                summary.emotion_counts.get(e, 0) 
                for e in self.EMOTION_CATEGORIES["negative"]
            )
            total = max(1, positive_count + negative_count + summary.emotion_counts.get(EmotionType.NEUTRAL, 0))
            
            positive_ratios.append(positive_count / total)
            negative_ratios.append(negative_count / total)
            intensities.append(summary.average_intensity)
        
        if len(positive_ratios) >= 3:
            first_half = np.mean(positive_ratios[:len(positive_ratios)//2])
            second_half = np.mean(positive_ratios[len(positive_ratios)//2:])
            
            if second_half > first_half + 0.1:
                trends.append({
                    "type": "positive_rising",
                    "description": "积极情绪呈现上升趋势",
                    "change": float(second_half - first_half),
                    "significance": "high" if (second_half - first_half) > 0.2 else "medium"
                })
            elif second_half < first_half - 0.1:
                trends.append({
                    "type": "positive_declining",
                    "description": "积极情绪呈现下降趋势",
                    "change": float(second_half - first_half),
                    "significance": "high" if (first_half - second_half) > 0.2 else "medium"
                })
        
        if len(negative_ratios) >= 3:
            first_half = np.mean(negative_ratios[:len(negative_ratios)//2])
            second_half = np.mean(negative_ratios[len(negative_ratios)//2:])
            
            if second_half > first_half + 0.1:
                trends.append({
                    "type": "negative_rising",
                    "description": "消极情绪呈现上升趋势",
                    "change": float(second_half - first_half),
                    "significance": "high" if (second_half - first_half) > 0.2 else "medium"
                })
        
        intensity_variability = float(np.std(intensities)) if len(intensities) > 1 else 0.0
        
        if intensity_variability > 0.3:
            trends.append({
                "type": "high_variability",
                "description": "情绪强度波动较大",
                "variability": intensity_variability,
                "significance": "high" if intensity_variability > 0.5 else "medium"
            })
        
        return trends, intensity_variability
    
    def detect_significant_events(
        self,
        daily_summaries: List[DailyEmotionSummary]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        recovery_events = []
        stress_periods = []
        
        for i, summary in enumerate(daily_summaries):
            negative_count = sum(
                summary.emotion_counts.get(e, 0) 
                for e in self.EMOTION_CATEGORIES["negative"]
            )
            positive_count = sum(
                summary.emotion_counts.get(e, 0) 
                for e in self.EMOTION_CATEGORIES["positive"]
            )
            
            if negative_count > positive_count * 2 and summary.average_intensity > 0.6:
                stress_periods.append({
                    "date": summary.date.strftime("%Y-%m-%d"),
                    "dominant_emotion": summary.dominant_emotion.value,
                    "intensity": summary.average_intensity,
                    "severity": "high" if summary.average_intensity > 0.8 else "medium"
                })
            
            if i > 0:
                prev_summary = daily_summaries[i-1]
                prev_negative = sum(
                    prev_summary.emotion_counts.get(e, 0) 
                    for e in self.EMOTION_CATEGORIES["negative"]
                )
                prev_positive = sum(
                    prev_summary.emotion_counts.get(e, 0) 
                    for e in self.EMOTION_CATEGORIES["positive"]
                )
                
                if (prev_negative > prev_positive and 
                    positive_count > negative_count and
                    summary.average_intensity > 0.5):
                    recovery_events.append({
                        "date": summary.date.strftime("%Y-%m-%d"),
                        "from_emotion": prev_summary.dominant_emotion.value,
                        "to_emotion": summary.dominant_emotion.value,
                        "recovery_quality": "good" if summary.average_intensity > 0.7 else "moderate"
                    })
        
        return recovery_events, stress_periods
    
    def generate_recommendations(
        self,
        trends: List[Dict[str, Any]],
        stress_periods: List[Dict[str, Any]],
        emotion_distribution: Dict[str, float],
        variability: float
    ) -> List[str]:
        recommendations = []
        recommendation_types = set()
        
        if len(stress_periods) >= 2 or any(t["type"] == "negative_rising" for t in trends):
            recommendation_types.add("high_stress")
        
        if emotion_distribution.get("positive", 0) < 0.3:
            recommendation_types.add("low_positive")
        
        if variability > 0.3:
            recommendation_types.add("variable_mood")
        
        if not recommendation_types:
            recommendation_types.add("good_balance")
        
        for rec_type in recommendation_types:
            if rec_type in self.RECOMMENDATIONS_TEMPLATE:
                available_recs = self.RECOMMENDATIONS_TEMPLATE[rec_type]
                selected = random.sample(available_recs, min(2, len(available_recs)))
                recommendations.extend(selected)
        
        return recommendations
    
    def generate_summary_text(
        self,
        start_date: datetime,
        end_date: datetime,
        emotion_distribution: Dict[str, float],
        dominant_emotions: List[Tuple[str, float]],
        trends: List[Dict[str, Any]],
        recovery_events: List[Dict[str, Any]],
        stress_periods: List[Dict[str, Any]]
    ) -> str:
        date_range = f"{start_date.strftime('%Y年%m月%d日')} 至 {end_date.strftime('%Y年%m月%d日')}"
        
        summary_parts = [
            f"## 心理状态周报 - {date_range}\n",
            "### 情绪概览"
        ]
        
        dominant_name = dominant_emotions[0][0] if dominant_emotions else "中性"
        dominant_ratio = dominant_emotions[0][1] if dominant_emotions else 0.5
        
        summary_parts.append(
            f"本周主导情绪为**{dominant_name}**，占比约{dominant_ratio*100:.0f}%。"
        )
        
        if emotion_distribution.get("positive", 0) > 0.5:
            summary_parts.append("整体情绪偏向积极，这是一个很好的状态！")
        elif emotion_distribution.get("negative", 0) > 0.4:
            summary_parts.append("本周消极情绪较多，建议关注自我调节。")
        else:
            summary_parts.append("情绪状态相对平稳。")
        
        summary_parts.append("\n### 趋势分析")
        
        if trends:
            for trend in trends:
                summary_parts.append(f"- {trend['description']}")
        else:
            summary_parts.append("- 情绪状态相对稳定，无明显趋势变化。")
        
        summary_parts.append("\n### 重要事件")
        
        if recovery_events:
            summary_parts.append(f"**情绪恢复事件**: 本周观察到 {len(recovery_events)} 次情绪从消极转向积极的恢复过程。")
        
        if stress_periods:
            summary_parts.append(f"**压力时期**: 本周识别到 {len(stress_periods)} 个需要关注的压力时段。")
        
        if not recovery_events and not stress_periods:
            summary_parts.append("本周无特别显著的情绪波动事件。")
        
        return "\n".join(summary_parts)
    
    def generate_weekly_report(
        self,
        daily_summaries: List[DailyEmotionSummary],
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> WeeklyAnalysisResult:
        if not daily_summaries:
            daily_summaries = self._generate_sample_daily_data()
        
        if start_date is None:
            start_date = daily_summaries[0].date if daily_summaries else datetime.now() - timedelta(days=7)
        if end_date is None:
            end_date = daily_summaries[-1].date if daily_summaries else datetime.now()
        
        sequence_data = self._prepare_sequence_data(daily_summaries)
        predicted_emotions = self.lstm_model.predict_sequence(sequence_data)
        
        emotion_distribution = self._calculate_emotion_distribution(daily_summaries)
        
        dominant_emotions = sorted(
            emotion_distribution.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        trends, variability = self.analyze_emotion_trends(daily_summaries)
        
        recovery_events, stress_periods = self.detect_significant_events(daily_summaries)
        
        recommendations = self.generate_recommendations(
            trends, stress_periods, emotion_distribution, variability
        )
        
        summary_text = self.generate_summary_text(
            start_date, end_date,
            emotion_distribution, dominant_emotions,
            trends, recovery_events, stress_periods
        )
        
        result = WeeklyAnalysisResult(
            start_date=start_date,
            end_date=end_date,
            emotion_distribution=emotion_distribution,
            dominant_emotions=dominant_emotions[:3],
            trends=trends,
            emotional_variability=variability,
            recovery_events=recovery_events,
            stress_periods=stress_periods,
            recommendations=recommendations,
            summary_text=summary_text
        )
        
        logger.info(f"周报生成完成，涵盖 {len(daily_summaries)} 天数据")
        return result
    
    def _calculate_emotion_distribution(
        self,
        daily_summaries: List[DailyEmotionSummary]
    ) -> Dict[str, float]:
        emotion_counts: Dict[str, int] = {
            "happy": 0, "sad": 0, "angry": 0, "fearful": 0,
            "surprised": 0, "disgusted": 0, "neutral": 0,
            "anxious": 0, "calm": 0, "excited": 0
        }
        
        for summary in daily_summaries:
            for emotion, count in summary.emotion_counts.items():
                emotion_key = emotion.value
                if emotion_key in emotion_counts:
                    emotion_counts[emotion_key] += count
        
        total = sum(emotion_counts.values())
        if total == 0:
            return {"neutral": 1.0}
        
        distribution = {
            k: v / total for k, v in emotion_counts.items() if v > 0
        }
        
        return distribution
    
    def _generate_sample_daily_data(self) -> List[DailyEmotionSummary]:
        daily_summaries = []
        base_date = datetime.now() - timedelta(days=6)
        
        for i in range(7):
            date = base_date + timedelta(days=i)
            
            emotion_counts: Dict[EmotionType, int] = {}
            
            base_emotions = [
                (EmotionType.NEUTRAL, 10 + random.randint(-3, 3)),
                (EmotionType.CALM, 5 + random.randint(-2, 2)),
            ]
            
            if random.random() > 0.3:
                base_emotions.append((EmotionType.HAPPY, random.randint(3, 8)))
            
            if random.random() > 0.7:
                base_emotions.append((EmotionType.SAD, random.randint(1, 4)))
            
            if random.random() > 0.8:
                base_emotions.append((EmotionType.ANXIOUS, random.randint(1, 3)))
            
            for emo, count in base_emotions:
                emotion_counts[emo] = count
            
            dominant = max(emotion_counts.keys(), key=lambda k: emotion_counts[k])
            
            peak_emotions = []
            for emo, count in emotion_counts.items():
                if count > 5:
                    peak_emotions.append((emo, count / 15.0))
            
            summary = DailyEmotionSummary(
                date=date,
                emotion_counts=emotion_counts,
                dominant_emotion=dominant,
                average_intensity=0.4 + random.random() * 0.4,
                peak_emotions=peak_emotions,
                conversation_count=random.randint(3, 12)
            )
            
            daily_summaries.append(summary)
        
        return daily_summaries
