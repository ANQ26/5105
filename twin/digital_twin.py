from typing import Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import logging
import json
import asyncio

from models.schemas import EmotionType, TwinStateResponse

logger = logging.getLogger(__name__)


@dataclass
class TwinState:
    state_id: str
    name: str
    emotion: EmotionType
    expression: str
    movement: str
    light_color: str
    sound_pattern: str
    duration: float = 2.0
    priority: int = 0


@dataclass
class TwinAction:
    action_type: str
    parameters: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)


class DigitalTwinController:
    EMOTION_TO_STATE: Dict[str, str] = {
        "happy": "happy",
        "excited": "excited",
        "calm": "calm",
        "neutral": "neutral",
        "sad": "comfort",
        "angry": "soothing",
        "fearful": "reassuring",
        "anxious": "calming",
        "surprised": "curious",
        "disgusted": "concerned"
    }
    
    PREDEFINED_STATES: Dict[str, TwinState] = {}
    
    def __init__(self):
        self.current_state: Optional[TwinState] = None
        self.state_history: List[TwinState] = []
        self.action_callbacks: Dict[str, Callable] = {}
        self._initialize_states()
        self._max_history = 50
    
    def _initialize_states(self) -> None:
        self.PREDEFINED_STATES = {
            "neutral": TwinState(
                state_id="neutral",
                name="待机状态",
                emotion=EmotionType.NEUTRAL,
                expression="平静",
                movement="缓慢呼吸",
                light_color="#808080",
                sound_pattern="柔和背景音",
                duration=3.0,
                priority=0
            ),
            "happy": TwinState(
                state_id="happy",
                name="快乐状态",
                emotion=EmotionType.HAPPY,
                expression="微笑",
                movement="轻快摇摆",
                light_color="#FFD700",
                sound_pattern="欢快旋律",
                duration=2.0,
                priority=2
            ),
            "excited": TwinState(
                state_id="excited",
                name="兴奋状态",
                emotion=EmotionType.EXCITED,
                expression="大笑",
                movement="跳跃旋转",
                light_color="#FF69B4",
                sound_pattern="活力节奏",
                duration=1.5,
                priority=3
            ),
            "calm": TwinState(
                state_id="calm",
                name="平静状态",
                emotion=EmotionType.CALM,
                expression="安详",
                movement="轻柔起伏",
                light_color="#87CEEB",
                sound_pattern="舒缓音乐",
                duration=4.0,
                priority=1
            ),
            "comfort": TwinState(
                state_id="comfort",
                name="安慰状态",
                emotion=EmotionType.SAD,
                expression="关怀",
                movement="温柔靠近",
                light_color="#E6E6FA",
                sound_pattern="安慰语调",
                duration=5.0,
                priority=4
            ),
            "soothing": TwinState(
                state_id="soothing",
                name="安抚状态",
                emotion=EmotionType.ANGRY,
                expression="理解",
                movement="稳定平缓",
                light_color="#98FB98",
                sound_pattern="平静话语",
                duration=4.0,
                priority=4
            ),
            "reassuring": TwinState(
                state_id="reassuring",
                name="安心状态",
                emotion=EmotionType.FEARFUL,
                expression="保护",
                movement="缓慢接近",
                light_color="#F0E68C",
                sound_pattern="安心声音",
                duration=6.0,
                priority=5
            ),
            "calming": TwinState(
                state_id="calming",
                name="舒缓状态",
                emotion=EmotionType.ANXIOUS,
                expression="耐心",
                movement="呼吸同步",
                light_color="#B0C4DE",
                sound_pattern="呼吸引导",
                duration=8.0,
                priority=5
            ),
            "curious": TwinState(
                state_id="curious",
                name="好奇状态",
                emotion=EmotionType.SURPRISED,
                expression="惊讶",
                movement="前倾探究",
                light_color="#FFA07A",
                sound_pattern="好奇疑问",
                duration=2.0,
                priority=2
            ),
            "concerned": TwinState(
                state_id="concerned",
                name="关注状态",
                emotion=EmotionType.DISGUSTED,
                expression="关切",
                movement="轻微后退",
                light_color="#DEB887",
                sound_pattern="关心询问",
                duration=3.0,
                priority=3
            ),
            "thinking": TwinState(
                state_id="thinking",
                name="思考状态",
                emotion=EmotionType.NEUTRAL,
                expression="沉思",
                movement="轻微点头",
                light_color="#9370DB",
                sound_pattern="思考提示音",
                duration=3.0,
                priority=1
            )
        }
        logger.info("数字孪生状态初始化完成")
    
    def register_callback(self, action_type: str, callback: Callable) -> None:
        self.action_callbacks[action_type] = callback
        logger.info(f"注册回调: {action_type}")
    
    def _trigger_callback(self, action: TwinAction) -> None:
        if action.action_type in self.action_callbacks:
            try:
                self.action_callbacks[action.action_type](action.parameters)
            except Exception as e:
                logger.error(f"执行回调 {action.action_type} 失败: {e}")
    
    def update_state_by_emotion(
        self,
        emotion: EmotionType,
        intensity: float = 0.5,
        context: Optional[str] = None
    ) -> TwinStateResponse:
        emotion_key = emotion.value
        state_key = self.EMOTION_TO_STATE.get(emotion_key, "neutral")
        
        if context and "thinking" in context:
            state_key = "thinking"
        
        base_state = self.PREDEFINED_STATES.get(state_key, self.PREDEFINED_STATES["neutral"])
        
        adjusted_state = self._adjust_state_by_intensity(base_state, intensity)
        
        self.current_state = adjusted_state
        self.state_history.append(adjusted_state)
        
        if len(self.state_history) > self._max_history:
            self.state_history = self.state_history[-self._max_history:]
        
        action = TwinAction(
            action_type="state_change",
            parameters={
                "state": adjusted_state.state_id,
                "emotion": adjusted_state.emotion.value,
                "expression": adjusted_state.expression,
                "movement": adjusted_state.movement,
                "light_color": adjusted_state.light_color,
                "sound_pattern": adjusted_state.sound_pattern,
                "intensity": intensity
            }
        )
        self._trigger_callback(action)
        
        logger.info(f"数字孪生状态更新: {adjusted_state.state_id} (强度: {intensity})")
        
        return TwinStateResponse(
            state=adjusted_state.state_id,
            emotion=adjusted_state.emotion,
            expression=adjusted_state.expression,
            movement=adjusted_state.movement,
            light_color=adjusted_state.light_color,
            sound_pattern=adjusted_state.sound_pattern
        )
    
    def _adjust_state_by_intensity(
        self,
        base_state: TwinState,
        intensity: float
    ) -> TwinState:
        adjusted = TwinState(
            state_id=base_state.state_id,
            name=base_state.name,
            emotion=base_state.emotion,
            expression=base_state.expression,
            movement=base_state.movement,
            light_color=base_state.light_color,
            sound_pattern=base_state.sound_pattern,
            duration=base_state.duration,
            priority=base_state.priority
        )
        
        if intensity > 0.8:
            adjusted.movement = f"强烈{adjusted.movement}"
            adjusted.duration = adjusted.duration * 1.5
        elif intensity < 0.3:
            adjusted.movement = f"轻微{adjusted.movement}"
            adjusted.duration = adjusted.duration * 0.7
        
        return adjusted
    
    def perform_action(
        self,
        action_type: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> bool:
        action_map = {
            "wave": self._action_wave,
            "nod": self._action_nod,
            "shake": self._action_shake,
            "blink": self._action_blink,
            "pulse": self._action_pulse,
            "breath": self._action_breath
        }
        
        if action_type in action_map:
            action_map[action_type](parameters or {})
            return True
        
        logger.warning(f"未知动作类型: {action_type}")
        return False
    
    def _action_wave(self, params: Dict[str, Any]) -> None:
        action = TwinAction(
            action_type="wave",
            parameters={
                "speed": params.get("speed", "normal"),
                "direction": params.get("direction", "right"),
                "count": params.get("count", 2)
            }
        )
        self._trigger_callback(action)
        logger.info("执行挥手动作")
    
    def _action_nod(self, params: Dict[str, Any]) -> None:
        action = TwinAction(
            action_type="nod",
            parameters={
                "speed": params.get("speed", "normal"),
                "depth": params.get("depth", "medium"),
                "count": params.get("count", 1)
            }
        )
        self._trigger_callback(action)
        logger.info("执行点头动作")
    
    def _action_shake(self, params: Dict[str, Any]) -> None:
        action = TwinAction(
            action_type="shake",
            parameters={
                "speed": params.get("speed", "normal"),
                "range": params.get("range", "medium"),
                "count": params.get("count", 2)
            }
        )
        self._trigger_callback(action)
        logger.info("执行摇头动作")
    
    def _action_blink(self, params: Dict[str, Any]) -> None:
        action = TwinAction(
            action_type="blink",
            parameters={
                "speed": params.get("speed", "normal"),
                "count": params.get("count", 1)
            }
        )
        self._trigger_callback(action)
    
    def _action_pulse(self, params: Dict[str, Any]) -> None:
        action = TwinAction(
            action_type="pulse",
            parameters={
                "color": params.get("color", "#FFD700"),
                "intensity": params.get("intensity", 0.5),
                "duration": params.get("duration", 1.0)
            }
        )
        self._trigger_callback(action)
        logger.info("执行脉冲灯光")
    
    def _action_breath(self, params: Dict[str, Any]) -> None:
        action = TwinAction(
            action_type="breath",
            parameters={
                "color": params.get("color", "#87CEEB"),
                "speed": params.get("speed", 4),
                "cycles": params.get("cycles", 3)
            }
        )
        self._trigger_callback(action)
        logger.info("执行呼吸效果")
    
    def get_current_state(self) -> Optional[TwinStateResponse]:
        if not self.current_state:
            return None
        
        return TwinStateResponse(
            state=self.current_state.state_id,
            emotion=self.current_state.emotion,
            expression=self.current_state.expression,
            movement=self.current_state.movement,
            light_color=self.current_state.light_color,
            sound_pattern=self.current_state.sound_pattern
        )
    
    def get_recent_history(self, count: int = 10) -> List[Dict[str, Any]]:
        recent = self.state_history[-count:] if len(self.state_history) >= count else self.state_history
        
        return [
            {
                "state_id": s.state_id,
                "emotion": s.emotion.value,
                "timestamp": s.__dict__.get('timestamp', datetime.now()),
                "expression": s.expression
            }
            for s in recent
        ]
    
    def reset_to_neutral(self) -> TwinStateResponse:
        neutral_state = self.PREDEFINED_STATES["neutral"]
        self.current_state = neutral_state
        
        action = TwinAction(
            action_type="reset",
            parameters={"state": "neutral"}
        )
        self._trigger_callback(action)
        
        logger.info("数字孪生重置到中性状态")
        
        return TwinStateResponse(
            state=neutral_state.state_id,
            emotion=neutral_state.emotion,
            expression=neutral_state.expression,
            movement=neutral_state.movement,
            light_color=neutral_state.light_color,
            sound_pattern=neutral_state.sound_pattern
        )
    
    async def async_state_transition(
        self,
        target_state: str,
        duration: float = 1.0
    ) -> bool:
        if target_state not in self.PREDEFINED_STATES:
            logger.error(f"目标状态不存在: {target_state}")
            return False
        
        action = TwinAction(
            action_type="transition",
            parameters={
                "from_state": self.current_state.state_id if self.current_state else "neutral",
                "to_state": target_state,
                "duration": duration
            }
        )
        self._trigger_callback(action)
        
        await asyncio.sleep(duration)
        
        self.current_state = self.PREDEFINED_STATES[target_state]
        self.state_history.append(self.current_state)
        
        logger.info(f"状态过渡完成: -> {target_state}")
        return True
    
    def get_state_info(self, state_id: str) -> Optional[Dict[str, Any]]:
        if state_id not in self.PREDEFINED_STATES:
            return None
        
        state = self.PREDEFINED_STATES[state_id]
        return {
            "state_id": state.state_id,
            "name": state.name,
            "emotion": state.emotion.value,
            "expression": state.expression,
            "movement": state.movement,
            "light_color": state.light_color,
            "sound_pattern": state.sound_pattern,
            "duration": state.duration,
            "priority": state.priority
        }
    
    def list_all_states(self) -> List[Dict[str, Any]]:
        return [self.get_state_info(sid) for sid in self.PREDEFINED_STATES.keys()]
