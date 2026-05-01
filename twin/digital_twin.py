from typing import Dict, Any, Optional, Callable, List
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
import logging
import json
import asyncio
import re
import copy

from models.schemas import EmotionType, TwinStateResponse

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    """参数校验错误"""
    pass


class ConfigurationError(Exception):
    """配置错误"""
    pass


class ConcurrencyError(Exception):
    """并发错误"""
    pass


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
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["emotion"] = self.emotion.value
        result["timestamp"] = self.timestamp.isoformat()
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TwinState":
        try:
            emotion = EmotionType(data["emotion"])
        except (KeyError, ValueError) as e:
            logger.warning(f"无效的情绪类型: {data.get('emotion')}, 使用默认值 neutral")
            emotion = EmotionType.NEUTRAL
        
        try:
            timestamp = datetime.fromisoformat(data["timestamp"])
        except (KeyError, ValueError):
            timestamp = datetime.now()
        
        return cls(
            state_id=data.get("state_id", "unknown"),
            name=data.get("name", "未知状态"),
            emotion=emotion,
            expression=data.get("expression", ""),
            movement=data.get("movement", ""),
            light_color=data.get("light_color", "#808080"),
            sound_pattern=data.get("sound_pattern", ""),
            duration=float(data.get("duration", 2.0)),
            priority=int(data.get("priority", 0)),
            timestamp=timestamp
        )


@dataclass
class TwinAction:
    action_type: str
    parameters: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "parameters": self.parameters,
            "timestamp": self.timestamp.isoformat()
        }


class InputValidator:
    """输入参数校验器"""
    
    def __init__(self, config: Dict[str, Any]):
        self._config = config
        self._validation_rules = config.get("validation_rules", {})
    
    def validate_intensity(self, intensity: Any, param_name: str = "intensity") -> float:
        try:
            intensity = float(intensity)
        except (TypeError, ValueError):
            logger.warning(f"参数 {param_name} 类型错误: {type(intensity)}, 使用默认值")
            return self._get_default("intensity_range")
        
        rules = self._validation_rules.get("intensity_range", {})
        min_val = rules.get("min", 0.0)
        max_val = rules.get("max", 1.0)
        
        if intensity < min_val:
            logger.warning(f"参数 {param_name} = {intensity} 低于最小值 {min_val}, 已裁剪")
            return min_val
        if intensity > max_val:
            logger.warning(f"参数 {param_name} = {intensity} 高于最大值 {max_val}, 已裁剪")
            return max_val
        
        return intensity
    
    def validate_duration(self, duration: Any, param_name: str = "duration") -> float:
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            logger.warning(f"参数 {param_name} 类型错误: {type(duration)}, 使用默认值")
            return self._get_default("duration_range")
        
        rules = self._validation_rules.get("duration_range", {})
        min_val = rules.get("min", 0.1)
        max_val = rules.get("max", 60.0)
        
        if duration < min_val:
            logger.warning(f"参数 {param_name} = {duration} 低于最小值 {min_val}, 已裁剪")
            return min_val
        if duration > max_val:
            logger.warning(f"参数 {param_name} = {duration} 高于最大值 {max_val}, 已裁剪")
            return max_val
        
        return duration
    
    def validate_priority(self, priority: Any, param_name: str = "priority") -> int:
        try:
            priority = int(priority)
        except (TypeError, ValueError):
            logger.warning(f"参数 {param_name} 类型错误: {type(priority)}, 使用默认值")
            return self._get_default("priority_range")
        
        rules = self._validation_rules.get("priority_range", {})
        min_val = rules.get("min", 0)
        max_val = rules.get("max", 10)
        
        if priority < min_val:
            logger.warning(f"参数 {param_name} = {priority} 低于最小值 {min_val}, 已裁剪")
            return min_val
        if priority > max_val:
            logger.warning(f"参数 {param_name} = {priority} 高于最大值 {max_val}, 已裁剪")
            return max_val
        
        return priority
    
    def validate_color(self, color: Any, param_name: str = "color") -> str:
        if not isinstance(color, str):
            logger.warning(f"参数 {param_name} 类型错误: {type(color)}, 使用默认值 #808080")
            return "#808080"
        
        pattern = self._validation_rules.get("color_pattern", r"^#([A-Fa-f0-9]{6}|[A-Fa-f0-9]{3})$")
        if not re.match(pattern, color):
            logger.warning(f"参数 {param_name} = {color} 格式错误, 使用默认值 #808080")
            return "#808080"
        
        return color
    
    def validate_state_id(self, state_id: Any, valid_states: List[str], param_name: str = "state_id") -> str:
        if not isinstance(state_id, str):
            logger.warning(f"参数 {param_name} 类型错误: {type(state_id)}, 使用默认值 neutral")
            return "neutral"
        
        pattern = self._validation_rules.get("state_id_pattern", r"^[a-z_]+$")
        if not re.match(pattern, state_id):
            logger.warning(f"参数 {param_name} = {state_id} 格式错误, 使用默认值 neutral")
            return "neutral"
        
        if state_id not in valid_states:
            logger.warning(f"参数 {param_name} = {state_id} 不是有效状态, 使用默认值 neutral")
            return "neutral"
        
        return state_id
    
    def validate_action_params(
        self,
        action_type: str,
        params: Optional[Dict[str, Any]],
        action_definitions: Dict[str, Any]
    ) -> Dict[str, Any]:
        if action_type not in action_definitions:
            logger.warning(f"未知动作类型: {action_type}")
            return {}
        
        definition = action_definitions[action_type]
        default_params = definition.get("default_params", {})
        valid_values = definition.get("valid_values", {})
        valid_ranges = definition.get("valid_ranges", {})
        
        result = copy.deepcopy(default_params)
        
        if params is None:
            return result
        
        for key, value in params.items():
            if key not in default_params:
                logger.warning(f"动作 {action_type} 不支持参数: {key}, 忽略")
                continue
            
            if key in valid_values:
                allowed = valid_values[key]
                if value not in allowed:
                    logger.warning(f"参数 {key} = {value} 不是允许值 {allowed}, 使用默认值")
                    continue
            
            if key in valid_ranges:
                min_val, max_val = valid_ranges[key]
                try:
                    num_value = float(value)
                    if num_value < min_val or num_value > max_val:
                        logger.warning(f"参数 {key} = {value} 超出范围 [{min_val}, {max_val}]")
                        continue
                except (TypeError, ValueError):
                    logger.warning(f"参数 {key} = {value} 类型错误")
                    continue
            
            result[key] = value
        
        return result
    
    def _get_default(self, rule_name: str) -> Any:
        rules = self._validation_rules.get(rule_name, {})
        return rules.get("default", 0.5 if "intensity" in rule_name else 0)


class LightweightStorage:
    """轻量级JSON文件存储"""
    
    def __init__(self, config: Dict[str, Any], base_path: Optional[Path] = None):
        self._config = config.get("storage", {})
        self._base_path = base_path or Path(__file__).parent
        self._history_file = self._base_path / self._config.get("history_file", "twin_history.json")
        self._max_items = self._config.get("max_history_items", 1000)
        self._auto_save_interval = self._config.get("auto_save_interval", 10)
        self._unsaved_count = 0
        self._lock = asyncio.Lock()
    
    async def load_history(self) -> List[TwinState]:
        try:
            if not self._history_file.exists():
                logger.info(f"历史文件不存在: {self._history_file}, 从空历史开始")
                return []
            
            async with self._lock:
                with open(self._history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            
            history = []
            for item in data:
                try:
                    state = TwinState.from_dict(item)
                    history.append(state)
                except Exception as e:
                    logger.warning(f"跳过无效历史记录: {e}")
            
            logger.info(f"成功加载 {len(history)} 条历史记录")
            return history
        except Exception as e:
            logger.error(f"加载历史记录失败: {e}")
            return []
    
    async def save_history(self, history: List[TwinState], force: bool = False) -> bool:
        self._unsaved_count += 1
        
        if not force and self._unsaved_count < self._auto_save_interval:
            return False
        
        try:
            if len(history) > self._max_items:
                history = history[-self._max_items:]
            
            async with self._lock:
                self._history_file.parent.mkdir(parents=True, exist_ok=True)
                
                data = [state.to_dict() for state in history]
                
                with open(self._history_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            
            self._unsaved_count = 0
            logger.debug(f"保存 {len(history)} 条历史记录到 {self._history_file}")
            return True
        except Exception as e:
            logger.error(f"保存历史记录失败: {e}")
            return False
    
    async def compact_history(self, history: List[TwinState]) -> List[TwinState]:
        if not self._config.get("compact_on_startup", True):
            return history
        
        if len(history) <= self._max_items:
            return history
        
        compacted = history[-self._max_items:]
        logger.info(f"压缩历史记录: {len(history)} -> {len(compacted)}")
        
        await self.save_history(compacted, force=True)
        
        return compacted
    
    async def clear_history(self) -> bool:
        try:
            async with self._lock:
                if self._history_file.exists():
                    self._history_file.unlink()
            logger.info("历史记录已清除")
            return True
        except Exception as e:
            logger.error(f"清除历史记录失败: {e}")
            return False


class DigitalTwinController:
    """数字孪生控制器 - 增强版"""
    
    def __init__(
        self,
        config_path: Optional[Path] = None,
        base_path: Optional[Path] = None
    ):
        self._base_path = base_path or Path(__file__).parent
        self._config_path = config_path or self._base_path / "twin_config.json"
        
        self._config: Dict[str, Any] = {}
        self._emotion_to_state: Dict[str, str] = {}
        self._predefined_states: Dict[str, TwinState] = {}
        self._action_definitions: Dict[str, Any] = {}
        
        self._current_state: Optional[TwinState] = None
        self._state_history: List[TwinState] = []
        self._action_callbacks: Dict[str, Callable] = {}
        
        self._validator: Optional[InputValidator] = None
        self._storage: Optional[LightweightStorage] = None
        
        self._async_lock: Optional[asyncio.Lock] = None
        self._initialized = False
        self._lock_timeout: float = 5.0
        
        try:
            self._initialize()
            logger.info("数字孪生控制器初始化成功")
        except Exception as e:
            logger.error(f"数字孪生控制器初始化失败: {e}")
            raise ConfigurationError(f"初始化失败: {e}")
    
    def _initialize(self) -> None:
        self._load_configuration()
        
        self._validator = InputValidator(self._config)
        
        self._storage = LightweightStorage(self._config, self._base_path)
        
        self._async_lock = asyncio.Lock()
        
        concurrency_config = self._config.get("concurrency", {})
        self._lock_timeout = concurrency_config.get("lock_timeout", 5.0)
        
        self._initialized = True
    
    def _load_configuration(self) -> None:
        try:
            if not self._config_path.exists():
                logger.warning(f"配置文件不存在: {self._config_path}, 使用默认配置")
                self._config = self._get_default_config()
            else:
                with open(self._config_path, "r", encoding="utf-8") as f:
                    self._config = json.load(f)
                logger.info(f"配置文件加载成功: {self._config_path}")
            
            self._emotion_to_state = self._config.get("emotion_to_state_mapping", {})
            
            predefined_list = self._config.get("predefined_states", [])
            for state_data in predefined_list:
                try:
                    state = self._create_state_from_config(state_data)
                    self._predefined_states[state.state_id] = state
                except Exception as e:
                    logger.warning(f"跳过无效状态配置: {e}")
            
            if "neutral" not in self._predefined_states:
                logger.warning("缺少默认状态 'neutral', 创建默认状态")
                self._predefined_states["neutral"] = TwinState(
                    state_id="neutral",
                    name="默认状态",
                    emotion=EmotionType.NEUTRAL,
                    expression="平静",
                    movement="静止",
                    light_color="#808080",
                    sound_pattern="",
                    duration=2.0,
                    priority=0
                )
            
            self._action_definitions = self._config.get("action_definitions", {})
            
            logger.info(f"配置加载完成: {len(self._predefined_states)} 个预设状态, {len(self._action_definitions)} 个动作定义")
            
        except Exception as e:
            logger.error(f"加载配置失败: {e}")
            raise ConfigurationError(f"加载配置失败: {e}")
    
    def _get_default_config(self) -> Dict[str, Any]:
        return {
            "version": "1.0.0",
            "emotion_to_state_mapping": {
                "happy": "happy",
                "neutral": "neutral",
                "sad": "comfort"
            },
            "predefined_states": [
                {
                    "state_id": "neutral",
                    "name": "默认状态",
                    "emotion": "neutral",
                    "expression": "平静",
                    "movement": "静止",
                    "light_color": "#808080",
                    "sound_pattern": "",
                    "duration": 2.0,
                    "priority": 0
                }
            ],
            "action_definitions": {},
            "validation_rules": {
                "intensity_range": {"min": 0.0, "max": 1.0, "default": 0.5},
                "duration_range": {"min": 0.1, "max": 60.0, "default": 2.0},
                "priority_range": {"min": 0, "max": 10, "default": 0},
                "color_pattern": "^#([A-Fa-f0-9]{6}|[A-Fa-f0-9]{3})$",
                "state_id_pattern": "^[a-z_]+$"
            },
            "storage": {
                "history_file": "twin_history.json",
                "max_history_items": 1000,
                "auto_save_interval": 10,
                "compact_on_startup": True
            },
            "concurrency": {
                "lock_timeout": 5.0
            },
            "logging": {
                "log_state_changes": True,
                "log_actions": True,
                "log_errors": True
            }
        }
    
    def _create_state_from_config(self, data: Dict[str, Any]) -> TwinState:
        try:
            emotion_str = data.get("emotion", "neutral")
            emotion = EmotionType(emotion_str)
        except ValueError:
            logger.warning(f"无效情绪类型: {emotion_str}, 使用 neutral")
            emotion = EmotionType.NEUTRAL
        
        return TwinState(
            state_id=data["state_id"],
            name=data.get("name", data["state_id"]),
            emotion=emotion,
            expression=data.get("expression", ""),
            movement=data.get("movement", ""),
            light_color=data.get("light_color", "#808080"),
            sound_pattern=data.get("sound_pattern", ""),
            duration=float(data.get("duration", 2.0)),
            priority=int(data.get("priority", 0))
        )
    
    def _check_priority(self, new_priority: int, current_priority: int) -> bool:
        if new_priority > current_priority:
            return True
        if new_priority == current_priority:
            return True
        return False
    
    def register_callback(self, action_type: str, callback: Callable) -> None:
        try:
            if not callable(callback):
                raise ValueError(f"回调必须是可调用对象, 收到: {type(callback)}")
            
            self._action_callbacks[action_type] = callback
            logger.info(f"注册回调: {action_type}")
        except Exception as e:
            logger.error(f"注册回调失败: {e}")
            raise ValidationError(f"注册回调失败: {e}")
    
    def _trigger_callback(self, action: TwinAction) -> None:
        if action.action_type not in self._action_callbacks:
            return
        
        try:
            callback = self._action_callbacks[action.action_type]
            callback(action.parameters)
            logger.debug(f"触发回调: {action.action_type}")
        except Exception as e:
            logger.error(f"执行回调 {action.action_type} 失败: {e}")
            
            log_config = self._config.get("logging", {})
            if log_config.get("log_errors", True):
                import traceback
                logger.error(traceback.format_exc())
    
    def _execute_generic_action(
        self,
        action_type: str,
        params: Optional[Dict[str, Any]]
    ) -> bool:
        try:
            if self._validator is None:
                logger.error("校验器未初始化")
                return False
            
            validated_params = self._validator.validate_action_params(
                action_type, params, self._action_definitions
            )
            
            action = TwinAction(
                action_type=action_type,
                parameters=validated_params
            )
            
            self._trigger_callback(action)
            
            log_config = self._config.get("logging", {})
            if log_config.get("log_actions", True):
                logger.info(f"执行动作: {action_type}, 参数: {validated_params}")
            
            return True
        except Exception as e:
            logger.error(f"执行动作 {action_type} 失败: {e}")
            return False
    
    def update_state_by_emotion(
        self,
        emotion: EmotionType,
        intensity: float = 0.5,
        context: Optional[str] = None
    ) -> TwinStateResponse:
        try:
            if self._validator is None:
                raise RuntimeError("校验器未初始化")
            
            intensity = self._validator.validate_intensity(intensity, "intensity")
            
            emotion_key = emotion.value
            state_key = self._emotion_to_state.get(emotion_key, "neutral")
            
            if context and "thinking" in context:
                state_key = "thinking"
                logger.debug(f"上下文包含 'thinking', 切换到思考状态")
            
            valid_state_ids = list(self._predefined_states.keys())
            state_key = self._validator.validate_state_id(
                state_key, valid_state_ids, "state_id"
            )
            
            base_state = self._predefined_states.get(state_key)
            if base_state is None:
                logger.warning(f"状态 {state_key} 不存在, 使用 neutral")
                base_state = self._predefined_states["neutral"]
            
            if self._current_state is not None:
                if not self._check_priority(base_state.priority, self._current_state.priority):
                    logger.info(
                        f"跳过状态更新: 新状态 {state_key} (优先级 {base_state.priority}) "
                        f"不高于当前状态 {self._current_state.state_id} (优先级 {self._current_state.priority})"
                    )
                    return self._current_state_to_response()
            
            adjusted_state = self._adjust_state_by_intensity(base_state, intensity)
            
            adjusted_state.timestamp = datetime.now()
            
            self._current_state = adjusted_state
            self._state_history.append(adjusted_state)
            
            action = TwinAction(
                action_type="state_change",
                parameters={
                    "state": adjusted_state.state_id,
                    "emotion": adjusted_state.emotion.value,
                    "expression": adjusted_state.expression,
                    "movement": adjusted_state.movement,
                    "light_color": adjusted_state.light_color,
                    "sound_pattern": adjusted_state.sound_pattern,
                    "intensity": intensity,
                    "priority": adjusted_state.priority
                }
            )
            self._trigger_callback(action)
            
            log_config = self._config.get("logging", {})
            if log_config.get("log_state_changes", True):
                logger.info(
                    f"状态更新: {adjusted_state.state_id} "
                    f"(情绪: {adjusted_state.emotion.value}, 强度: {intensity:.2f}, 优先级: {adjusted_state.priority})"
                )
            
            return self._current_state_to_response()
            
        except Exception as e:
            logger.error(f"更新状态失败: {e}")
            if self._current_state is not None:
                return self._current_state_to_response()
            
            neutral = self._predefined_states.get("neutral")
            if neutral:
                return TwinStateResponse(
                    state=neutral.state_id,
                    emotion=neutral.emotion,
                    expression=neutral.expression,
                    movement=neutral.movement,
                    light_color=neutral.light_color,
                    sound_pattern=neutral.sound_pattern
                )
            
            raise RuntimeError(f"更新状态失败且无默认状态可用: {e}")
    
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
            priority=base_state.priority,
            timestamp=base_state.timestamp
        )
        
        if intensity > 0.8:
            adjusted.movement = f"强烈{adjusted.movement}"
            adjusted.duration = adjusted.duration * 1.5
        elif intensity < 0.3:
            adjusted.movement = f"轻微{adjusted.movement}"
            adjusted.duration = adjusted.duration * 0.7
        
        return adjusted
    
    def _current_state_to_response(self) -> TwinStateResponse:
        if self._current_state is None:
            neutral = self._predefined_states.get("neutral")
            if neutral:
                return TwinStateResponse(
                    state=neutral.state_id,
                    emotion=neutral.emotion,
                    expression=neutral.expression,
                    movement=neutral.movement,
                    light_color=neutral.light_color,
                    sound_pattern=neutral.sound_pattern
                )
            raise RuntimeError("无当前状态且无默认状态")
        
        return TwinStateResponse(
            state=self._current_state.state_id,
            emotion=self._current_state.emotion,
            expression=self._current_state.expression,
            movement=self._current_state.movement,
            light_color=self._current_state.light_color,
            sound_pattern=self._current_state.sound_pattern
        )
    
    def perform_action(
        self,
        action_type: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> bool:
        try:
            valid_action_types = list(self._action_definitions.keys())
            if not valid_action_types:
                valid_action_types = ["wave", "nod", "shake", "blink", "pulse", "breath"]
            
            if action_type not in valid_action_types:
                logger.warning(f"未知动作类型: {action_type}, 有效类型: {valid_action_types}")
                return False
            
            return self._execute_generic_action(action_type, parameters)
            
        except Exception as e:
            logger.error(f"执行动作失败: {e}")
            return False
    
    def get_current_state(self) -> Optional[TwinStateResponse]:
        try:
            if self._current_state is None:
                return None
            return self._current_state_to_response()
        except Exception as e:
            logger.error(f"获取当前状态失败: {e}")
            return None
    
    def get_recent_history(self, count: int = 10) -> List[Dict[str, Any]]:
        try:
            if not self._state_history:
                return []
            
            count = max(1, min(count, len(self._state_history)))
            recent = self._state_history[-count:]
            
            return [
                {
                    "state_id": s.state_id,
                    "emotion": s.emotion.value,
                    "timestamp": s.timestamp.isoformat(),
                    "expression": s.expression,
                    "priority": s.priority
                }
                for s in recent
            ]
        except Exception as e:
            logger.error(f"获取历史记录失败: {e}")
            return []
    
    def reset_to_neutral(self) -> TwinStateResponse:
        try:
            neutral_state = self._predefined_states.get("neutral")
            if neutral_state is None:
                raise RuntimeError("缺少默认状态 'neutral'")
            
            self._current_state = neutral_state
            
            action = TwinAction(
                action_type="reset",
                parameters={"state": "neutral"}
            )
            self._trigger_callback(action)
            
            logger.info("数字孪生重置到中性状态")
            
            return self._current_state_to_response()
            
        except Exception as e:
            logger.error(f"重置状态失败: {e}")
            raise RuntimeError(f"重置状态失败: {e}")
    
    async def async_load_history(self) -> bool:
        try:
            if self._storage is None:
                logger.warning("存储未初始化")
                return False
            
            history = await self._storage.load_history()
            
            history = await self._storage.compact_history(history)
            
            self._state_history = history
            if history:
                self._current_state = history[-1]
            
            logger.info(f"异步加载历史记录完成: {len(history)} 条")
            return True
            
        except Exception as e:
            logger.error(f"异步加载历史记录失败: {e}")
            return False
    
    async def async_save_history(self, force: bool = False) -> bool:
        try:
            if self._storage is None:
                logger.warning("存储未初始化")
                return False
            
            return await self._storage.save_history(self._state_history, force)
            
        except Exception as e:
            logger.error(f"异步保存历史记录失败: {e}")
            return False
    
    async def async_state_transition(
        self,
        target_state: str,
        duration: float = 1.0
    ) -> bool:
        if self._async_lock is None:
            logger.error("异步锁未初始化")
            return False
        
        try:
            acquired = await asyncio.wait_for(
                self._async_lock.acquire(),
                timeout=self._lock_timeout
            )
            if not acquired:
                raise ConcurrencyError(f"获取锁超时 ({self._lock_timeout}秒)")
        except asyncio.TimeoutError:
            logger.error(f"获取锁超时 ({self._lock_timeout}秒), 可能存在并发冲突")
            return False
        
        try:
            if self._validator is None:
                logger.error("校验器未初始化")
                return False
            
            valid_state_ids = list(self._predefined_states.keys())
            target_state = self._validator.validate_state_id(
                target_state, valid_state_ids, "target_state"
            )
            
            duration = self._validator.validate_duration(duration, "duration")
            
            if target_state not in self._predefined_states:
                logger.error(f"目标状态不存在: {target_state}")
                return False
            
            target = self._predefined_states[target_state]
            
            if self._current_state is not None:
                if not self._check_priority(target.priority, self._current_state.priority):
                    logger.info(
                        f"跳过状态过渡: 目标状态 {target_state} (优先级 {target.priority}) "
                        f"不高于当前状态 {self._current_state.state_id} (优先级 {self._current_state.priority})"
                    )
                    return False
            
            current_state_id = self._current_state.state_id if self._current_state else "neutral"
            
            action = TwinAction(
                action_type="transition",
                parameters={
                    "from_state": current_state_id,
                    "to_state": target_state,
                    "duration": duration
                }
            )
            self._trigger_callback(action)
            
            logger.info(f"开始状态过渡: {current_state_id} -> {target_state}, 持续时间: {duration}秒")
            
            await asyncio.sleep(duration)
            
            self._current_state = target
            self._current_state.timestamp = datetime.now()
            self._state_history.append(self._current_state)
            
            logger.info(f"状态过渡完成: -> {target_state}")
            
            return True
            
        except Exception as e:
            logger.error(f"异步状态过渡失败: {e}")
            return False
        finally:
            self._async_lock.release()
    
    async def async_clear_history(self) -> bool:
        try:
            if self._storage is None:
                logger.warning("存储未初始化")
                return False
            
            success = await self._storage.clear_history()
            if success:
                self._state_history = []
                logger.info("历史记录已清除")
            
            return success
            
        except Exception as e:
            logger.error(f"清除历史记录失败: {e}")
            return False
    
    def get_state_info(self, state_id: str) -> Optional[Dict[str, Any]]:
        try:
            if state_id not in self._predefined_states:
                logger.warning(f"状态不存在: {state_id}")
                return None
            
            state = self._predefined_states[state_id]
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
        except Exception as e:
            logger.error(f"获取状态信息失败: {e}")
            return None
    
    def list_all_states(self) -> List[Dict[str, Any]]:
        try:
            states = []
            for state_id in self._predefined_states:
                info = self.get_state_info(state_id)
                if info:
                    states.append(info)
            
            states.sort(key=lambda x: x.get("priority", 0), reverse=True)
            return states
        except Exception as e:
            logger.error(f"列出所有状态失败: {e}")
            return []
    
    def get_config(self) -> Dict[str, Any]:
        return copy.deepcopy(self._config)
    
    def is_initialized(self) -> bool:
        return self._initialized
