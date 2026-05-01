from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
import logging
import random
import re

from models.schemas import EmotionType, ChatMessage, ChatRequest, ChatResponse
from knowledge.psychology_knowledge import PsychologyKnowledgeBase

logger = logging.getLogger(__name__)


@dataclass
class DialogueContext:
    user_id: int = 1
    current_emotion: Optional[EmotionType] = None
    emotion_intensity: float = 0.5
    conversation_history: List[ChatMessage] = field(default_factory=list)
    last_interaction_time: Optional[datetime] = None
    topics_discussed: List[str] = field(default_factory=list)


class DialogueManager:
    EMOTION_RESPONSE_TEMPLATES: Dict[EmotionType, List[str]] = {
        EmotionType.HAPPY: [
            "我注意到你看起来很开心！能分享一下是什么让你这么开心吗？",
            "你的好心情感染到我了！今天有什么特别的事情发生吗？",
            "看到你开心的样子真让人愉快。保持这份好心情！"
        ],
        EmotionType.EXCITED: [
            "你看起来很兴奋！是什么让你这么激动？",
            "我能感受到你的热情！能告诉我更多吗？",
            "你的能量感太有感染力了！发生了什么好事？"
        ],
        EmotionType.SAD: [
            "我注意到你看起来有点难过。如果你愿意，可以和我说说。",
            "有时候感到悲伤是很正常的。需要一个倾听者吗？",
            "我在这里陪着你。想聊聊是什么让你感到难过吗？"
        ],
        EmotionType.ANGRY: [
            "我注意到你似乎有些生气。发生了什么事让你感到愤怒？",
            "愤怒是一种正常的情绪反应。如果你愿意，可以和我分享。",
            "看起来有什么事情让你很不满。能告诉我发生了什么吗？"
        ],
        EmotionType.FEARFUL: [
            "我注意到你看起来有些害怕。是什么让你感到不安？",
            "恐惧是一种自然的情绪。如果你愿意，可以和我聊聊。",
            "你看起来有点紧张。有什么我可以帮助你的吗？"
        ],
        EmotionType.ANXIOUS: [
            "我注意到你似乎有些焦虑。是什么让你感到担心？",
            "焦虑感很多人都会经历。愿意和我分享你的担忧吗？",
            "你看起来有点心神不宁。需要我陪你做几个深呼吸吗？"
        ],
        EmotionType.CALM: [
            "你看起来很平静。今天感觉怎么样？",
            "你的状态看起来很放松。想聊些什么？",
            "看到你这么平静真好。有什么想分享的吗？"
        ],
        EmotionType.NEUTRAL: [
            "你好！今天感觉怎么样？",
            "欢迎回来！有什么想聊的吗？",
            "很高兴见到你！今天过得如何？"
        ],
        EmotionType.SURPRISED: [
            "你看起来很惊讶！是什么让你这么吃惊？",
            "哇，你看起来很意外！发生了什么？",
            "你的表情告诉我有什么不寻常的事情。愿意分享吗？"
        ],
        EmotionType.DISGUSTED: [
            "你看起来有些不悦。是什么让你感到不舒服？",
            "似乎有什么事情让你很反感。能说说吗？",
            "你的表情告诉我有些不对劲。愿意告诉我吗？"
        ]
    }
    
    COMFORT_RESPONSES: Dict[str, List[str]] = {
        "sad": [
            "我理解你现在可能感到很难过。记住，这种感觉不会永远持续。",
            "悲伤是一种自然的情绪，允许自己感受它是很重要的。",
            "有时候哭泣是一种释放。你不需要总是坚强。"
        ],
        "anxious": [
            "试着做几个深呼吸：吸气4秒，屏住4秒，呼气4秒。",
            "很多人都会感到焦虑。你不是一个人。",
            "焦虑感通常会随着时间减轻。试着专注于当下。"
        ],
        "angry": [
            "愤怒是一种信号，也许是有些事情需要改变。",
            "在回应之前，试着给自己一点时间冷静下来。",
            "你的愤怒是有原因的。愿意和我一起探索吗？"
        ],
        "general": [
            "我在这里倾听你。你可以分享任何感受。",
            "你的感受是真实且重要的。",
            "有时候仅仅被理解就是一种安慰。"
        ]
    }
    
    QUESTION_PATTERNS = [
        r"我该怎么办",
        r"我应该",
        r"如何",
        r"怎么",
        r"为什么",
        r"什么是",
        r"你觉得",
        r"你认为",
        r"\?"
    ]
    
    def __init__(self, knowledge_base: Optional[PsychologyKnowledgeBase] = None):
        self.knowledge_base = knowledge_base or PsychologyKnowledgeBase()
        self.contexts: Dict[int, DialogueContext] = {}
        self.max_history_length: int = 20
    
    def _get_or_create_context(self, user_id: int) -> DialogueContext:
        if user_id not in self.contexts:
            self.contexts[user_id] = DialogueContext(user_id=user_id)
        return self.contexts[user_id]
    
    def process_message(
        self,
        request: ChatRequest,
        current_emotion: Optional[EmotionType] = None,
        emotion_intensity: float = 0.5
    ) -> ChatResponse:
        context = self._get_or_create_context(request.user_id)
        
        context.current_emotion = current_emotion or request.emotion_context
        context.emotion_intensity = emotion_intensity
        context.last_interaction_time = datetime.now()
        
        user_message = ChatMessage(
            role="user",
            content=request.message
        )
        context.conversation_history.append(user_message)
        
        if len(context.conversation_history) > self.max_history_length:
            context.conversation_history = context.conversation_history[-self.max_history_length:]
        
        is_question = self._is_question(request.message)
        
        knowledge_references = self._retrieve_knowledge(
            request.message,
            context.current_emotion
        )
        
        response = self._generate_response(
            request.message,
            context,
            knowledge_references,
            is_question
        )
        
        assistant_message = ChatMessage(
            role="assistant",
            content=response
        )
        context.conversation_history.append(assistant_message)
        
        twin_action = self._get_twin_action(context.current_emotion, is_question)
        
        return ChatResponse(
            response=response,
            emotion_analysis={
                "detected_emotion": context.current_emotion.value if context.current_emotion else "neutral",
                "intensity": emotion_intensity
            } if context.current_emotion else None,
            knowledge_reference=knowledge_references[0]["title"] if knowledge_references else None,
            twin_action=twin_action
        )
    
    def _is_question(self, message: str) -> bool:
        message_lower = message.lower()
        for pattern in self.QUESTION_PATTERNS:
            if re.search(pattern, message_lower):
                return True
        return False
    
    def _retrieve_knowledge(
        self,
        message: str,
        emotion: Optional[EmotionType]
    ) -> List[Dict[str, Any]]:
        emotions_list = [emotion.value] if emotion else []
        
        results = self.knowledge_base.search(
            query=message,
            emotions=emotions_list,
            top_k=3
        )
        
        return results
    
    def _generate_response(
        self,
        message: str,
        context: DialogueContext,
        knowledge: List[Dict[str, Any]],
        is_question: bool
    ) -> str:
        emotion = context.current_emotion
        
        if len(message.strip()) < 3 and emotion:
            return self._generate_emotion_based_response(emotion, context.emotion_intensity)
        
        if is_question:
            return self._generate_question_response(message, knowledge, emotion)
        
        if self._is_negative_emotion(emotion):
            return self._generate_comfort_response(message, emotion, knowledge)
        
        if emotion in [EmotionType.HAPPY, EmotionType.EXCITED]:
            return self._generate_positive_response(message, emotion)
        
        return self._generate_general_response(message, knowledge)
    
    def _generate_emotion_based_response(
        self,
        emotion: EmotionType,
        intensity: float
    ) -> str:
        templates = self.EMOTION_RESPONSE_TEMPLATES.get(emotion, self.EMOTION_RESPONSE_TEMPLATES[EmotionType.NEUTRAL])
        return random.choice(templates)
    
    def _generate_question_response(
        self,
        message: str,
        knowledge: List[Dict[str, Any]],
        emotion: Optional[EmotionType]
    ) -> str:
        if knowledge and knowledge[0]["relevance_score"] > 0.3:
            relevant_content = knowledge[0]["content"]
            
            sentences = relevant_content.split("。")
            relevant_sentences = sentences[:3] if len(sentences) >= 3 else sentences
            answer = "。".join(relevant_sentences)
            
            if answer and not answer.endswith("。"):
                answer += "。"
            
            if emotion and self._is_negative_emotion(emotion):
                comfort = random.choice(self.COMFORT_RESPONSES.get(emotion.value, self.COMFORT_RESPONSES["general"]))
                return f"{answer}\n\n{comfort}"
            
            return answer
        
        fallback_responses = [
            "这是一个很好的问题。让我们一起探索一下。",
            "我理解你想了解更多。能告诉我更多关于你的情况吗？",
            "每个人的情况都不同。你具体想了解哪个方面呢？"
        ]
        return random.choice(fallback_responses)
    
    def _generate_comfort_response(
        self,
        message: str,
        emotion: Optional[EmotionType],
        knowledge: List[Dict[str, Any]]
    ) -> str:
        emotion_key = emotion.value if emotion else "general"
        
        comfort = random.choice(self.COMFORT_RESPONSES.get(emotion_key, self.COMFORT_RESPONSES["general"]))
        
        if knowledge and knowledge[0]["relevance_score"] > 0.4:
            tip = self._extract_practical_tip(knowledge[0]["content"])
            if tip:
                return f"{comfort}\n\n这里有一个小建议：{tip}"
        
        return comfort
    
    def _generate_positive_response(
        self,
        message: str,
        emotion: EmotionType
    ) -> str:
        positive_responses = [
            "这太棒了！我真的为你感到高兴。",
            "听起来真令人愉快！继续保持这份好心情！",
            "你的正能量让我也感到开心！能分享更多吗？",
            "这是多么美好的事情！"
        ]
        
        response = random.choice(positive_responses)
        
        if "开心" in message or "高兴" in message or "快乐" in message:
            response += " 是什么让你这么开心呢？"
        
        return response
    
    def _generate_general_response(
        self,
        message: str,
        knowledge: List[Dict[str, Any]]
    ) -> str:
        general_responses = [
            "我理解你分享的内容。还有什么想聊的吗？",
            "谢谢你和我分享。想继续谈谈吗？",
            "这很有趣。能告诉我更多吗？",
            "我在听着。继续分享吧。"
        ]
        
        response = random.choice(general_responses)
        
        if knowledge and knowledge[0]["relevance_score"] > 0.5:
            tip = self._extract_practical_tip(knowledge[0]["content"])
            if tip:
                response = f"谢谢你分享。这里有一个可能有用的建议：{tip}\n\n{response}"
        
        return response
    
    def _extract_practical_tip(self, content: str) -> Optional[str]:
        tip_patterns = [
            r"(\d+)[)、]?\s*([^。]+?[。])",
            r"[:：]\s*([^。]+?[。])",
            r"方法[：:]\s*([^。]+?[。])",
            r"技巧[：:]\s*([^。]+?[。])"
        ]
        
        for pattern in tip_patterns:
            match = re.search(pattern, content)
            if match:
                tip = match.group(2) if len(match.groups()) >= 2 else match.group(1)
                if len(tip) > 10 and len(tip) < 100:
                    return tip.strip()
        
        sentences = content.split("。")
        for sentence in sentences:
            if "方法" in sentence or "可以" in sentence or "尝试" in sentence:
                return sentence.strip() + "。"
        
        return None
    
    def _is_negative_emotion(self, emotion: Optional[EmotionType]) -> bool:
        negative_emotions = {
            EmotionType.SAD,
            EmotionType.ANGRY,
            EmotionType.FEARFUL,
            EmotionType.ANXIOUS,
            EmotionType.DISGUSTED
        }
        return emotion in negative_emotions
    
    def _get_twin_action(self, emotion: Optional[EmotionType], is_question: bool) -> str:
        if not emotion:
            return "neutral"
        
        action_map = {
            EmotionType.HAPPY: "happy",
            EmotionType.EXCITED: "excited",
            EmotionType.CALM: "calm",
            EmotionType.NEUTRAL: "neutral",
            EmotionType.SAD: "comfort",
            EmotionType.ANGRY: "soothing",
            EmotionType.FEARFUL: "reassuring",
            EmotionType.ANXIOUS: "calming",
            EmotionType.SURPRISED: "curious",
            EmotionType.DISGUSTED: "concerned"
        }
        
        if is_question:
            return action_map.get(emotion, "neutral") + "_thinking"
        
        return action_map.get(emotion, "neutral")
    
    def reset_context(self, user_id: int = 1) -> None:
        if user_id in self.contexts:
            del self.contexts[user_id]
            logger.info(f"用户 {user_id} 的对话上下文已重置")
