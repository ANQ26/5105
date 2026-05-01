from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class KnowledgeCategory(str, Enum):
    EMOTION_REGULATION = "emotion_regulation"
    COPING_STRATEGIES = "coping_strategies"
    MENTAL_HEALTH = "mental_health"
    RELATIONSHIPS = "relationships"
    SELF_ESTEEM = "self_esteem"
    STRESS_MANAGEMENT = "stress_management"
    MINDFULNESS = "mindfulness"
    POSITIVE_PSYCHOLOGY = "positive_psychology"


@dataclass
class KnowledgeEntry:
    id: str
    category: KnowledgeCategory
    title: str
    content: str
    keywords: List[str] = field(default_factory=list)
    related_emotions: List[str] = field(default_factory=list)
    source: str = "心理学知识库"


class PsychologyKnowledgeBase:
    def __init__(self):
        self.entries: List[KnowledgeEntry] = []
        self._initialize_knowledge()
    
    def _initialize_knowledge(self) -> None:
        self.entries = [
            KnowledgeEntry(
                id="emotion_regulation_1",
                category=KnowledgeCategory.EMOTION_REGULATION,
                title="情绪调节的基本方法",
                content="情绪调节是指个体管理和改变自己或他人情绪的过程。有效的情绪调节方法包括：1) 认知重评：改变对情绪事件的看法；2) 注意力转移：将注意力从负面刺激转移开；3) 情绪表达：适当地表达自己的感受；4) 深呼吸：通过控制呼吸来调节生理反应。这些方法可以帮助你更好地应对各种情绪挑战。",
                keywords=["情绪调节", "认知重评", "注意力转移", "深呼吸"],
                related_emotions=["sad", "angry", "anxious", "fearful"]
            ),
            KnowledgeEntry(
                id="coping_stress_1",
                category=KnowledgeCategory.COPING_STRATEGIES,
                title="应对压力的健康策略",
                content="面对压力时，采取健康的应对策略至关重要：1) 问题聚焦应对：直接解决问题源；2) 情绪聚焦应对：处理压力带来的情绪反应；3) 寻求社会支持：与信任的人交谈；4) 健康生活方式：规律运动、均衡饮食、充足睡眠；5) 时间管理：合理安排任务，避免过度承诺。记住，短暂的休息和放松是高效工作的必要补充。",
                keywords=["压力应对", "社会支持", "健康生活", "时间管理"],
                related_emotions=["stressed", "anxious", "overwhelmed"]
            ),
            KnowledgeEntry(
                id="anxiety_management_1",
                category=KnowledgeCategory.MENTAL_HEALTH,
                title="焦虑情绪的管理技巧",
                content="焦虑是一种正常的情绪反应，但过度焦虑会影响生活质量。以下是一些实用技巧：1) 5-4-3-2-1接地技术：说出5个你看到的、4个听到的、3个摸到的、2个闻到的、1个尝到的事物；2) 渐进性肌肉放松：从脚趾开始，逐渐紧张然后放松每一组肌肉；3) 写下担忧：把焦虑的想法写下来有助于理清思路；4) 限制咖啡因：咖啡因可能加重焦虑症状。如果焦虑持续影响日常生活，建议寻求专业帮助。",
                keywords=["焦虑", "接地技术", "肌肉放松", "心理健康"],
                related_emotions=["anxious", "fearful", "worried"]
            ),
            KnowledgeEntry(
                id="mindfulness_1",
                category=KnowledgeCategory.MINDFULNESS,
                title="正念冥想入门",
                content="正念冥想是一种训练注意力和意识的练习。开始很简单：找一个安静的地方坐下，闭上眼睛，将注意力集中在呼吸上。当思绪飘走时，温和地将注意力带回呼吸。每天只需5-10分钟就能带来益处。研究表明，正念可以减少压力、改善睡眠、提升注意力和情绪调节能力。关键不在于消除思绪，而在于学会观察思绪而不被其带走。",
                keywords=["正念", "冥想", "呼吸", "注意力"],
                related_emotions=["stressed", "anxious", "overwhelmed", "sad"]
            ),
            KnowledgeEntry(
                id="positive_psychology_1",
                category=KnowledgeCategory.POSITIVE_PSYCHOLOGY,
                title="培养积极心态的方法",
                content="积极心理学研究如何使个体和社区蓬勃发展。培养积极心态的方法包括：1) 感恩日记：每天写下三件值得感恩的事；2) 优势运用：发现并运用自己的优势；3) 积极重构：从挑战中寻找成长机会；4) 善行：帮助他人也能提升自己的幸福感；5) 品味美好：有意识地享受积极体验。记住，积极心态不是忽视负面情绪，而是在面对困难时保持希望和韧性。",
                keywords=["积极心理学", "感恩", "优势", "幸福感"],
                related_emotions=["sad", "neutral", "calm", "happy"]
            ),
            KnowledgeEntry(
                id="self_esteem_1",
                category=KnowledgeCategory.SELF_ESTEEM,
                title="提升自尊的有效方法",
                content="自尊是对自我价值的整体评价。提升自尊的方法：1) 识别消极自我对话：注意内心的批评声音；2) 用现实想法替代消极想法：用证据反驳自我批评；3) 接纳不完美：没有人是完美的，犯错是学习的机会；4) 设定可实现的目标：小成功能增强自信；5) 自我同情：像对待好朋友一样对待自己。记住，真正的自尊来自自我接纳，而不是与他人比较。",
                keywords=["自尊", "自我接纳", "自我同情", "自信"],
                related_emotions=["sad", "neutral", "anxious"]
            ),
            KnowledgeEntry(
                id="relationship_1",
                category=KnowledgeCategory.RELATIONSHIPS,
                title="健康人际关系的要素",
                content="健康的人际关系对心理健康至关重要。关键要素包括：1) 有效沟通：清晰表达自己的需求，同时倾听他人；2) 边界设定：知道自己的底线并尊重他人的边界；3) 相互尊重：接受差异，避免试图改变对方；4) 信任与诚实：建立在诚实基础上的关系更持久；5) 支持与共情：在对方困难时给予支持，分享快乐。记住，健康的关系应该让双方都感到被重视和支持。",
                keywords=["人际关系", "沟通", "边界", "尊重"],
                related_emotions=["sad", "angry", "happy", "neutral"]
            ),
            KnowledgeEntry(
                id="stress_management_1",
                category=KnowledgeCategory.STRESS_MANAGEMENT,
                title="职场压力管理",
                content="职场压力是现代人常见的挑战。管理策略包括：1) 任务优先级：使用艾森豪威尔矩阵区分紧急和重要；2) 番茄工作法：25分钟专注工作，5分钟休息；3) 设立工作边界：下班后不检查工作邮件；4) 物理环境优化：整理桌面，添加绿植；5) 午休时光：离开工位，短暂散步或冥想。慢性压力会影响身心健康，定期评估自己的压力水平并采取干预措施很重要。",
                keywords=["职场压力", "时间管理", "工作边界", "生产力"],
                related_emotions=["stressed", "anxious", "overwhelmed"]
            ),
            KnowledgeEntry(
                id="sleep_hygiene_1",
                category=KnowledgeCategory.MENTAL_HEALTH,
                title="良好睡眠卫生习惯",
                content="睡眠质量直接影响情绪和认知功能。良好的睡眠习惯包括：1) 规律作息：即使在周末也保持相同的就寝和起床时间；2) 睡前仪式：30分钟内避免屏幕，进行放松活动；3) 环境优化：保持卧室黑暗、安静、凉爽；4) 限制刺激物：下午避免咖啡因，睡前不吸烟；5) 运动时机：规律运动有助于睡眠，但避免睡前3小时剧烈运动。如果睡眠问题持续超过两周，建议咨询专业人士。",
                keywords=["睡眠", "睡眠卫生", "作息规律", "放松"],
                related_emotions=["tired", "anxious", "stressed", "sad"]
            ),
            KnowledgeEntry(
                id="emotional_intelligence_1",
                category=KnowledgeCategory.EMOTION_REGULATION,
                title="提升情商的方法",
                content="情商(EQ)是识别、理解和管理情绪的能力。提升情商的方法：1) 自我觉察：注意自己的情绪及其影响；2) 自我管理：控制冲动，适应变化；3) 社会觉察：理解他人情绪，感知组织动态；4) 关系管理：激励、影响和发展他人。情商高的人能够更好地处理人际冲突，在压力下保持冷静，并做出更明智的决策。与智商不同，情商可以通过练习不断提升。",
                keywords=["情商", "自我觉察", "人际关系", "情绪管理"],
                related_emotions=["angry", "anxious", "sad", "neutral"]
            )
        ]
        logger.info(f"心理学知识库初始化完成，共 {len(self.entries)} 条知识条目")
    
    def search(
        self, 
        query: str, 
        emotions: Optional[List[str]] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        query_lower = query.lower()
        query_keywords = set(query_lower.split())
        
        scored_entries = []
        for entry in self.entries:
            score = 0.0
            
            for kw in entry.keywords:
                if kw.lower() in query_lower or any(qk in kw.lower() for qk in query_keywords):
                    score += 0.3
            
            if emotions:
                for emo in emotions:
                    if emo in entry.related_emotions:
                        score += 0.4
            
            if any(qk in entry.content.lower() for qk in query_keywords):
                score += 0.2
            
            if any(qk in entry.title.lower() for qk in query_keywords):
                score += 0.3
            
            if score > 0:
                scored_entries.append((entry, score))
        
        scored_entries.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for entry, score in scored_entries[:top_k]:
            results.append({
                "id": entry.id,
                "title": entry.title,
                "content": entry.content,
                "category": entry.category.value,
                "keywords": entry.keywords,
                "related_emotions": entry.related_emotions,
                "source": entry.source,
                "relevance_score": score
            })
        
        if not results:
            results.append({
                "id": "default_comfort",
                "title": "情绪陪伴",
                "content": "每个人都会经历各种情绪，这是正常的。试着深呼吸，给自己一些时间和空间。你不是一个人，愿意告诉我更多吗？",
                "category": KnowledgeCategory.EMOTION_REGULATION.value,
                "keywords": ["情绪", "陪伴", "支持"],
                "related_emotions": [],
                "source": "心理学知识库",
                "relevance_score": 1.0
            })
        
        return results
    
    def get_by_emotion(self, emotion: str, top_k: int = 3) -> List[Dict[str, Any]]:
        return self.search(query="", emotions=[emotion], top_k=top_k)
    
    def get_all_categories(self) -> List[str]:
        return [cat.value for cat in KnowledgeCategory]
