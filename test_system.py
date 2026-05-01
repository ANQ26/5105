"""
智能伴侣系统集成测试脚本
"""

import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_imports():
    """测试模块导入"""
    logger.info("测试模块导入...")
    
    try:
        from config import settings
        logger.info("  ✓ config 导入成功")
    except Exception as e:
        logger.error(f"  ✗ config 导入失败: {e}")
        return False
    
    try:
        from models.schemas import EmotionType, FaceEmotionResult, VoiceEmotionResult
        logger.info("  ✓ models.schemas 导入成功")
    except Exception as e:
        logger.error(f"  ✗ models.schemas 导入失败: {e}")
        return False
    
    try:
        from vision.face_emotion import FaceEmotionDetector
        logger.info("  ✓ vision.face_emotion 导入成功")
    except Exception as e:
        logger.error(f"  ✗ vision.face_emotion 导入失败: {e}")
        return False
    
    try:
        from audio.voice_emotion import VoiceEmotionDetector
        logger.info("  ✓ audio.voice_emotion 导入成功")
    except Exception as e:
        logger.error(f"  ✗ audio.voice_emotion 导入失败: {e}")
        return False
    
    try:
        from core.emotion_fusion import EmotionFusionEngine
        from core.dialogue_manager import DialogueManager
        logger.info("  ✓ core 模块导入成功")
    except Exception as e:
        logger.error(f"  ✗ core 模块导入失败: {e}")
        return False
    
    try:
        from knowledge.psychology_knowledge import PsychologyKnowledgeBase
        logger.info("  ✓ knowledge.psychology_knowledge 导入成功")
    except Exception as e:
        logger.error(f"  ✗ knowledge.psychology_knowledge 导入失败: {e}")
        return False
    
    try:
        from analysis.lstm_analyzer import WeeklyReportGenerator
        logger.info("  ✓ analysis.lstm_analyzer 导入成功")
    except Exception as e:
        logger.error(f"  ✗ analysis.lstm_analyzer 导入失败: {e}")
        return False
    
    try:
        from twin.digital_twin import DigitalTwinController
        logger.info("  ✓ twin.digital_twin 导入成功")
    except Exception as e:
        logger.error(f"  ✗ twin.digital_twin 导入失败: {e}")
        return False
    
    return True


def test_knowledge_base():
    """测试知识库"""
    logger.info("\n测试知识库...")
    
    try:
        from knowledge.psychology_knowledge import PsychologyKnowledgeBase
        
        kb = PsychologyKnowledgeBase()
        
        results = kb.search(query="焦虑", emotions=["anxious"], top_k=3)
        logger.info(f"  ✓ 搜索结果数量: {len(results)}")
        if results:
            logger.info(f"    第一个结果: {results[0]['title']}")
        
        categories = kb.get_all_categories()
        logger.info(f"  ✓ 知识类别数量: {len(categories)}")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 知识库测试失败: {e}")
        return False


def test_dialogue_manager():
    """测试对话管理器"""
    logger.info("\n测试对话管理器...")
    
    try:
        from core.dialogue_manager import DialogueManager
        from models.schemas import ChatRequest, EmotionType
        
        dm = DialogueManager()
        
        request = ChatRequest(message="我今天感觉很开心")
        response = dm.process_message(request, current_emotion=EmotionType.HAPPY)
        logger.info(f"  ✓ 对话响应长度: {len(response.response)}")
        logger.info(f"    响应: {response.response[:50]}...")
        
        request = ChatRequest(message="如何缓解焦虑？")
        response = dm.process_message(request, current_emotion=EmotionType.ANXIOUS)
        logger.info(f"  ✓ 问题响应长度: {len(response.response)}")
        logger.info(f"    响应: {response.response[:80]}...")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 对话管理器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_emotion_fusion():
    """测试情绪融合引擎"""
    logger.info("\n测试情绪融合引擎...")
    
    try:
        from core.emotion_fusion import EmotionFusionEngine
        from models.schemas import FaceEmotionResult, VoiceEmotionResult, EmotionType
        
        fusion = EmotionFusionEngine()
        
        face_result = FaceEmotionResult(
            emotion=EmotionType.HAPPY,
            confidence=0.85
        )
        voice_result = VoiceEmotionResult(
            emotion=EmotionType.EXCITED,
            confidence=0.75
        )
        
        fused = fusion.fuse(face_result=face_result, voice_result=voice_result)
        logger.info(f"  ✓ 融合情绪: {fused.primary_emotion.value}")
        logger.info(f"    置信度: {fused.confidence:.2f}")
        logger.info(f"    强度: {fused.intensity:.2f}")
        logger.info(f"    面部贡献: {fused.face_contribution:.2f}")
        logger.info(f"    语音贡献: {fused.voice_contribution:.2f}")
        
        recent = fusion.get_recent_emotions(minutes=5)
        logger.info(f"  ✓ 最近情绪记录: {len(recent)} 条")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 情绪融合引擎测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_lstm_analyzer():
    """测试LSTM分析器"""
    logger.info("\n测试LSTM分析器...")
    
    try:
        from analysis.lstm_analyzer import WeeklyReportGenerator
        
        generator = WeeklyReportGenerator()
        
        report = generator.generate_weekly_report(daily_summaries=None)
        logger.info(f"  ✓ 报告时间范围: {report.start_date.date()} 至 {report.end_date.date()}")
        logger.info(f"    主导情绪数量: {len(report.dominant_emotions)}")
        if report.dominant_emotions:
            for emo, pct in report.dominant_emotions[:2]:
                logger.info(f"    - {emo}: {pct*100:.1f}%")
        logger.info(f"    趋势数量: {len(report.trends)}")
        logger.info(f"    建议数量: {len(report.recommendations)}")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ LSTM分析器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_digital_twin():
    """测试数字孪生"""
    logger.info("\n测试数字孪生控制器...")
    
    try:
        from twin.digital_twin import DigitalTwinController
        from models.schemas import EmotionType
        
        controller = DigitalTwinController()
        
        states = controller.list_all_states()
        logger.info(f"  ✓ 可用状态数量: {len(states)}")
        
        response = controller.update_state_by_emotion(
            emotion=EmotionType.HAPPY,
            intensity=0.8
        )
        logger.info(f"  ✓ 更新状态: {response.state}")
        logger.info(f"    表情: {response.expression}")
        logger.info(f"    灯光: {response.light_color}")
        
        current = controller.get_current_state()
        if current:
            logger.info(f"  ✓ 当前状态: {current.state}")
        
        result = controller.perform_action("wave")
        logger.info(f"  ✓ 执行挥手动作: {'成功' if result else '失败'}")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 数字孪生测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    logger.info("=" * 60)
    logger.info("智能伴侣系统集成测试")
    logger.info("=" * 60)
    
    results = {}
    
    results["imports"] = test_imports()
    results["knowledge_base"] = test_knowledge_base()
    results["dialogue_manager"] = test_dialogue_manager()
    results["emotion_fusion"] = test_emotion_fusion()
    results["lstm_analyzer"] = test_lstm_analyzer()
    results["digital_twin"] = test_digital_twin()
    
    logger.info("\n" + "=" * 60)
    logger.info("测试结果汇总")
    logger.info("=" * 60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✓ 通过" if passed else "✗ 失败"
        logger.info(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    logger.info("\n" + "=" * 60)
    if all_passed:
        logger.info("所有测试通过！系统准备就绪。")
        logger.info("\n启动方式:")
        logger.info("  python main.py --reload")
        logger.info("\nAPI文档地址:")
        logger.info("  http://localhost:8000/docs")
    else:
        logger.info("部分测试失败，请检查问题后重试。")
    logger.info("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
