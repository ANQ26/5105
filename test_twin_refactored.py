"""
重构后数字孪生控制器测试脚本
"""

import sys
import asyncio
import logging
from pathlib import Path
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_module_import():
    """测试模块导入"""
    logger.info("=" * 60)
    logger.info("测试1: 模块导入")
    logger.info("=" * 60)
    
    try:
        from twin.digital_twin import (
            DigitalTwinController,
            TwinState,
            TwinAction,
            InputValidator,
            LightweightStorage,
            ValidationError,
            ConfigurationError,
            ConcurrencyError
        )
        logger.info("  ✓ 所有类和异常导入成功")
        return True
    except Exception as e:
        logger.error(f"  ✗ 导入失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_state_with_timestamp():
    """测试TwinState时间戳"""
    logger.info("\n" + "=" * 60)
    logger.info("测试2: TwinState时间戳")
    logger.info("=" * 60)
    
    try:
        from twin.digital_twin import TwinState
        from models.schemas import EmotionType
        
        state = TwinState(
            state_id="test",
            name="测试状态",
            emotion=EmotionType.HAPPY,
            expression="微笑",
            movement="摇摆",
            light_color="#FFD700",
            sound_pattern="欢快",
            duration=2.0,
            priority=2
        )
        
        assert state.timestamp is not None, "时间戳不应为None"
        assert isinstance(state.timestamp, datetime), "时间戳应为datetime类型"
        logger.info(f"  ✓ 时间戳: {state.timestamp}")
        
        state_dict = state.to_dict()
        assert "timestamp" in state_dict, "to_dict应包含时间戳"
        assert isinstance(state_dict["timestamp"], str), "序列化时间戳应为字符串"
        logger.info(f"  ✓ 序列化时间戳: {state_dict['timestamp']}")
        
        state_dict["state_id"] = "restored"
        restored = TwinState.from_dict(state_dict)
        assert restored.timestamp is not None, "反序列化时间戳不应为None"
        logger.info(f"  ✓ 反序列化时间戳: {restored.timestamp}")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_configuration_external():
    """测试外部配置加载"""
    logger.info("\n" + "=" * 60)
    logger.info("测试3: 外部配置加载")
    logger.info("=" * 60)
    
    try:
        from twin.digital_twin import DigitalTwinController
        
        controller = DigitalTwinController()
        
        assert controller.is_initialized(), "控制器应已初始化"
        logger.info("  ✓ 控制器初始化成功")
        
        config = controller.get_config()
        assert "version" in config, "配置应包含版本"
        logger.info(f"  ✓ 配置版本: {config.get('version')}")
        
        states = controller.list_all_states()
        assert len(states) > 0, "应至少有一个状态"
        logger.info(f"  ✓ 加载状态数量: {len(states)}")
        for state in states[:3]:
            logger.info(f"    - {state['state_id']} (优先级: {state['priority']})")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_input_validation():
    """测试输入参数校验"""
    logger.info("\n" + "=" * 60)
    logger.info("测试4: 输入参数校验")
    logger.info("=" * 60)
    
    try:
        from twin.digital_twin import InputValidator, DigitalTwinController
        
        controller = DigitalTwinController()
        
        validator = InputValidator(controller.get_config())
        
        intensity = validator.validate_intensity(-0.5)
        assert intensity == 0.0, f"负值应裁剪到0.0, 实际: {intensity}"
        logger.info(f"  ✓ intensity=-0.5 -> 裁剪到 {intensity}")
        
        intensity = validator.validate_intensity(1.5)
        assert intensity == 1.0, f"超限值应裁剪到1.0, 实际: {intensity}"
        logger.info(f"  ✓ intensity=1.5 -> 裁剪到 {intensity}")
        
        intensity = validator.validate_intensity("invalid_type")
        assert isinstance(intensity, float), "类型错误应使用默认值"
        logger.info(f"  ✓ intensity='invalid_type' -> 使用默认值 {intensity}")
        
        color = validator.validate_color("#invalid")
        assert color == "#808080", "无效颜色应使用默认值"
        logger.info(f"  ✓ color='#invalid' -> 使用默认值 {color}")
        
        color = validator.validate_color("#FFD700")
        assert color == "#FFD700", "有效颜色应保留"
        logger.info(f"  ✓ color='#FFD700' -> 有效, 保留 {color}")
        
        states = ["neutral", "happy", "sad"]
        state_id = validator.validate_state_id("invalid", states)
        assert state_id == "neutral", "无效状态应使用默认值"
        logger.info(f"  ✓ state_id='invalid' -> 使用默认值 {state_id}")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_priority_check():
    """测试优先级判断"""
    logger.info("\n" + "=" * 60)
    logger.info("测试5: 优先级判断机制")
    logger.info("=" * 60)
    
    try:
        from twin.digital_twin import DigitalTwinController
        from models.schemas import EmotionType
        
        controller = DigitalTwinController()
        
        response1 = controller.update_state_by_emotion(
            emotion=EmotionType.FEARFUL,
            intensity=0.8
        )
        state_info1 = controller.get_state_info("reassuring")
        logger.info(f"  ✓ 设置高优先级状态: reassurance (优先级: {state_info1['priority']})")
        assert response1.state == "reassuring", "应设置为安心状态"
        
        response2 = controller.update_state_by_emotion(
            emotion=EmotionType.HAPPY,
            intensity=0.8
        )
        state_info2 = controller.get_state_info("happy")
        logger.info(f"  ✓ 尝试设置低优先级状态: happy (优先级: {state_info2['priority']})")
        
        assert response2.state == "reassuring", "低优先级不应打断高优先级状态"
        logger.info(f"  ✓ 低优先级状态被正确拒绝, 当前状态仍为: {response2.state}")
        
        response3 = controller.reset_to_neutral()
        assert response3.state == "neutral", "应能重置到中性状态"
        logger.info(f"  ✓ 重置到中性状态: {response3.state}")
        
        response4 = controller.update_state_by_emotion(
            emotion=EmotionType.HAPPY,
            intensity=0.8
        )
        assert response4.state == "happy", "中性状态下应能设置新状态"
        logger.info(f"  ✓ 中性状态下设置新状态: {response4.state}")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_generic_action():
    """测试通用动作方法"""
    logger.info("\n" + "=" * 60)
    logger.info("测试6: 通用动作方法")
    logger.info("=" * 60)
    
    try:
        from twin.digital_twin import DigitalTwinController
        
        controller = DigitalTwinController()
        
        callback_called = {}
        def test_callback(params):
            callback_called["last_params"] = params
        
        controller.register_callback("wave", test_callback)
        logger.info("  ✓ 注册wave回调")
        
        result = controller.perform_action("wave", {"speed": "fast", "count": 3})
        assert result is True, "执行动作应返回True"
        logger.info(f"  ✓ 执行wave动作: {result}")
        
        assert "last_params" in callback_called, "回调应被调用"
        logger.info(f"  ✓ 回调参数: {callback_called['last_params']}")
        
        result2 = controller.perform_action("unknown_action")
        assert result2 is False, "未知动作应返回False"
        logger.info(f"  ✓ 未知动作正确返回False: {result2}")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_async_lock():
    """测试异步锁"""
    logger.info("\n" + "=" * 60)
    logger.info("测试7: 异步锁机制")
    logger.info("=" * 60)
    
    try:
        from twin.digital_twin import DigitalTwinController
        
        controller = DigitalTwinController()
        
        logger.info("  测试异步状态过渡...")
        result = await controller.async_state_transition("happy", duration=0.1)
        logger.info(f"  ✓ 异步过渡结果: {result}")
        
        current = controller.get_current_state()
        if current:
            logger.info(f"  ✓ 当前状态: {current.state}")
        
        logger.info("  测试并发场景...")
        
        async def delayed_transition(target, delay):
            await asyncio.sleep(delay)
            return await controller.async_state_transition(target, duration=0.1)
        
        task1 = asyncio.create_task(delayed_transition("calm", 0))
        task2 = asyncio.create_task(delayed_transition("happy", 0.05))
        
        results = await asyncio.gather(task1, task2, return_exceptions=True)
        
        success_count = sum(1 for r in results if r is True)
        logger.info(f"  ✓ 并发任务结果: 成功={success_count}")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_lightweight_storage():
    """测试轻量存储"""
    logger.info("\n" + "=" * 60)
    logger.info("测试8: 轻量JSON存储")
    logger.info("=" * 60)
    
    try:
        from twin.digital_twin import DigitalTwinController
        from models.schemas import EmotionType
        
        controller = DigitalTwinController()
        
        controller.update_state_by_emotion(EmotionType.HAPPY, 0.9)
        controller.update_state_by_emotion(EmotionType.CALM, 0.5)
        logger.info("  ✓ 生成测试状态历史")
        
        history = controller.get_recent_history(10)
        logger.info(f"  ✓ 内存历史数量: {len(history)}")
        for h in history:
            logger.info(f"    - {h['state_id']} @ {h['timestamp']}")
        
        saved = await controller.async_save_history(force=True)
        logger.info(f"  ✓ 强制保存到文件: {saved}")
        
        controller2 = DigitalTwinController()
        loaded = await controller2.async_load_history()
        logger.info(f"  ✓ 新加载控制器历史: {loaded}")
        
        if loaded and controller2.get_recent_history(1):
            logger.info("  ✓ 历史持久化验证成功")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_error_handling():
    """测试异常处理"""
    logger.info("\n" + "=" * 60)
    logger.info("测试9: 异常处理和日志")
    logger.info("=" * 60)
    
    try:
        from twin.digital_twin import DigitalTwinController, InputValidator
        from models.schemas import EmotionType
        
        controller = DigitalTwinController()
        
        current = controller.get_current_state()
        assert current is None, "初始状态应为None"
        logger.info("  ✓ 初始状态正确为None")
        
        response = controller.update_state_by_emotion(EmotionType.HAPPY, -100.0)
        assert response is not None, "异常输入不应崩溃"
        logger.info(f"  ✓ 极端intensity值(-100)被优雅处理")
        
        history = controller.get_recent_history(-5)
        assert isinstance(history, list), "无效count参数应返回列表"
        logger.info(f"  ✓ 无效count参数(-5)被优雅处理")
        
        info = controller.get_state_info("nonexistent_state")
        assert info is None, "不存在的状态应返回None"
        logger.info(f"  ✓ 不存在的状态返回None")
        
        try:
            controller.register_callback("test", "not_callable")
            logger.error("  ✗ 非可调用对象应抛出异常")
            return False
        except Exception as e:
            logger.info(f"  ✓ 非可调用对象正确抛出异常: {type(e).__name__}")
        
        return True
    except Exception as e:
        logger.error(f"  ✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    logger.info("=" * 60)
    logger.info("重构后数字孪生控制器测试")
    logger.info("=" * 60)
    
    results = {}
    
    results["import"] = test_module_import()
    results["timestamp"] = test_state_with_timestamp()
    results["config"] = test_configuration_external()
    results["validation"] = test_input_validation()
    results["priority"] = test_priority_check()
    results["generic_action"] = test_generic_action()
    results["async_lock"] = await test_async_lock()
    results["storage"] = await test_lightweight_storage()
    results["error_handling"] = test_error_handling()
    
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
        logger.info("所有测试通过！重构后的模块稳定可靠。")
    else:
        logger.info("部分测试失败，请检查问题。")
    logger.info("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
