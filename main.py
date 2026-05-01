import uvicorn
import logging
import argparse
from pathlib import Path

from config import settings

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def ensure_directories():
    directories = [
        Path("data"),
        Path("data/knowledge_base"),
        Path("models"),
        Path("models/cache"),
        Path("logs")
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"确保目录存在: {directory}")


def main():
    parser = argparse.ArgumentParser(
        description="智能伴侣系统 - 基于嵌入式边缘计算与多模态大模型的桌面级智能伴侣"
    )
    
    parser.add_argument(
        "--host",
        type=str,
        default=settings.API_HOST,
        help=f"API服务主机地址 (默认: {settings.API_HOST})"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=settings.API_PORT,
        help=f"API服务端口 (默认: {settings.API_PORT})"
    )
    
    parser.add_argument(
        "--reload",
        action="store_true",
        help="启用热重载模式（开发环境）"
    )
    
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="工作进程数量 (默认: 1)"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default=settings.LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help=f"日志级别 (默认: {settings.LOG_LEVEL})"
    )
    
    args = parser.parse_args()
    
    ensure_directories()
    
    logger.info("=" * 60)
    logger.info("  智能伴侣系统启动")
    logger.info("=" * 60)
    logger.info(f"  项目名称: {settings.PROJECT_NAME}")
    logger.info(f"  版本: {settings.VERSION}")
    logger.info(f"  服务地址: http://{args.host}:{args.port}")
    logger.info(f"  API文档: http://{args.host}:{args.port}/docs")
    logger.info("=" * 60)
    
    uvicorn.run(
        "api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers,
        log_level=args.log_level.lower()
    )


if __name__ == "__main__":
    main()
