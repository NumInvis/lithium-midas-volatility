"""
配置管理模块
"""
import os
from dataclasses import dataclass
from typing import Optional
from pathlib import Path

try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass


@dataclass
class Config:
    """应用配置"""
    JQ_USERNAME: Optional[str] = None
    JQ_PASSWORD: Optional[str] = None
    DB_PATH: str = "lithium_volatility.db"
    DEBUG: bool = False
    
    @classmethod
    def from_env(cls) -> 'Config':
        """从环境变量加载配置"""
        return cls(
            JQ_USERNAME=os.getenv('JQ_USERNAME'),
            JQ_PASSWORD=os.getenv('JQ_PASSWORD'),
            DB_PATH=os.getenv('DB_PATH', 'lithium_volatility.db'),
            DEBUG=os.getenv('DEBUG', 'false').lower() == 'true'
        )


config = Config.from_env()
