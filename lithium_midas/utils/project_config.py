"""
项目配置模块
集中管理所有配置常量，移除魔术数字
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """模型配置"""
    GARCH_MIDAS_LAGS: int = 12
    GARCH_MIDAS_MAX_ITER: int = 1000
    GARCH_MIDAS_DEFAULT_SAMPLES: int = 100
    WINDOW_SIZE_GARCH_MIDAS: int = 220
    WINDOW_SIZE_OTHER: int = 50
    RV_CONSTANT: float = 1e-10
    RANDOM_STATE: int = 42


@dataclass
class DataConfig:
    """数据配置"""
    DEFAULT_SYMBOL: str = "LC.XSGE"
    DEFAULT_START_DATE: str = "2023-07-21"
    DEFAULT_FREQUENCY: str = "15m"
    DAILY_SAMPLES: int = 32


@dataclass
class StatsConfig:
    """统计检验配置"""
    DM_HAC_LAGS: int = 5
    MCS_ALPHA: float = 0.1
    MCS_BOOTSTRAP_ITERATIONS: int = 1000


@dataclass
class WebConfig:
    """Web应用配置"""
    SECRET_KEY: str = "your-secret-key-here"
    SESSION_TYPE: str = "filesystem"


@dataclass
class Config:
    """主配置类"""
    model: ModelConfig = ModelConfig()
    data: DataConfig = DataConfig()
    stats: StatsConfig = StatsConfig()
    web: WebConfig = WebConfig()
    
    DB_PATH: str = "lithium_volatility.db"
    DEBUG: bool = False
    
    JQ_USERNAME: Optional[str] = None
    JQ_PASSWORD: Optional[str] = None
    
    @classmethod
    def from_env(cls) -> 'Config':
        import os
        config = cls()
        
        config.DB_PATH = os.getenv('DB_PATH', config.DB_PATH)
        config.DEBUG = os.getenv('DEBUG', 'false').lower() == 'true'
        config.JQ_USERNAME = os.getenv('JQ_USERNAME', config.JQ_USERNAME)
        config.JQ_PASSWORD = os.getenv('JQ_PASSWORD', config.JQ_PASSWORD)
        
        return config


config = Config()
