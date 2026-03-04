import os
import yaml
from typing import Dict, Any
from pathlib import Path
from dotenv import load_dotenv

class ConfigLoader:
    """
    用于加载和解析全局配置文件（如 config.yaml），支持环境变量替换。
    推荐主流程只初始化一次 ConfigLoader 实例，并通过 load_config() 获取配置。
    """
    def __init__(self, config_path: str = "src/config.yaml"):
        self.config_path = config_path
        load_dotenv()  # 加载.env文件中的环境变量

    def load_config(self) -> Dict[str, Any]:
        """加载并解析配置文件"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 处理环境变量替换（如 ${VAR_NAME}）
        config = self._resolve_env_vars(config)
        return config

    def _resolve_env_vars(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """递归解析配置中的环境变量"""
        if isinstance(config, dict):
            return {k: self._resolve_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [self._resolve_env_vars(item) for item in config]
        elif isinstance(config, str) and config.startswith('${') and config.endswith('}'):
            env_var = config[2:-1]
            return os.getenv(env_var, '')
        return config