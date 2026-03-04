import logging
import os
from datetime import datetime
from typing import Dict
import uuid

class DebugLogger:
    _instance = None
    _loggers: Dict[str, logging.Logger] = {}
    _initialized = False
    _session_id = None  # 用于标识当前会话

    def __new__(cls, log_files=None):
        if cls._instance is None:
            cls._instance = super(DebugLogger, cls).__new__(cls)
        return cls._instance

    def __init__(self, log_files=None):
        # 只有在真正需要初始化时才执行（不是每次调用都初始化）
        # 但如果是带参数调用，且之前已初始化过，则跳过
        if self._initialized and log_files is None:
            return
        
        # 如果已经初始化过，并且再次带参数调用，说明可能是新的配置
        # 这种情况下也跳过，保持第一次的配置
        if self._initialized and log_files is not None:
            return
            
        if log_files is None:
            log_files = {"debug": "logs/debug.log"}
        
        # 生成时间戳和唯一标识（每个进程只生成一次）
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]  # 取UUID的前8位
        self._session_id = f"{timestamp}_{unique_id}"
        
        for name, file_path in log_files.items():
            # 分离文件路径、文件名和扩展名
            dir_path = os.path.dirname(file_path)
            filename = os.path.basename(file_path)
            name_parts = os.path.splitext(filename)
            base_name = name_parts[0]
            extension = name_parts[1] if len(name_parts) > 1 else '.log'
            
            # 构建新的文件名：原名_时间戳_唯一ID.扩展名
            new_filename = f"{base_name}_{timestamp}_{unique_id}{extension}"
            new_file_path = os.path.join(dir_path, new_filename)
            
            os.makedirs(dir_path, exist_ok=True)
            logger = logging.getLogger(f"{name}_{self._session_id}")  # 使logger名称也唯一
            logger.setLevel(logging.DEBUG)
            file_handler = logging.FileHandler(new_file_path, mode='w', encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            file_handler.setFormatter(formatter)
            if not logger.handlers:
                logger.addHandler(file_handler)
            self._loggers[name] = logger
            
            # 记录日志系统初始化信息
            logger.info(f"日志系统初始化 - 会话ID: {self._session_id}, 日志文件: {new_file_path}")
        
        self._initialized = True

    def get_session_id(self):
        """获取当前会话ID"""
        return self._session_id

    def get_logger(self, name="debug"):
        return self._loggers.get(name, self._loggers["debug"])

    def log(self, level, message, logger_names="debug"):
        """支持传入单个日志器名称或列表"""
        if isinstance(logger_names, str):
            logger_names = [logger_names]
        for name in logger_names:
            logger = self.get_logger(name)
            getattr(logger, level)(message)

    def debug(self, message, logger_names="debug"):
        self.log("debug", message, logger_names)
    
    def info(self, message, logger_names="info"):
        self.log("info", message, logger_names)

    def warning(self, message, logger_names="warning"):
        self.log("warning", message, logger_names)

    def error(self, message, logger_names="error"):
        self.log("error", message, logger_names)

    def critical(self, message, logger_names="critical"):
        self.log("critical", message, logger_names)
    
    def exception(self, message, logger_names="exception"):
        """记录异常信息（包含堆栈跟踪）"""
        if isinstance(logger_names, str):
            logger_names = [logger_names]
        for name in logger_names:
            logger = self.get_logger(name)
            logger.exception(message)

# 初始化时传入config.yaml的log_files
from src.utils import ConfigLoader
config = ConfigLoader("src/config.yaml").load_config()
logger = DebugLogger(config.get("log_files"))
# logger = DebugLogger()