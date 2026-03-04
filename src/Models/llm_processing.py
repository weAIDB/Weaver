from typing import Dict, Any
from enum import Enum
import openai
import anthropic
import requests
import logging
from pathlib import Path
from src.utils import ConfigLoader, PromptLoader
from src.utils.debug_log import logger
import json
import asyncio
import tiktoken
import csv
import os
import hashlib
from datetime import datetime
import re

class Provider(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    CUSTOM = "custom"

 
class LLMClient:
    def __init__(self, config_file):
        """
        通过配置文件初始化客户端
        
        参数:
            config_file: 配置文件路径
        """
        self.config = config_file.get("llm",{})
        # self.prompts = PromptLoader.load_prompts()
        self.promptloader = PromptLoader()
        max_concurrent_batches = self.config.get("request_config").get("max_concurrent_batches", 5)
        
        # 设置日志目录（用于保存 LLM 错误响应）
        self.log_dir = "logs"
        os.makedirs(self.log_dir, exist_ok=True)
        
        self._setup_logging()
        self._init_client()

    def _setup_logging(self):
        """配置日志系统"""
        logging_config = self.config.get("logging", {})
        logging.basicConfig(
            level=logging.getLevelName(logging_config.get("level", "INFO")),
            filename=logging_config.get("file"),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def _init_client(self):
        """根据配置初始化客户端"""
        provider = Provider(self.config["provider"].lower())
        self.model = self.config["model"]
        self.client_config = {
            "api_key": self.config["api_key"],
            # "model": self.config["model"],
            # "temperature": self.config["temperature"],
            # "max_tokens": self.config["max_tokens"],
            "max_retries": self.config.get("request_config").get("max_retries", 3),
            "base_url": self.config.get("api_base"),
            "timeout": self.config.get("timeout", 60),
        }

        if provider == Provider.OPENAI:
            self.client = openai.OpenAI(**self.client_config)
        elif provider == Provider.ANTHROPIC:
            self.client = anthropic.Anthropic(**self.client_config)
        
        self.logger.info(f"Initialized {provider.value} client with model {self.config['model']}")

    def chat_completion(self, messages: list, force_json=None, **kwargs) -> Dict[str, Any]:
        """统一的API调用方法

        参数:
            messages: 对话消息
            force_json: 是否强制模型以 JSON 对象形式返回；优先级高于配置文件。
            parse_retries: 若JSON解析失败(仅返回{"raw_text":...})，则重试调用LLM的次数，默认5。
        """
        logger.info(messages, logger_names="msg_to_llm")
        try:
            # 合并默认参数和传入的 kwargs
            params = {
                "model": self.model,  # 显式传递 model
                "messages": messages,
                "temperature": self.config["temperature"],
                "max_tokens": self.config.get("max_tokens", None),
                # **self.client_config,  # 包含 temperature, max_tokens 等
                **kwargs,  # 允许覆盖默认参数
            }

            # 读取配置开关（若调用处未显式传入）
            if force_json is None:
                force_json = self.config.get("request_config", {}).get("force_json", False)

            # 解析失败的重试次数
            parse_retries = kwargs.pop(
                "parse_retries",
                self.config.get("request_config", {}).get("parse_retries", 5)
            )
            try:
                parse_retries = int(parse_retries)
            except Exception:
                parse_retries = 5

            if self.config["provider"].lower() == Provider.OPENAI.value:
                last_result = None
                for attempt in range(1, max(1, parse_retries) + 1):
                    # OpenAI 兼容接口支持通过 response_format 强制 JSON 对象输出
                    run_params = dict(params)
                    if force_json:
                        run_params["response_format"] = {"type": "json_object"}
                    raw_api_response = self.client.chat.completions.create(**run_params)
                    choice = raw_api_response.choices[0]
                    finish_reason = getattr(choice, "finish_reason", None)
                    usage = getattr(raw_api_response, "usage", None)
                    content = choice.message.content

                    # 如果内容为空/全空白，单独记录
                    if content is None or (isinstance(content, str) and not content.strip()):
                        try:
                            meta_str = json.dumps({
                                "provider": "openai",
                                "model": self.model,
                                "finish_reason": finish_reason,
                                "usage": {
                                    "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                                    "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                                    "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
                                }
                            }, ensure_ascii=False)
                            digest = hashlib.sha256((str(raw_api_response) + str(finish_reason)).encode('utf-8', errors='ignore')).hexdigest()[:16]
                            ts = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
                            empty_file = Path(self.log_dir) / f"llm_empty_response_{ts}_{digest}.log"
                            empty_file.write_text("[EMPTY CONTENT FROM PROVIDER]\n" + meta_str + "\n" + "[RAW_API_RESPONSE]\n" + str(raw_api_response), encoding='utf-8')
                            self.logger.warning(f"OpenAI 返回空内容, 已保存详细信息 -> {empty_file}")
                        except Exception as e:
                            self.logger.error(f"记录空响应详细信息失败: {e}")

                    # [DEBUG] 打印原始响应的开头
                    print(f"\n[DEBUG] OpenAI 原始响应前200字符: {str(content)[:200]}")

                    parsed = self._format_response(content)
                    # 附加元数据
                    if isinstance(parsed, dict):
                        parsed.setdefault("_llm_meta", {})
                        parsed["_llm_meta"].update({
                            "finish_reason": finish_reason,
                            "usage": {
                                "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                                "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                                "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
                            },
                            "attempt": attempt,
                            "parse_retries": parse_retries
                        })

                    last_result = parsed

                    # 成功判定: 不是仅包含 raw_text 的失败占位
                    if not (isinstance(parsed, dict) and set(parsed.keys()) == {"raw_text"}):
                        logger.info(
                            f"OpenAI finish_reason={finish_reason} usage={getattr(usage,'__dict__',usage)} parsed_keys={list(parsed.keys())}",
                            logger_names="model"
                        )
                        return parsed

                    # 解析失败且还有重试机会
                    if attempt < parse_retries:
                        self.logger.info(f"JSON解析失败, 正在重试 {attempt}/{parse_retries} ...", logger_names="info")
                        continue
                # 用最后一次结果兜底返回
                return last_result if last_result is not None else {"raw_text": ""}
            
            elif self.config["provider"].lower() == Provider.ANTHROPIC.value:
                # Anthropic 的 API 参数可能略有不同，需要适配
                last_result = None
                for attempt in range(1, max(1, parse_retries) + 1):
                    anthropic_params = {
                        "model": self.model,
                        "messages": messages,
                        "max_tokens": params.get("max_tokens"),
                        "temperature": params.get("temperature"),
                        **({"response_format": {"type": "json"}} if force_json else {}),
                        **kwargs,
                    }
                    raw_api_response = self.client.messages.create(**anthropic_params)
                    # Anthropic SDK: finish_reason 在 content 或 top-level? 尝试安全访问
                    finish_reason = None
                    try:
                        if hasattr(raw_api_response, "stop_reason"):
                            finish_reason = raw_api_response.stop_reason
                    except Exception:
                        pass
                    usage_meta = {}
                    try:
                        if hasattr(raw_api_response, "usage"):
                            u = raw_api_response.usage
                            usage_meta = {
                                "input_tokens": getattr(u, "input_tokens", None),
                                "output_tokens": getattr(u, "output_tokens", None)
                            }
                    except Exception:
                        pass
                    parsed = self._format_response(raw_api_response)
                    if isinstance(parsed, dict):
                        parsed.setdefault("_llm_meta", {})
                        parsed["_llm_meta"].update({
                            "finish_reason": finish_reason,
                            "usage": usage_meta,
                            "attempt": attempt,
                            "parse_retries": parse_retries
                        })
                    last_result = parsed
                    if not (isinstance(parsed, dict) and set(parsed.keys()) == {"raw_text"}):
                        logger.info(
                            f"Anthropic finish_reason={finish_reason} usage={usage_meta} parsed_keys={list(parsed.keys())}",
                            logger_names="model"
                        )
                        return parsed
                    if attempt < parse_retries:
                        self.logger.warning(f"JSON解析失败(Anthropic), 正在重试 {attempt}/{parse_retries} ...")
                        continue
                return last_result if last_result is not None else {"raw_text": ""}
            
            else:
                raise ValueError(f"不支持的提供商: {self.config['provider']}")

        except openai.BadRequestError as e:
            if 'data_inspection_failed' in str(e):
                error_content = {'query': messages[-1]['content'], 'error': str(e)}
                with open('data/process/error_log.csv', 'a', newline='') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=['query', 'error'])
                    if csvfile.tell() == 0:
                        writer.writeheader()
                    writer.writerow(error_content)
                self.logger.error(f"内容被标记: {str(e)}. 已记录到 error_log.csv")
                return {"results": []}  # 返回默认空结果以继续任务
            raise
        except Exception as e:
            self.logger.error(f"API调用失败: {str(e)}")
            raise

    def _format_response(self, response) -> Dict[str, Any]:
        """解析 LLM 返回结果中的 JSON 内容。

        约定: 只尝试解析 JSON, 不做跨供应商兼容特殊处理(不要写兼容性代码)。
        行为:
        1. 如果 response 已是 dict/list, 直接返回或包装为 dict。
        2. 如果是字符串, 尝试以下候选并按顺序解析:
           a) 去除首尾空白整体解析
           b) 若存在 ```json ... ``` 代码块, 抽取块内内容解析
           c) 捕获首个 '{' 到最后一个 '}' 之间的子串解析
           d) 捕获首个 '[' 到最后一个 ']' 之间的子串解析(列表根)
           e) 进行一次单引号替换为双引号的尝试(仅在明显为 JSON 但引号不规范时)
        3. 全部失败: 记录日志并返回 {"raw_text": 原始字符串}

        返回: dict
        """
        # 直接是 dict
        if isinstance(response, dict):
            return response
        # 直接是 list, 封装
        if isinstance(response, list):
            return {"data": response}

        text = str(response) if response is not None else ""
        original_text = text
        text = text.strip()

        candidates: list[str] = []

        def add_candidate(s: str):
            s = s.strip()
            if s and s not in candidates:
                candidates.append(s)

        # a) 整体
        add_candidate(text)

        # b) 代码块 ```json ...``` 或普通 ``` ... ```
        fenced = re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if not fenced:
            fenced = re.findall(r"```\s*(\{.*?\}|\[.*?\])\s*```", text, flags=re.DOTALL)
        for block in fenced:
            add_candidate(block)

        # c) 对象根
        if '{' in text and '}' in text:
            obj_start = text.find('{')
            obj_end = text.rfind('}')
            if obj_start < obj_end:
                add_candidate(text[obj_start:obj_end+1])

        # d) 列表根
        if '[' in text and ']' in text:
            lst_start = text.find('[')
            lst_end = text.rfind(']')
            if lst_start < lst_end:
                add_candidate(text[lst_start:lst_end+1])

        # e) 针对明显是 JSON 但使用单引号的情况构造一个替换版本
        # 仅在没有成功解析时才会使用, 在循环末尾附加
        single_quote_version_prepared = False

        for candidate in candidates:
            try:
                return json.loads(candidate)
            except Exception:
                # 如果看起来是 JSON 但用了单引号, 准备一个替换版本
                if not single_quote_version_prepared and ('\'' in candidate and '"' not in candidate and (candidate.startswith('{') or candidate.startswith('['))):
                    fixed = re.sub(r"'", '"', candidate)
                    single_quote_version_prepared = True
                    try:
                        return json.loads(fixed)
                    except Exception:
                        pass
                continue

        # 进入修复流程: 针对常见的 "decompose" 数组最后一个元素仅有 '{' 未闭合的情况尝试容错
        # 策略1: 定位 decompose 数组, 丢弃最后一个不完整元素, 关闭数组与剩余大括号
        def _strip_incomplete_decompose(src: str) -> str | None:
            try:
                s = src
                # 找到 "decompose": [ 的起始位置
                m = re.search(r'"decompose"\s*:\s*\[', s)
                if not m:
                    return None
                arr_start = m.end()  # 指向 '[' 之后

                # 在 decompose 数组之后的全文
                after = s[arr_start:]

                # 仅在 decompose 之后的片段内进行括号平衡(忽略字符串)
                in_str = False
                esc = False
                stack = []  # 仅跟踪对象大括号位置
                last_balanced_pos = 0
                for i, ch in enumerate(after):
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == '\\':
                            esc = True
                        elif ch == '"':
                            in_str = False
                        continue
                    else:
                        if ch == '"':
                            in_str = True
                            continue
                        if ch == '{':
                            stack.append(i)
                        elif ch == '}':
                            if stack:
                                stack.pop()
                        elif ch == ']':
                            # 到达数组的结束(若存在), 记录并跳出
                            last_balanced_pos = i
                            break
                    # 记录“目前为止可能的合法片段”的位置
                    last_balanced_pos = i

                # 如果直到文本结束都没遇到 ']'，说明数组可能被截断
                # 我们尝试去掉最后一个未闭合的对象
                if stack:
                    # 未闭合对象的起点位置(在 after 中)
                    start_unclosed = stack[-1]
                    # 截断到未闭合对象之前，并去掉可能的尾随逗号
                    trimmed = after[:start_unclosed]
                    trimmed = re.sub(r',\s*$', '', trimmed)
                    repaired = s[:arr_start] + trimmed + ']'  # 关闭数组
                    # 平衡整体的括号/中括号
                    repaired = _balance_and_close(repaired)
                    return repaired

                return None
            except Exception:
                return None

        # 通用: 平衡括号与中括号，忽略字符串中的符号，并去掉尾随逗号
        def _balance_and_close(src: str) -> str:
            s = src
            # 去除如 ", ]" 或 ", }" 的尾随逗号(可能多处存在)
            prev = None
            while prev != s:
                prev = s
                s = re.sub(r',\s*(\]|\})', r'\1', s)

            # 计算需要补的闭合符号(基于栈)
            stack = []
            in_str = False
            esc = False
            for ch in s:
                if in_str:
                    if esc:
                        esc = False
                    elif ch == '\\':
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                else:
                    if ch == '"':
                        in_str = True
                        continue
                    if ch in '{[':
                        stack.append(ch)
                    elif ch in '}]':
                        if stack:
                            top = stack[-1]
                            if (top == '{' and ch == '}') or (top == '[' and ch == ']'):
                                stack.pop()
                            else:
                                # 不匹配则忽略，尽力而为
                                pass
            closers = ''
            for opener in reversed(stack):
                closers += '}' if opener == '{' else ']'
            s = s + closers

            # 再次清理可能因为补齐导致的 ", ]" 或 ", }"
            prev = None
            while prev != s:
                prev = s
                s = re.sub(r',\s*(\]|\})', r'\1', s)
            return s

        # 优先尝试 decompose 定向修复
        repaired = _strip_incomplete_decompose(text)
        if repaired:
            try:
                return json.loads(repaired)
            except Exception:
                # 如果失败，继续下一步通用平衡修复
                pass

        # 其次尝试对原文本直接进行通用平衡修复
        balanced = _balance_and_close(text)
        try:
            return json.loads(balanced)
        except Exception:
            pass

        # 解析失败: 写入日志文件并返回原始文本
        try:
            # 生成稳定哈希方便后续排查
            digest = hashlib.sha256(original_text.encode('utf-8', errors='ignore')).hexdigest()[:16]
            ts = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
            fail_file = Path(self.log_dir) / f"llm_raw_error_{ts}_{digest}.log"
            # 若原文为空, 写入占位标识, 避免空文件让排查困难
            to_write = original_text if original_text else "[EMPTY RESPONSE]"
            fail_file.write_text(to_write, encoding='utf-8')
            self.logger.warning(f"_format_response JSON解析失败, 已保存原始内容 -> {fail_file}")
        except Exception as log_err:
            self.logger.error(f"_format_response 记录失败: {log_err}")
        return {"raw_text": original_text}

    def text_chat_completion(self, messages: list, **kwargs) -> Dict[str, Any]:
        """统一的API调用方法"""
            # 合并默认参数和传入的 kwargs
        params = {
            "model": self.model,  # 显式传递 model
            "messages": messages,
            "temperature": self.config["temperature"],
            "max_tokens": self.config["max_tokens"],
            # **self.client_config,  # 包含 temperature, max_tokens 等
            **kwargs,  # 允许覆盖默认参数
        }

        if self.config["provider"].lower() == Provider.OPENAI.value:
            response = self.client.chat.completions.create(**params)
            response = response.choices[0].message.content
            return response
            
    async def llm_filter_async(self, signals: list[Dict[str, Any]], query: str, batch_size: int = 100, max_concurrent_batches: int = 5) -> Dict[str, Any]:
        filter_prompt = self.promptloader.get_prompt("data_filter")
        system_prompt = filter_prompt["system"]
        user_prompt = filter_prompt["user"]
        if isinstance(signals, dict):
            signals = [signals]
        all_results = []
        semaphore = asyncio.Semaphore(max_concurrent_batches)
        async def process_batch(batch):
            async with semaphore:
                formatted_system_prompt = system_prompt.format(signals=batch, query=query)
                formatted_user_prompt = user_prompt.format(signals=batch, query=query)
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(None, self.chat_completion, [
                    {"role": "system", "content": formatted_system_prompt},
                    {"role": "user", "content": formatted_user_prompt}
                ])
                return response
        tasks = [process_batch(signals[i:i+batch_size]) for i in range(0, len(signals), batch_size)]
        all_results = await asyncio.gather(*tasks)
        merged = {"relevant_signals": [], "irrelevant_signals": []}
        for res in all_results:
            if "relevant_signals" in res:
                merged["relevant_signals"].extend(res["relevant_signals"])
            if "irrelevant_signals" in res:
                merged["irrelevant_signals"].extend(res["irrelevant_signals"])
        return merged
        # 格式化提示
    def llm_keywords_extraction(self, query: str) -> Dict[str, Any]:
        """
        使用 LLM 提取关键词。
        
        参数:
        query: 用户查询字符串
        
        返回:
        提取的关键词字典
        """
        # 加载关键词提取提示
        keyword_prompt = self.promptloader.get_prompt("keywords_extraction")
        system_prompt = keyword_prompt["system"]
        user_prompt = keyword_prompt["user"]
        # 格式化提示
        formatted_system_prompt = system_prompt.format(query=query)
        formatted_user_prompt = user_prompt.format(query=query)
        # 发送提示
        response = self.chat_completion([{"role": "system", "content": formatted_system_prompt}, {"role": "user", "content": formatted_user_prompt}])

        # 解析响应
        return response
    
    async def async_entity_extract(self, query: str) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.entity_extract, query)
    def entity_extract(self, query: str) -> Dict[str, Any]:
        """
        使用 LLM 提取实体。
        
        参数:
        query: 用户查询字符串
        
        返回:
        提取的实体字典
        """
        # 加载实体提取提示
        entity_prompt = self.promptloader.get_prompt("entity_extraction")
        system_prompt = entity_prompt["system"]
        user_prompt = entity_prompt["user"]
        # 格式化提示
        formatted_system_prompt = system_prompt.format(query=query)
        formatted_user_prompt = user_prompt.format(query=query)
        # 发送提示
        response = self.chat_completion([{"role": "system", "content": formatted_system_prompt}, {"role": "user", "content": formatted_user_prompt}])
        # 解析响应
        return response

    async def async_entity_link(self, query: str) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.entity_link, query)
    
    def entity_link(self, query: str) -> Dict[str, Any]:
        """
        使用 LLM 进行实体链接。
        
        参数:
        query: 用户查询字符串
        entities: 待链接的实体列表
        
        返回:
        链接后的实体字典
        """
        # 加载实体链接提示
        entity_prompt = self.promptloader.get_prompt("entity_linking")
        system_prompt = entity_prompt["system"]
        user_prompt = entity_prompt["user"]
        # 格式化提示
        formatted_system_prompt = system_prompt.format(query=query)
        formatted_user_prompt = user_prompt.format(query=query)
        # 发送提示
        response = self.chat_completion([{"role": "system", "content": formatted_system_prompt}, {"role": "user", "content": formatted_user_prompt}])
        # 解析响应
        return response
        
    async def async_signal_link(self, query: str) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.signal_link, query)
    def signal_link(self, query: str) -> Dict[str, Any]:
        """
        使用 LLM 进行信号链接。
        
        参数:
        query: 用户查询字符串
        
        返回:
        链接后的信号字典
        """
        # 加载信号链接提示
        signal_prompt = self.promptloader.get_prompt("signals_linking")
        system_prompt = signal_prompt["system"]
        user_prompt = signal_prompt["user"]
        # 格式化提示
        formatted_system_prompt = system_prompt.format(query=query)
        formatted_user_prompt = user_prompt.format(query=query)
        # 发送提示
        response = self.chat_completion([{"role": "system", "content": formatted_system_prompt}, {"role": "user", "content": formatted_user_prompt}])
        # 解析响应
        return response



    def llm_keyword_explanation_augmentation(self, query: str, keyword: str) -> Dict[str, Any]:
        """
        使用 LLM 对关键词进行解释和补充。
        
        参数:
        query: 用户查询字符串
        keyword: 待解释和补充的关键词
        
        返回:
        解释和补充后的关键词字典
        """
        # 加载关键词解释提示
        keyword_prompt = self.promptloader.get_prompt("keywords_explaination")
        system_prompt = keyword_prompt["system"]
        user_prompt = keyword_prompt["user"]
        # 格式化提示
        formatted_system_prompt = system_prompt.format(query=query, keyword=keyword)
        formatted_user_prompt = user_prompt.format(query=query, keyword=keyword)
        # 发送提示
        response = self.chat_completion([{"role": "system", "content": formatted_system_prompt}, {"role": "user", "content": formatted_user_prompt}])
        # 解析响应
        return response

    async def async_llm_keyword_explanation_augmentation(self, query: str, keyword: str) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.llm_keyword_explanation_augmentation, query, keyword)

    def llm_semantic_description_enhance(self, label: str, current_description: str, connected_nodes_info: str) -> Dict[str, Any]:
        """
        使用 LLM 增强节点描述。
        
        参数:
        label: 目标节点的标签
        current_description: 当前描述
        connected_nodes_info: 相连节点的信息
        
        返回:
        增强后的描述字典
        """
        # 加载语义增强提示
        enhance_prompt = self.promptloader.get_prompt("semantic_description_enhance")
        system_prompt = enhance_prompt["system"]
        user_prompt = enhance_prompt["user"]
        # 格式化提示
        formatted_system_prompt = system_prompt.format(label=label)
        formatted_user_prompt = user_prompt.format(
            label=label, 
            current_description=current_description,
            connected_nodes_info=connected_nodes_info
        )
        # 发送提示
        response = self.chat_completion([
            {"role": "system", "content": formatted_system_prompt}, 
            {"role": "user", "content": formatted_user_prompt}
        ])
        # 解析响应
        return response

    def llm_check_signals(self, query: str, signals: list[Dict[str, Any]]) -> Dict[str, Any]:
        """
        使用 LLM 检查信号是否缺失。
        
        参数:
        query: 用户查询字符串
        signals: 待检查的信号列表
        
        返回:
        检查结果字典
        """
        # 加载检查信号提示
        check_prompt = self.promptloader.get_prompt("signal_precheck_with_SQL")
        system_prompt = check_prompt["system"]
        user_prompt = check_prompt["user"]
        # 格式化提示
        formatted_system_prompt = system_prompt.format(query=query, signals=signals)
        formatted_user_prompt = user_prompt.format(query=query, signals=signals)
        # 发送提示
        if not self.check_context_window(formatted_system_prompt+formatted_user_prompt):
            raise Exception("查询超出上下文窗口")
        response = self.chat_completion([{"role": "system", "content": formatted_system_prompt}, {"role": "user", "content": formatted_user_prompt}])
        # 解析响应
        return response

    def llm_query_parse(self, query: str, info: str) -> Dict[str, Any]:
        parse_prompt = self.promptloader.get_prompt("query_parse")
        system_prompt = parse_prompt["system"]
        user_prompt = parse_prompt["user"]
        # 格式化提示
        formatted_system_prompt = system_prompt.format(query=query, info=info)
        formatted_user_prompt = user_prompt.format(query=query, info=info)
        # 发送提示
        response = self.chat_completion([{"role": "system", "content": formatted_system_prompt}, {"role": "user", "content": formatted_user_prompt}])
        # 解析响应
        return response

    def llm_sql_generate(self, query: str, signals) -> Dict[str,Any]:
        # prompt key aligned with prompts/prompt/prompt.yaml (SQL_Generate)
        sql_prompt = self.promptloader.get_prompt("SQL_Generate")
        system_prompt = sql_prompt["system"]
        user_prompt = sql_prompt["user"]
        # 格式化提示
        formatted_system_prompt = system_prompt.format(query=query)
        formatted_user_prompt = user_prompt.format(query=query, signals=signals)
        # 检查上下文窗口
        if not self.check_context_window(formatted_system_prompt+formatted_user_prompt):
            raise Exception("查询超出上下文窗口")
        # 发送提示
        response = self.chat_completion([{"role": "system", "content": formatted_system_prompt}, {"role": "user", "content": formatted_user_prompt}])
        # 解析响应
        return response

    def llm_get_signals(self, query:str, signals) -> Dict[str, Any]:
        # 加载信号链接提示
        signal_prompt = self.promptloader.get_prompt("give_all_signals")
        system_prompt = signal_prompt["system"]
        user_prompt = signal_prompt["user"]
        # 格式化提示
        formatted_system_prompt = system_prompt.format(query=query, signals=signals)
        formatted_user_prompt = user_prompt.format(query=query, signals=signals)

        # 检查上下文窗口
        if not self.check_context_window(formatted_system_prompt+formatted_user_prompt):
            raise Exception("查询超出上下文窗口")

        # 发送提示
        response = self.chat_completion([{"role": "system", "content": formatted_system_prompt}, {"role": "user", "content": formatted_user_prompt}])
        # 解析响应
        return response

    def _llm_sql_generate_by_CoT_sync(self, query: str, signal_info, examples, temperature) -> Dict[str,Any]:
        """
        使用CoT (Chain of Thought) 方法生成SQL查询。
        
        参数:
        query: 用户的自然语言查询需求
        signal_info: CAN信号的元数据信息（格式化后的字符串）
        examples: 参考示例（格式化后的字符串）
        temperature: LLM温度参数
        
        返回:
        包含SQL生成结果的字典
        """
        # 切换到 decompose.yaml 文件
        self.promptloader.switch_prompt("decompose.yaml")
        
        # 加载 decompose.yaml 的所有部分
        decompose_prompt = self.promptloader.get_prompt("system_prompt")
        task_desc = self.promptloader.get_prompt("task_description")
        # examples_section = self.promptloader.get_prompt("examples")
        instructions = self.promptloader.get_prompt("instructions")
        # common_patterns = self.promptloader.get_prompt("common_sql_patterns")
        
        user_template = self.promptloader.get_prompt("user_prompt_template")
        
        # 构建完整的system prompt（包含system_prompt、task_description、examples、instructions、common_patterns）
        full_system_prompt = f"""{decompose_prompt}

{task_desc}

# 参考示例

{instructions}

"""
        
        # 格式化用户提示（替换占位符）
        formatted_user_prompt = user_template.format(
            signal_info=signal_info,
            examples=examples,
            query=query
        )
        
        # 检查上下文窗口
        if not self.check_context_window(full_system_prompt + formatted_user_prompt):
            raise Exception("查询超出上下文窗口")
        
        # 发送提示
        response = self.chat_completion([
            {"role": "system", "content": full_system_prompt}, 
            {"role": "user", "content": formatted_user_prompt}
        ], temperature=temperature)
        
        # 切换回默认的 prompt.yaml（保持向后兼容）
        self.promptloader.switch_prompt("prompt.yaml")
        
        # 解析响应
        return response

    async def async_llm_sql_generate_by_CoT(self, query: str, signal_info, examples, temperature) -> Dict[str,Any]:
        """异步版本：在默认线程池执行同步实现。"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._llm_sql_generate_by_CoT_sync, query, signal_info, examples, temperature)

    def llm_sql_generate_by_CoT(self, query: str, signal_info, examples, temperature) -> Dict[str,Any]:
        """向后兼容的同步接口。建议新代码使用 async_llm_sql_generate_by_CoT。"""
        return self._llm_sql_generate_by_CoT_sync(query, signal_info, examples, temperature)

    def check_context_window(self, query: str) -> bool:
        """
        检查查询是否超出上下文窗口。
        
        参数:
        query: 用户查询字符串
        
        返回:
        bool: True 如果查询不超出上下文窗口，False 否则
        """
        model = self.config.get("model", "qwen-plus")
        tokenizer = tiktoken.get_encoding("cl100k_base")
        # 原错误: max_tokens 写成 997,952 (tuple)，导致 int 与 tuple 比较抛出 TypeError
        # 优先从配置获取 max_tokens；否则使用安全默认值
        cfg_max = self.config.get("max_tokens") or self.config.get("request_config", {}).get("max_tokens")
        try:
            max_tokens = int(cfg_max) if cfg_max is not None else 997952
        except (TypeError, ValueError):
            logger.warning(f"max_tokens 配置值无效: {cfg_max}, 使用默认 997,952")
            max_tokens = 997952
        tokens = tokenizer.encode(query)
        token_len = len(tokens)
        if token_len > max_tokens:
            logger.info(f"上下文超出: tokens={token_len} > max_tokens={max_tokens}")
            return False
        return True

    def llm_final_sql_vote(self, query: str, candidate_sqls: list) -> Dict[str, Any]:
        """
        使用LLM从多个候选SQL中选出最优SQL。
        
        参数:
        query: 用户的自然语言业务需求
        candidate_sqls: 候选SQL列表，每个元素是一个包含SQL语句的字典或字符串
        
        返回:
        包含评估结果和最终选择的SQL的字典
        """
        # 切换到 finalvote.yaml 文件
        self.promptloader.switch_prompt("finalvote.yaml")
        
        # 加载 finalvote.yaml 的所有部分
        system_prompt = self.promptloader.get_prompt("system_prompt")
        task_desc = self.promptloader.get_prompt("task_description")
        evaluation_checklist = self.promptloader.get_prompt("evaluation_checklist")
        common_issues = self.promptloader.get_prompt("common_issues")
        user_template = self.promptloader.get_prompt("user_prompt_template")
        examples = self.promptloader.get_prompt("examples")
        
        # 构建完整的system prompt
        full_system_prompt = f"""{system_prompt}

{task_desc}

{evaluation_checklist}

{common_issues}

{examples}
"""
        
        # 格式化候选SQL为字符串
        if isinstance(candidate_sqls, list):
            formatted_candidates = ""
            for i, sql in enumerate(candidate_sqls, 1):
                if isinstance(sql, dict):
                    sql_text = sql.get('sql', str(sql))
                else:
                    sql_text = str(sql)
                formatted_candidates += f"\n### 候选SQL #{i}\n\n```sql\n{sql_text}\n```\n"
        else:
            formatted_candidates = str(candidate_sqls)
        
        # 格式化用户提示
        formatted_user_prompt = user_template.format(
            query=query,
            candidate_sqls=formatted_candidates
        )
        
        # 检查上下文窗口
        if not self.check_context_window(full_system_prompt + formatted_user_prompt):
            raise Exception("查询超出上下文窗口")
        
        # 发送提示
        response = self.chat_completion([
            {"role": "system", "content": full_system_prompt}, 
            {"role": "user", "content": formatted_user_prompt}
        ])
        
        # 切换回默认的 prompt.yaml（保持向后兼容）
        self.promptloader.switch_prompt("prompt.yaml")
        
        # 解析响应
        return response

    async def async_llm_final_sql_vote(self, query: str, candidate_sqls: list) -> Dict[str, Any]:
        """
        异步版本的llm_final_sql_vote方法。
        使用asyncio在独立线程中运行同步方法，避免阻塞事件循环。
        
        参数:
        query: 用户的自然语言业务需求
        candidate_sqls: 候选SQL列表
        
        返回:
        包含评估结果和最终选择的SQL的字典
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.llm_final_sql_vote, query, candidate_sqls)

    