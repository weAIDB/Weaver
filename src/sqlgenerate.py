from src.Models import EmbeddingGenerator
from src.Models.llm_processing import LLMClient
from src.utils.debug_log import logger
from src.utils.data_reader import DataReader
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Dict
import os
import re
import unicodedata
import json
import pandas as pd
import asyncio as _asyncio

class SQLGenerator:
    def __init__(self, config, llm_client: LLMClient, embedding_generator : EmbeddingGenerator):
        self.llm_client = llm_client
        self.embedding_generator = embedding_generator
        self.config = config

    def pick_examples(self, query: str, top_k: int = None) -> List[Dict[str, str]]:
        """
        根据查询选择最相似的示例
        
        Args:
            query: 用户输入的查询
            top_k: 返回的示例数量，如果为None则从config中读取
            
        Returns:
            包含query和true_sql的字典列表
        """
        # 1. 读取配置
        sql_generate_config = self.config.get("sql_generate", {})
        pick_examples_config = sql_generate_config.get("pick_examples", {})
        
        # 获取输入文件路径和top_k
        input_xlsx_path = pick_examples_config.get("input_xlsx")
        if top_k is None:
            top_k = pick_examples_config.get("top_k", 5)
        
        if not input_xlsx_path:
            logger.error("配置文件中未找到 sql_generate.pick_examples.input_xlsx 路径")
            return []
        
        # 2. 读取excel文件
        try:
            df = DataReader.read_excel(input_xlsx_path, columns=["query", "true_sql"])
            logger.info(f"成功读取示例文件: {input_xlsx_path}, 共 {len(df)} 条记录")
        except Exception as e:
            logger.error(f"读取示例文件失败: {input_xlsx_path}, 错误: {e}")
            return []
        
        # 检查是否有数据
        if df.empty:
            logger.warning("示例文件为空")
            return []
        
        # 3. 生成embedding
        # 为查询query生成embedding
        query_embedding = self.embedding_generator.get_embedding(query)
        query_embedding = np.array(query_embedding).reshape(1, -1)
        
        # 为excel中的所有query生成embedding
        example_queries = df["query"].tolist()
        example_embeddings = []
        
        logger.info(f"开始为 {len(example_queries)} 个示例生成embedding...")
        for example_query in example_queries:
            example_embedding = self.embedding_generator.get_embedding(str(example_query))
            example_embeddings.append(example_embedding)
        
        example_embeddings = np.array(example_embeddings)
        
        # 4. 计算余弦相似度
        similarities = cosine_similarity(query_embedding, example_embeddings)[0]
        
        # 5. 获取top_k个最相似的结果
        # 获取相似度最高的top_k个索引
        top_k = min(top_k, len(similarities))  # 确保top_k不超过总数
        top_indices = np.argsort(similarities)[-top_k:][::-1]  # 降序排列
        
        # 6. 构建返回结果
        results = []
        for idx in top_indices:
            result = {
                "query": df.iloc[idx]["query"],
                "true_sql": df.iloc[idx]["true_sql"],
                "similarity": float(similarities[idx])
            }
            results.append(result)
        
        logger.info(f"成功选择 {len(results)} 个最相似的示例")
        
        return results
    
    @staticmethod
    def _sanitize_filename(name: str, max_length: int = 240) -> str:
        """清洗文件名，去除/替换所有可能导致问题的字符（含中文符号、换行等）。
        
        规则：
        - 先做 NFKC 归一化，规避半角/全角差异
        - 将所有空白（空格、换行、制表等）折叠为下划线
        - 仅保留：英文字母/数字/常用中文字符/下划线/连字符/点
        - 替换其他任何字符为下划线
        - 去除首尾的点、下划线和空格
        - 避免 Windows 保留名（CON/PRN/NUL/COM1.../LPT9）
        - 截断到合理长度
        """
        if name is None:
            return "result"

        text = unicodedata.normalize("NFKC", str(name))
        # 去除控制/格式类字符
        text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")
        # 折叠任意空白为单个下划线
        text = re.sub(r"\s+", "_", text)
        # 替换 Windows 禁止字符（双保险）
        text = re.sub(r"[\\/:*?\"<>|]", "_", text)
        # 允许的字符：数字、字母、中文、下划线、连字符、点
        text = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_.-]", "_", text)
        # 去除首尾无意义的符号
        text = text.strip("._ ")
        # 合并多余下划线
        text = re.sub(r"_+", "_", text)
        if not text:
            text = "result"

        # 避免 Windows 保留名
        reserved = {
            "CON", "PRN", "AUX", "NUL",
            "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
            "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
        }
        if text.upper() in reserved:
            text = f"{text}_file"

        # 限长，预留扩展名空间
        if len(text) > max_length:
            text = text[:max_length]

        return text or "result"
    
    def _load_signals_from_file(self, query: str) -> List[Dict[str, any]]:
        """
        从信号文件中加载信号信息
        
        Args:
            query: 用户查询（用于生成文件名）
            
        Returns:
            信号列表，每个信号是一个字典，包含 properties 字段
        """
        # 构建信号文件路径（使用 results 目录，而不是 llm_results_save_dir）
        signals_dir = self.config.get("signal_parse", {}).get("results", "data/output/batch_results/signals")
        safe_filename = self._sanitize_filename(query)
        signal_file_path = os.path.join(signals_dir, f"{safe_filename}.json")
        
        # 读取信号信息
        if os.path.exists(signal_file_path):
            try:
                with open(signal_file_path, "r", encoding="utf-8") as f:
                    signal_data = json.load(f)
                
                # 从 JSON 中提取 signals 列表
                signals = signal_data.get("signals", [])
                logger.info(f"成功从文件加载信号: {signal_file_path}, 共 {len(signals)} 个信号")
                return signals
                
            except Exception as e:
                logger.error(f"读取信号文件失败: {signal_file_path}, 错误: {e}")
                return []
        else:
            logger.warning(f"信号文件不存在: {signal_file_path}")
            return []
    
    def _format_signals_for_prompt(self, signals: List[Dict[str, any]]) -> str:
        """
        将信号列表格式化为适合 prompt 的文本格式
        
        Args:
            signals: 信号列表，每个信号包含 properties 字段
            
        Returns:
            格式化后的信号信息文本
        """
        if not signals:
            return "未找到相关信号信息"
        
        signal_info_list = []
        for i, signal in enumerate(signals, 1):
            props = signal.get("properties", {})
            signal_text = f"""
信号 {i}:
  - 信号名称: {props.get('name', 'N/A')}
  - 所属消息ID: {props.get('msg_id', 'N/A')}
  - 描述: {props.get('description', 'N/A')}
  - 数据类型: 数值型
  - 取值范围: [{props.get('signal_min', 'N/A')}, {props.get('signal_max', 'N/A')}]
  - 单位: {props.get('signal_unit', 'N/A')}
  - 缩放因子: {props.get('signal_scale', 'N/A')}
  - 偏移量: {props.get('signal_offset', 'N/A')}
  - 可选值: {props.get('signal_choices', 'N/A') if props.get('signal_choices') else '连续值'}
"""
            signal_info_list.append(signal_text)
        
        return "\n".join(signal_info_list)
    
    def search_additional_signals(
        self, 
        additional_signals: List[Dict[str, str]], 
        embedding_column: str = "name_description_embedding",
        top_k: int = 10,
        graph_csv_path: str = None
    ) -> List[Dict[str, any]]:
        """
        根据 additional_signals 搜索相似的信号
        
        Args:
            additional_signals: 需要补充的信号列表，每个元素包含 name 和 description
            embedding_column: graph_embedding.csv 中存储 embedding 的列名
            top_k: 返回最相似的 top_k 个信号
            graph_csv_path: graph_embedding.csv 的路径，如果为 None 则使用默认路径
            
        Returns:
            信号列表，格式与 generate_sql_by_CoT() 中的 signal 结构相同
        """
        if not additional_signals:
            logger.warning("additional_signals 为空，返回空列表")
            return []
        
        # 1. 确定 graph_embedding.csv 路径
        if graph_csv_path is None:
            graph_csv_path = "data/input/graph_embedding.csv"
        
        if not os.path.exists(graph_csv_path):
            logger.error(f"graph_embedding.csv 不存在: {graph_csv_path}")
            return []
        
        try:
            # 2. 读取 graph_embedding.csv
            logger.info(f"正在读取 {graph_csv_path}...")
            df = pd.read_csv(graph_csv_path)
            logger.info(f"成功读取，共 {len(df)} 条记录")
            
            # 检查必要的列是否存在
            required_columns = [
                "signal_name", "signal_scale", "signal_offset", 
                "signal_min", "signal_max", "signal_unit", 
                "signal_choices", "inferred_signal_description", 
                embedding_column
            ]
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                logger.error(f"缺少必要的列: {missing_columns}")
                return []
            
            # 3. 为每个 additional_signal 生成 embedding
            logger.info(f"开始为 {len(additional_signals)} 个需求信号生成 embedding...")
            query_embeddings = []
            
            for signal in additional_signals:
                name = signal.get("name", "")
                description = signal.get("description", "")
                combined_text = f"{name} {description}"
                
                embedding = self.embedding_generator.get_embedding(combined_text)
                query_embeddings.append(embedding)
            
            query_embeddings = np.array(query_embeddings)
            
            # 4. 解析 graph 中的 embeddings
            logger.info(f"正在解析 {embedding_column} 列...")
            graph_embeddings = []
            valid_indices = []
            
            for idx, row in df.iterrows():
                embedding_str = row[embedding_column]
                try:
                    # 尝试解析 embedding（可能是 JSON 字符串或其他格式）
                    if pd.isna(embedding_str) or embedding_str == "":
                        continue
                    
                    if isinstance(embedding_str, str):
                        embedding = json.loads(embedding_str)
                    else:
                        embedding = embedding_str
                    
                    graph_embeddings.append(embedding)
                    valid_indices.append(idx)
                except Exception as e:
                    logger.debug(f"跳过无法解析的 embedding，行 {idx}: {e}")
                    continue
            
            if not graph_embeddings:
                logger.error("没有有效的 embedding 数据")
                return []
            
            graph_embeddings = np.array(graph_embeddings)
            logger.info(f"成功解析 {len(graph_embeddings)} 个有效 embedding")
            
            # 5. 计算余弦相似度并获取 top_k
            similarities = cosine_similarity(query_embeddings, graph_embeddings)
            
            # 对每个查询，获取所有相似信号，然后去重并取 top_k
            all_similar_indices = set()
            
            for i, signal in enumerate(additional_signals):
                signal_similarities = similarities[i]
                top_indices = np.argsort(signal_similarities)[-top_k:][::-1]
                
                logger.info(f"需求信号 '{signal.get('name')}' 的 top {top_k} 相似信号:")
                for rank, idx in enumerate(top_indices, 1):
                    original_idx = valid_indices[idx]
                    sim_score = signal_similarities[idx]
                    signal_name = df.iloc[original_idx]["signal_name"]
                    logger.info(f"  {rank}. {signal_name} (相似度: {sim_score:.4f})")
                    all_similar_indices.add(original_idx)
            
            # 6. 构建返回结果（与 generate_sql_by_CoT 中的结构相同）
            result_signals = []
            for idx in all_similar_indices:
                row = df.iloc[idx]
                
                signal_dict = {
                    "labels": ["Signal"],
                    "properties": {
                        "name": str(row["signal_name"]),
                        "signal_scale": str(row["signal_scale"]) if pd.notna(row["signal_scale"]) else "",
                        "signal_offset": str(row["signal_offset"]) if pd.notna(row["signal_offset"]) else "",
                        "signal_min": str(row["signal_min"]) if pd.notna(row["signal_min"]) else "",
                        "signal_max": str(row["signal_max"]) if pd.notna(row["signal_max"]) else "",
                        "signal_unit": str(row["signal_unit"]) if pd.notna(row["signal_unit"]) else "",
                        "signal_choices": str(row["signal_choices"]) if pd.notna(row["signal_choices"]) else "",
                        "description": str(row["inferred_signal_description"]) if pd.notna(row["inferred_signal_description"]) else "",
                        "msg_id": str(row.get("msg_id", "")) if "msg_id" in df.columns and pd.notna(row.get("msg_id")) else ""
                    }
                }
                result_signals.append(signal_dict)
            
            logger.info(f"成功找到 {len(result_signals)} 个相似信号")
            return result_signals
            
        except Exception as e:
            logger.error(f"搜索额外信号失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []
    
    def generate_sql_by_CoT(
        self, 
        query: str, 
        retry_times: int = 5,
        signal_info: List[Dict[str, any]] = None,
        concurrent: bool = True
    ) -> List[Dict[str, any]]: 
        """
        使用链式思维生成SQL
        
        Args:
            query: 用户输入的查询
            retry_times: 重复调用LLM的次数，默认为5次
            signal_info: 信号信息列表（可选）。如果提供，则使用该信号列表；
                        如果为 None，则从文件中加载信号信息
            concurrent: 是否并发调用 LLM，多次重试并发执行；默认 True。False 时串行执行。
            
        Returns:
            包含所有生成结果的列表，每个元素是一个结果字典
        """
        # 1. 读取配置
        sql_generate_config = self.config.get("sql_generate", {})
        cot_config = sql_generate_config.get("SQL_Generate_With_Decomposation_By_CoT", {})
        
        # 获取温度参数和输出路径
        temperature = cot_config.get("temperature", 0.7)
        sql_csv_path = cot_config.get("sql_csv_path", "data/output/sql_generation_with_decomposition_by_cot.csv")
        
        # 2. 获取或加载信号信息
        if signal_info is None:
            # 从文件中加载
            signals = self._load_signals_from_file(query)
        else:
            # 使用传入的信号信息
            signals = signal_info
            logger.info(f"使用传入的信号信息，共 {len(signals)} 个信号")
        
        # 3. 格式化信号信息为 prompt 文本
        formatted_signal_info = self._format_signals_for_prompt(signals)
        
        # 4. 获取参考示例（调用 pick_examples）
        example_results = self.pick_examples(query, top_k=3)
        
        # 格式化示例为 JSON，便于 LLM 按结构理解
        examples_list = []
        for i, example in enumerate(example_results, 1):
            examples_list.append({
                "id": i,
                "similarity": float(example.get("similarity", 0.0)),
                "query": str(example.get("query", "")),
                "true_sql": str(example.get("true_sql", ""))
            })
        # 紧凑但可读的 JSON；若无示例则给空数组
        examples = json.dumps(examples_list if examples_list else [], ensure_ascii=False, indent=2)
        
        # 5. 调用 LLM 生成 SQL（重复 retry_times 次）
        logger.info(f"开始使用 CoT 生成 SQL，查询: {query[:50]}..., 将调用 {retry_times} 次")
        
        all_results = []

        if concurrent:
            # 并发执行多次尝试
            async def _runner():
                async def _run_attempt(attempt_idx: int):
                    try:
                        logger.info(f"(async) 第 {attempt_idx + 1}/{retry_times} 次调用 LLM...")
                        result = await self.llm_client.async_llm_sql_generate_by_CoT(
                            query=query,
                            signal_info=formatted_signal_info,
                            examples=examples,
                            temperature=temperature
                        )
                        result["attempt"] = attempt_idx + 1
                        logger.info(f"(async) 第 {attempt_idx + 1} 次调用成功")
                        return result
                    except Exception as e:
                        logger.error(f"(async) 第 {attempt_idx + 1} 次生成 SQL 失败: {e}")
                        return {
                            "attempt": attempt_idx + 1,
                            "error": str(e),
                            "is_enough_info": False,
                            "additional_signals": [],
                            "relevant_signals": [],
                            "steps": [],
                            "final_sql": "",
                            "explanation": f"生成失败: {str(e)}"
                        }
                tasks = [_run_attempt(i) for i in range(retry_times)]
                return await _asyncio.gather(*tasks)

            try:
                all_results = _asyncio.run(_runner())
            except Exception as e:
                logger.error(f"异步批次调用失败，回退到同步串行: {e}")
                concurrent = False  # 回退到串行

        if not concurrent:
            # 串行同步执行
            for attempt in range(retry_times):
                try:
                    logger.info(f"第 {attempt + 1}/{retry_times} 次调用 LLM...")
                    result = self.llm_client.llm_sql_generate_by_CoT(
                        query=query,
                        signal_info=formatted_signal_info,
                        examples=examples,
                        temperature=temperature
                    )
                    result["attempt"] = attempt + 1
                    all_results.append(result)
                    logger.info(f"第 {attempt + 1} 次调用成功")
                except Exception as e:
                    logger.error(f"第 {attempt + 1} 次生成 SQL 失败: {e}")
                    all_results.append({
                        "attempt": attempt + 1,
                        "error": str(e),
                        "is_enough_info": False,
                        "additional_signals": [],
                        "relevant_signals": [],
                        "steps": [],
                        "final_sql": "",
                        "explanation": f"生成失败: {str(e)}"
                    })
        
        logger.info(f"完成 {retry_times} 次调用，成功 {sum(1 for r in all_results if 'error' not in r)} 次")
        
        # 6. 保存所有结果到 CSV
        self._save_results_to_csv(query, all_results, sql_csv_path)
        
        return all_results
    
    @staticmethod
    def check_info_sufficiency(results: List[Dict[str, any]]) -> bool:
        """
        检查信息充分性，统计多次调用结果中 is_enough_info 的值
        
        Args:
            results: generate_sql_by_CoT() 返回的结果列表
            
        Returns:
            bool: 如果 is_enough_info=True 的数量 > is_enough_info=False 的数量，返回 True，否则返回 False
        """
        if not results:
            logger.warning("结果列表为空，返回 False")
            return False
        
        # 统计 True 和 False 的数量
        true_count = sum(1 for r in results if r.get("is_enough_info") is True)
        false_count = sum(1 for r in results if r.get("is_enough_info") is False)
        
        # 记录统计信息
        logger.info(f"信息充分性统计: True={true_count}, False={false_count}, 总数={len(results)}")
        
        # True 数量大于 False 数量则返回 True
        result = true_count > false_count
        logger.info(f"信息充分性判断结果: {result}")
        
        return result
    
    def _load_signal_details_from_graph(self, signal_names: List[str], graph_csv_path: str = None) -> List[Dict[str, any]]:
        """
        从 graph.csv 中加载指定信号的详细信息
        
        Args:
            signal_names: 信号名称列表
            graph_csv_path: graph.csv 的路径，如果为 None 则使用默认路径
            
        Returns:
            信号列表，格式与 generate_sql_by_CoT() 中的 signal 结构相同
        """
        if not signal_names:
            logger.warning("signal_names 为空，返回空列表")
            return []
        
        # 确定 graph.csv 路径
        if graph_csv_path is None:
            graph_csv_path = "data/input/graph.csv"
        
        if not os.path.exists(graph_csv_path):
            logger.error(f"graph.csv 不存在: {graph_csv_path}")
            return []
        
        try:
            # 读取 graph.csv
            logger.info(f"正在从 {graph_csv_path} 加载信号详情...")
            df = pd.read_csv(graph_csv_path)
            
            # 筛选出指定的信号
            signals_df = df[df['signal_name'].isin(signal_names)]
            
            if signals_df.empty:
                logger.warning(f"未在 graph.csv 中找到指定的信号: {signal_names}")
                return []
            
            # 构建信号列表
            result_signals = []
            for _, row in signals_df.iterrows():
                signal_dict = {
                    "labels": ["Signal"],
                    "properties": {
                        "name": str(row["signal_name"]) if pd.notna(row["signal_name"]) else "",
                        "msg_id": str(row["msg_id"]) if pd.notna(row["msg_id"]) else "",
                        "description": str(row["inferred_signal_description"]) if pd.notna(row["inferred_signal_description"]) else str(row.get("signal_comment", "")),
                        "signal_scale": str(row["signal_scale"]) if pd.notna(row["signal_scale"]) else "",
                        "signal_offset": str(row["signal_offset"]) if pd.notna(row["signal_offset"]) else "",
                        "signal_min": str(row["signal_min"]) if pd.notna(row["signal_min"]) else "",
                        "signal_max": str(row["signal_max"]) if pd.notna(row["signal_max"]) else "",
                        "signal_unit": str(row["signal_unit"]) if pd.notna(row["signal_unit"]) else "",
                        "signal_choices": str(row["signal_choices"]) if pd.notna(row["signal_choices"]) else ""
                    }
                }
                result_signals.append(signal_dict)
            
            logger.info(f"成功从 graph.csv 加载 {len(result_signals)} 个信号的详情")
            return result_signals
            
        except Exception as e:
            logger.error(f"从 graph.csv 加载信号详情失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []
    
    def iterative_sql_generation(
        self,
        query: str,
        retry_times: int = 5,
        max_iterations: int = 3,
        top_k_additional: int = 10
    ) -> List[Dict[str, any]]:
        """
        迭代调用 SQL 生成，自动补充缺失的信号信息
        
        该方法会：
        1. 检查已存在的迭代文件，从最后一次迭代继续
        2. 首次调用 generate_sql_by_CoT 生成 SQL（如果文件不存在）
        3. 检查信息充分性：
           - 对于 check_info_sufficiency() 为 True 的结果，直接保留
           - 对于 check_info_sufficiency() 为 False 的结果：
             a) 从 additional_signals 中搜索相似信号
             b) 从 graph.csv 加载 relevant_signals 的详细信息
             c) 合并信号信息后重新生成 SQL
        4. 重复步骤 3，最多迭代 max_iterations 次
        5. 每次迭代的结果保存到带编号的文件（第1次无后缀，第2次起为 _iter2, _iter3 等）
        
        Args:
            query: 用户查询
            retry_times: 每次调用 LLM 的重试次数
            max_iterations: 最大迭代次数（默认3次）
            top_k_additional: 搜索 additional_signals 时返回的 top_k 数量
            
        Returns:
            最终的生成结果列表
        """
        logger.info(f"=" * 80)
        logger.info(f"开始迭代 SQL 生成，查询: {query[:50]}...")
        logger.info(f"最大迭代次数: {max_iterations}, 每次重试: {retry_times} 次")
        logger.info(f"=" * 80)
        
        # 获取基础输出文件路径
        sql_generate_config = self.config.get("sql_generate", {})
        cot_config = sql_generate_config.get("SQL_Generate_With_Decomposation_By_CoT", {})
        base_csv_path = cot_config.get("sql_csv_path", "data/output/sql_generation_with_decomposition_by_cot.csv")
        
        # 辅助函数：生成带迭代编号的文件路径
        def get_iteration_csv_path(iteration_num: int) -> str:
            """
            生成带迭代编号的 CSV 文件路径
            
            Args:
                iteration_num: 迭代次数（1, 2, 3, ...）
                
            Returns:
                文件路径，第1次无后缀，第2次起添加 _iter2, _iter3 等
            """
            if iteration_num == 1:
                return base_csv_path
            else:
                # 在文件名后缀前插入 _iterN
                base_name = base_csv_path.rsplit('.', 1)[0]
                extension = base_csv_path.rsplit('.', 1)[1] if '.' in base_csv_path else 'csv'
                return f"{base_name}_iter{iteration_num}.{extension}"
        
        # 检查已存在的迭代文件，确定起始迭代次数
        starting_iteration = 1
        last_results = None
        
        logger.info(f"\n检查已存在的迭代文件...")
        for i in range(1, max_iterations + 1):
            csv_path = get_iteration_csv_path(i)
            if os.path.exists(csv_path):
                logger.info(f"  ✓ 发现第 {i} 次迭代的文件: {csv_path}")
                
                # 读取该迭代的结果
                try:
                    df = pd.read_csv(csv_path)
                    # 筛选当前查询的结果
                    query_results = df[df['query'] == query]
                    
                    if not query_results.empty:
                        logger.info(f"    - 该文件包含当前查询的 {len(query_results)} 条结果")
                        
                        # 重构结果列表
                        last_results = []
                        for _, row in query_results.iterrows():
                            result = {
                                "attempt": row.get("attempt", 0),
                                "is_enough_info": row.get("is_enough_info", False),
                                "additional_signals": json.loads(row.get("additional_signals", "[]")) if pd.notna(row.get("additional_signals")) else [],
                                "relevant_signals": json.loads(row.get("relevant_signals", "[]")) if pd.notna(row.get("relevant_signals")) else [],
                                "steps": json.loads(row.get("steps", "[]")) if pd.notna(row.get("steps")) else [],
                                "final_sql": row.get("final_sql", ""),
                                "explanation": row.get("explanation", ""),
                                "error": row.get("error", "")
                            }
                            last_results.append(result)
                        
                        starting_iteration = i + 1
                    else:
                        logger.info(f"    - 该文件不包含当前查询的结果")
                        break
                except Exception as e:
                    logger.warning(f"    - 读取文件失败: {e}")
                    break
            else:
                logger.info(f"  ✗ 第 {i} 次迭代的文件不存在")
                break
        
        # 确定从哪次迭代开始
        if starting_iteration > 1:
            logger.info(f"\n{'=' * 80}")
            logger.info(f"发现已有 {starting_iteration - 1} 次迭代的结果")
            logger.info(f"将从第 {starting_iteration} 次迭代继续")
            logger.info(f"{'=' * 80}")
            current_results = last_results
        else:
            logger.info(f"\n{'=' * 80}")
            logger.info(f"未发现已有的迭代结果，从第 1 次迭代开始")
            logger.info(f"{'=' * 80}")
            current_results = None
        
        # 如果已达到最大迭代次数
        if starting_iteration > max_iterations:
            logger.info(f"\n已达到最大迭代次数 {max_iterations}，返回最后一次的结果")
            return current_results
        
        iteration_results = {}  # 存储每次迭代的结果
        
        # 执行迭代生成
        for iteration in range(starting_iteration, max_iterations + 1):
            logger.info(f"\n{'=' * 80}")
            logger.info(f"第 {iteration} 次迭代")
            logger.info(f"{'=' * 80}")
            
            # 获取当前迭代的输出文件路径
            current_csv_path = get_iteration_csv_path(iteration)
            logger.info(f"输出文件: {current_csv_path}")
            
            # 第一次迭代或者没有之前的结果
            if current_results is None:
                logger.info(f"初次生成 SQL（从文件加载信号）")
                
                # 临时修改配置中的输出路径
                original_csv_path = cot_config.get("sql_csv_path")
                cot_config["sql_csv_path"] = current_csv_path
                
                current_results = self.generate_sql_by_CoT(
                    query=query,
                    retry_times=retry_times,
                    signal_info=None  # 从文件加载
                )
                
                # 恢复原始配置
                cot_config["sql_csv_path"] = original_csv_path
                
                iteration_results[iteration] = current_results
            else:
                # 检查信息充分性
                is_sufficient = self.check_info_sufficiency(current_results)
                
                if is_sufficient:
                    logger.info(f"✅ 信息充分性检查通过，复制结果到当前迭代文件")
                    
                    # 即使信息充分，也要保存到当前迭代文件，保持数据连续性
                    original_csv_path = cot_config.get("sql_csv_path")
                    cot_config["sql_csv_path"] = current_csv_path
                    
                    # 直接保存当前结果
                    self._save_results_to_csv(query, current_results, current_csv_path)
                    
                    cot_config["sql_csv_path"] = original_csv_path
                    iteration_results[iteration] = current_results
                    
                    # Scheme A: 不提前结束，继续生成后续占位迭代文件
                    logger.info(f"结果已保存（信息充分），按照 Scheme A 继续后续迭代以产生完整迭代文件集")
                    continue
                
                logger.info(f"⚠️ 信息不足，准备补充信号信息...")
                
                # 收集所有需要补充的信号
                all_additional_signals = []
                all_relevant_signals = []
                
                for result in current_results:
                    if not result.get("is_enough_info", False):
                        # 收集 additional_signals
                        additional = result.get("additional_signals", [])
                        if additional:
                            all_additional_signals.extend(additional)
                        
                        # 收集 relevant_signals
                        relevant = result.get("relevant_signals", [])
                        if relevant:
                            all_relevant_signals.extend(relevant)
                
                # 去重
                unique_additional = []
                seen_names = set()
                for signal in all_additional_signals:
                    name = signal.get("name", "")
                    if name and name not in seen_names:
                        unique_additional.append(signal)
                        seen_names.add(name)
                
                # 处理 relevant_signals 去重：LLM 返回的可能是字符串列表或包含 name/properties.name 的字典列表
                def _extract_signal_name(item):
                    if isinstance(item, str):
                        return item.strip()
                    if isinstance(item, dict):
                        # 直接有 'name'
                        if 'name' in item and isinstance(item['name'], str):
                            return item['name'].strip()
                        # 嵌套在 properties 中
                        props = item.get('properties', {}) if isinstance(item.get('properties'), dict) else {}
                        name = props.get('name')
                        if isinstance(name, str):
                            return name.strip()
                    return None

                _relevant_names_seen = set()
                unique_relevant = []  # 传递给后续 _load_signal_details_from_graph (期望名称列表)
                for _raw_item in all_relevant_signals:
                    sig_name = _extract_signal_name(_raw_item)
                    if not sig_name:
                        continue
                    if sig_name not in _relevant_names_seen:
                        _relevant_names_seen.add(sig_name)
                        unique_relevant.append(sig_name)

                if all_relevant_signals and not unique_relevant:
                    logger.warning("relevant_signals 提供了数据但无法解析到任何名称，原始条目示例: %s", str(all_relevant_signals[:3]))
                logger.debug(f"解析并去重后的相关信号名称: {unique_relevant}")
                
                logger.info(f"需要补充的信号数量: {len(unique_additional)}")
                logger.info(f"需要加载详情的相关信号数量: {len(unique_relevant)}")
                
                # 搜索 additional_signals 的相似信号
                supplemental_signals = []
                
                if unique_additional:
                    logger.info(f"正在搜索 {len(unique_additional)} 个额外信号...")
                    searched_signals = self.search_additional_signals(
                        additional_signals=unique_additional,
                        top_k=top_k_additional
                    )
                    supplemental_signals.extend(searched_signals)
                    logger.info(f"搜索到 {len(searched_signals)} 个相似信号")
                
                # 从 graph.csv 加载 relevant_signals 的详细信息
                if unique_relevant:
                    logger.info(f"正在从 graph.csv 加载 {len(unique_relevant)} 个相关信号的详情...")
                    relevant_details = self._load_signal_details_from_graph(unique_relevant)
                    supplemental_signals.extend(relevant_details)
                    logger.info(f"加载了 {len(relevant_details)} 个信号的详情")
                
                # 如果没有补充信号，结束迭代
                if not supplemental_signals:
                    logger.warning("未找到任何补充信号，结束迭代")
                    break
                
                # 去重补充信号
                unique_supplemental = []
                seen_signal_names = set()
                for signal in supplemental_signals:
                    signal_name = signal.get("properties", {}).get("name", "")
                    if signal_name and signal_name not in seen_signal_names:
                        unique_supplemental.append(signal)
                        seen_signal_names.add(signal_name)
                
                logger.info(f"去重后，共有 {len(unique_supplemental)} 个补充信号")
                
                # 临时修改配置中的输出路径
                original_csv_path = cot_config.get("sql_csv_path")
                cot_config["sql_csv_path"] = current_csv_path
                
                # 使用补充的信号重新生成 SQL
                logger.info(f"使用补充信号重新生成 SQL...")
                current_results = self.generate_sql_by_CoT(
                    query=query,
                    retry_times=retry_times,
                    signal_info=unique_supplemental
                )
                
                # 恢复原始配置
                cot_config["sql_csv_path"] = original_csv_path
                
                iteration_results[iteration] = current_results
        
        # 返回最后一次迭代的结果
        final_results = current_results
        
        logger.info(f"\n{'=' * 80}")
        logger.info(f"迭代完成")
        logger.info(f"  - 起始迭代: 第 {starting_iteration} 次")
        logger.info(f"  - 执行了: {len(iteration_results)} 次新迭代")
        logger.info(f"  - 最终结果: {len(final_results)} 条记录")
        logger.info(f"  - 信息充分性: {self.check_info_sufficiency(final_results)}")
        logger.info(f"{'=' * 80}\n")
        
        return final_results
    
    def _save_results_to_csv(self, query: str, results: List[Dict[str, any]], csv_path: str):
        """
        将多次生成的结果保存到 CSV 文件
        
        Args:
            query: 用户查询
            results: LLM 返回的结果字典列表
            csv_path: CSV 文件路径
        """
        try:
            # 确保输出目录存在
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            
            # 准备所有数据行
            rows_data = []
            for result in results:
                row_data = {
                    "query": query,
                    "attempt": result.get("attempt", 0),
                    "is_enough_info": result.get("is_enough_info", False),
                    "additional_signals": json.dumps(result.get("additional_signals", []), ensure_ascii=False),
                    "relevant_signals": json.dumps(result.get("relevant_signals", []), ensure_ascii=False),
                    "steps": json.dumps(result.get("steps", []), ensure_ascii=False),
                    "final_sql": result.get("final_sql", ""),
                    "explanation": result.get("explanation", ""),
                    "error": result.get("error", "")  # 如果有错误则记录
                }
                rows_data.append(row_data)
            
            # 创建 DataFrame
            df_new = pd.DataFrame(rows_data)
            
            # 如果文件已存在，追加数据
            if os.path.exists(csv_path):
                df_existing = pd.read_csv(csv_path)
                df_combined = pd.concat([df_existing, df_new], ignore_index=True)
                df_combined.to_csv(csv_path, index=False, encoding="utf-8-sig")
                logger.info(f"结果已追加到: {csv_path}，共添加 {len(rows_data)} 条记录")
            else:
                df_new.to_csv(csv_path, index=False, encoding="utf-8-sig")
                logger.info(f"结果已保存到新文件: {csv_path}，共 {len(rows_data)} 条记录")
                
        except Exception as e:
            logger.error(f"保存结果到 CSV 失败: {e}")
            raise