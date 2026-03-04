from __future__ import annotations

import os
import re
import unicodedata
import json
from typing import List, Optional, Self, Union, Dict, Any
from enum import Enum

import pandas as pd
import numpy as np
import chardet

from src.utils.debug_log import logger
from src.Models import LLMClient, EmbeddingGenerator
from src.utils import Neo4jHandler, DataReader
from src.SignalSelectModules import SignalSearcher

class SignalParser:
    """
    提供从数据文件中加载为 DataFrame 的能力。

    - 主要支持 .xlsx（可指定工作表与列名，默认第一行为列名）
    - 对文本文件（.csv/.tsv/.txt）会自动检测编码后读入
    """
    def __init__(self, config : dict, llm: LLMClient, embedding_generator: EmbeddingGenerator, neo4j : Neo4jHandler) -> None:
        self.config = config
        self.llm = llm
        self.embedding_generator = embedding_generator
        self.neo4j = neo4j
        self.keyword_searcher=SignalSearcher(neo4j, embedding_generator, llm, config)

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

    def main(self, query:str) -> str:
        """执行完整流程：解析查询 -> 相似度搜索 -> 连接遍历 -> 保存最终结果。

        - 解析并保存 LLM 结果，文件名使用当前 query
        - 调用相似度搜索并得到每个实体的最优匹配
        - 基于最优匹配做 1-hop/2-hop 的连接遍历获取所有 Signal
        - 将结果保存为以 query 为名的 JSON 文件，路径来自 config.signal_parse.results

        Returns:
            最终结果文件路径
        """
        search_mode = self.config.get("signal_parse", {}).get("search_mode", "name_description")
        # 1) 解析查询并保存（文件名=query）
        parsed = self.parse_query(query, filename=query)
        print("Parse Complete!\n")

        # 2) 相似度搜索（取各实体最优匹配）
        best_matches = self.search_related_nodes(parsed, mode=search_mode)
        logger.info(f"相似度搜索完成，找到 {len(best_matches)} 个实体匹配")
        logger.debug(f"best_matches 内容: {json.dumps(best_matches, ensure_ascii=False, indent=2)}")
        print("Search Complete!\n")
        
        # 3) 正则匹配 query 中的信号名称
        regex_matched_signals = self.regex_match_signals(query)
        if regex_matched_signals:
            logger.info(f"正则匹配到 {len(regex_matched_signals)} 个信号")
            print(f"Regex Matched {len(regex_matched_signals)} Signals!\n")
        else:
            logger.info("正则匹配未找到信号")

        # 4) 连接遍历，收集 Signal 节点
        signals = self.get_connected_nodes(best_matches)
        logger.info(f"图遍历收集到 {len(signals)} 个信号")
        print(f"Signals Retrieved: {len(signals)}!\n")
        
        # 5) 合并正则匹配的信号（去重）
        # 使用 elementId 去重
        seen_ids = set()
        all_signals = []
        
        # 先添加图遍历收集的信号
        for sig in signals:
            sig_id = sig.get("elementId")
            if sig_id and sig_id not in seen_ids:
                seen_ids.add(sig_id)
                all_signals.append(sig)
        
        # 再添加正则匹配的信号
        for sig in regex_matched_signals:
            sig_id = sig.get("elementId")
            if sig_id and sig_id not in seen_ids:
                seen_ids.add(sig_id)
                all_signals.append(sig)
        
        logger.info(f"总共收集到 {len(all_signals)} 个信号（图遍历: {len(signals)}, 正则匹配: {len(regex_matched_signals)}, 去重后: {len(all_signals)}）")

        # 6) 清洗属性并保存到 results 目录
        # 输出路径
        results_dir = self.config.get("signal_parse", {}).get("results", "data/output/batch_results/results")
        os.makedirs(results_dir, exist_ok=True)
        out_file = os.path.join(results_dir, f"{self._sanitize_filename(query)}.json")

        cleaned_signals = []
        for node in all_signals:  # 使用合并后的 all_signals
            properties = dict(node.get("properties", {}))
            # 移除包含 embedding 的属性与 id 字段
            properties = {k: v for k, v in properties.items() if (k.lower() != 'id' and 'embedding' not in k.lower())}
            cleaned_signals.append({
                "labels": node.get("labels", []),
                "properties": properties,
            })

        payload = {
            "query": query,
            "signals": cleaned_signals,
            "statistics": {
                "total_signals": len(all_signals),
                "graph_traversal_signals": len(signals),
                "regex_matched_signals": len(regex_matched_signals),
                "unique_signals": len(all_signals)
            }
        }

        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        logger.info(f"最终结果已保存: {out_file}")
        return out_file
    @staticmethod
    def _detect_encoding(file_path: str, sample_size: int = 4096) -> str:
        """自动探测文本文件编码，失败时退回 utf-8。

        Args:
            file_path: 文件路径
            sample_size: 探测采样字节数

        Returns:
            探测到的编码字符串
        """
        try:
            with open(file_path, "rb") as f:
                raw = f.read(sample_size)
            result = chardet.detect(raw)
            encoding = result.get("encoding") or "utf-8"
            return encoding
        except Exception:
            return "utf-8"

    @classmethod
    def read(
        cls,
        file_path: str,
        sheet: Union[str, int] = 0,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """读取数据文件为 DataFrame。

        优先满足 .xlsx 读取需求：
        - 可通过 sheet 指定工作表（名称或索引）
        - 可通过 columns 指定读取的列名（假设第一行为列名）

        对文本文件将自动检测编码后读取。

        Args:
            file_path: 文件路径
            sheet: 工作表名称或索引（仅对 Excel 有效），默认 0
            columns: 需读取的列名列表，默认读取全部

        Returns:
            pandas.DataFrame
        """
        ext = os.path.splitext(file_path)[1].lower()

        if ext in {".xlsx", ".xlsm"}:
            logger.info(f"读取 Excel: {file_path}, sheet={sheet}, columns={columns}")
            # 假设第一行为列名：header=0
            df = pd.read_excel(
                file_path,
                sheet_name=sheet,
                usecols=columns,
                header=0,
                engine="openpyxl",
            )
            return df

        if ext in {".csv", ".tsv", ".txt"}:
            encoding = cls._detect_encoding(file_path)
            sep = "," if ext == ".csv" else "\t" if ext == ".tsv" else None
            logger.info(
                f"读取文本: {file_path}, encoding={encoding}, sep={'\\t' if sep=='\t' else sep}, columns={columns}"
            )
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                sep=sep,
                header=0,
                usecols=columns,
            )
            return df

        raise ValueError(f"不支持的文件类型: {ext}")

    def parse_query(self, query: str, filename: str) -> dict:
        """调用 LLM 解析查询并保存结果为指定文件名的 JSON，返回结构化结果。

        在调用 LLM 前，先通过 embedding 搜索与 query 语义相似度 top50 的 Function 和 Component 节点作为参考信息。

        Args:
            query: 待解析的查询文本
            filename: 保存文件名（若不含扩展名将自动补充为 .json）
        """
        # 1. 通过 embedding 搜索相关的 Function 和 Component 节点
        # 获取配置参数
        parse_config = self.config.get("signal_parse", {})
        search_top_k = parse_config.get("parse_search_top_k", 50)
        search_threshold = parse_config.get("parse_search_threshold", 0.3)
        
        # 一次性搜索 Function 和 Component 节点（在所有匹配的 label 中统一排序 top_k）
        related_nodes = self.keyword_searcher.embedding_similarity_search(
            query=query,
            threshold=search_threshold,
            top_k=search_top_k,
            embedding_property="name_description_embedding",
            labels=["Function", "Component"],
            return_scores=True
        )
        
        # 2. 按 label 分类节点
        function_nodes = []
        component_nodes = []
        for item in related_nodes:
            node = item.get("node", {})
            labels = node.get("labels", [])
            if "Function" in labels:
                function_nodes.append(item)
            elif "Component" in labels:
                component_nodes.append(item)
        
        # 3. 构建 info 字符串，包含相关节点信息
        info_parts = []
        
        if function_nodes:
            info_parts.append("Related Functions from knowledge base:")
            for i, item in enumerate(function_nodes[:10], 1):  # 只展示前10个避免过长
                node = item.get("node", {})
                props = node.get("properties", {})
                name = props.get("name", "Unknown")
                desc = props.get("description", "")
                similarity = item.get("similarity", 0.0)
                info_parts.append(f"{i}. {name} (similarity: {similarity:.3f})")
                if desc:
                    info_parts.append(f"   Description: {desc}")
        
        if component_nodes:
            info_parts.append("\nRelated Components from knowledge base:")
            for i, item in enumerate(component_nodes[:10], 1):  # 只展示前10个避免过长
                node = item.get("node", {})
                props = node.get("properties", {})
                name = props.get("name", "Unknown")
                desc = props.get("description", "")
                similarity = item.get("similarity", 0.0)
                info_parts.append(f"{i}. {name} (similarity: {similarity:.3f})")
                if desc:
                    info_parts.append(f"   Description: {desc}")
        
        info = "\n".join(info_parts) if info_parts else "No related nodes found in knowledge base."
        
        # 4. 调用 LLM 进行解析，传入 info
        logger.info(f"为查询提供了 {len(function_nodes)} 个 Function 和 {len(component_nodes)} 个 Component 作为参考")
        result = self.llm.llm_query_parse(query, info)
        
        # 5. 保存结果
        self.save_llm_result(result, filename)
        return result
    
    def save_llm_result(self, data: dict, filename: str) -> str:
        """将传入的字典保存为指定文件名的 JSON，并返回保存路径。

        保存目录来自配置 `signal_parse.llm_results_save_dir`。

        Args:
            data: 需要保存的数据
            filename: 文件名（若不含扩展名将自动补充为 .json）
        """
        save_dir = (
            self.config.get("signal_parse", {}).get("llm_results_save_dir", "data/output/batch_results")
        )
        os.makedirs(save_dir, exist_ok=True)

        # 清洗文件名并统一 .json 扩展名
        base, _ = os.path.splitext(filename)
        safe_base = self._sanitize_filename(base or filename)
        filename = f"{safe_base}.json"

        file_path = os.path.join(save_dir, filename)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"LLM 结果已保存: {file_path}")
        return file_path
    
    class EntityTextMode(Enum):
        NAME = "name"
        DESCRIPTION = "description"
        NAME_DESCRIPTION = "name_description"

    def search_related_nodes(
        self,
        parsed_query_result: Dict[str, Any],
        mode: "SignalParser.EntityTextMode" = None,
        threshold: Optional[float] = None,
        top_k: Optional[int] = None,
        return_top_n: Optional[int] = None,
    ) -> Dict[str, Any]:
        """基于解析结果中的 related_entities 进行 embedding 相似度搜索，并保存结果为 JSON，同时返回每个查询的最佳匹配。

        - 输入字典应符合 prompt.yaml -> query_parse -> user 示例的结构。
        - mode 决定使用 name/description/两者拼接 作为查询文本；并映射到对应的 embedding 属性名：
          name -> name_embedding，description -> description_embedding，name+description -> name_description_embedding。
        - 结果以 JSON 写入 config.signal_parse.similarity_results_save_path。
        - 返回值为 {entity_key: [{"label": label, "elementId": element_id, "similarity": score}, ...]}
          如果 return_top_n=1（默认），则返回 {entity_key: {"label": label, "elementId": element_id}}（保持向后兼容）

        Args:
            parsed_query_result: LLM 解析结果
            mode: 搜索模式
            threshold: 相似度阈值
            top_k: 搜索时返回的最大结果数
            return_top_n: 返回 top-n 个匹配结果，None 或 1 表示只返回最优匹配（向后兼容）
        """

        # 读取默认阈值与 top_k
        embedding_cfg = (self.config.get("search_methods", {}) or {}).get("embedding", {})
        if threshold is None:
            threshold = ((embedding_cfg.get("threshold", {}) or {}).get("keyword_threshold", 0.5))
        if top_k is None:
            top_k = embedding_cfg.get("top_k", 20)
        if return_top_n is None:
            return_top_n = self.config.get("signal_parse", {}).get("return_top_n", 2)

        # 选择模式与对应的 embedding 属性
        if mode is None:
            mode = self.EntityTextMode.NAME
        
        # 处理字符串模式转换为枚举（兼容配置文件）
        if isinstance(mode, str):
            mode_map = {
                "name": self.EntityTextMode.NAME,
                "description": self.EntityTextMode.DESCRIPTION,
                "name_description": self.EntityTextMode.NAME_DESCRIPTION,
            }
            mode = mode_map.get(mode.lower(), self.EntityTextMode.NAME)
        
        property_map = {
            self.EntityTextMode.NAME: ("name", "name_embedding"),
            self.EntityTextMode.DESCRIPTION: ("description", "description_embedding"),
            self.EntityTextMode.NAME_DESCRIPTION: ("name_description", "name_description_embedding"),
        }
        _, embedding_property = property_map[mode]

        # 解析 related_entities（兼容多种 JSON 结构）
        # 情况1: related_entities 在顶层
        # 情况2: related_entities 在 result 下
        # 情况3: result 存在但 related_entities 在顶层（优先检查顶层）
        related_entities = parsed_query_result.get("related_entities", [])
        if not related_entities:
            # 如果顶层没有，尝试从 result 下获取
            container = parsed_query_result.get("result", {})
            related_entities = container.get("related_entities", [])
        
        related_entities = related_entities or []  # 确保不是 None
        
        logger.info(f"search_related_nodes 开始，解析到 {len(related_entities)} 个实体")
        if len(related_entities) == 0:
            logger.warning(f"  警告: 未找到 related_entities，请检查 LLM 结果 JSON 结构")

        output: Dict[str, Any] = {}
        best_match_summary: Dict[str, Any] = {}

        for entity in related_entities:
            entity_name = str(entity.get("name", "")).strip()
            entity_desc = str(entity.get("description", "")).strip()

            if mode == self.EntityTextMode.NAME:
                query_text = entity_name
            elif mode == self.EntityTextMode.DESCRIPTION:
                query_text = entity_desc
            else:
                query_text = f"{entity_name}. {entity_desc}".strip(". ")

            if not query_text:
                continue

            # 搜索相似节点
            # 传入 label 过滤（首字母大写）
            entity_label = str(entity.get("label", "")).strip()
            labels_filter = [entity_label.capitalize()] if entity_label else None

            results = self.keyword_searcher.embedding_similarity_search(
                query_text,
                threshold=threshold,
                top_k=top_k,
                embedding_property=embedding_property,
                labels=labels_filter,
                return_scores=True,
            )
            
            logger.debug(f"  实体 '{entity_name}' (label={entity_label}) 搜索到 {len(results)} 个相似节点")

            # 直接使用已计算的相似度分数，避免重复计算
            matches = []
            nodes = []
            for item in results:
                node = item.get("node")
                sim = float(item.get("similarity", 0.0))
                if not node:
                    continue
                nodes.append(node)
                node_name = node.get("properties", {}).get("name")
                node_desc = (
                    node.get("properties", {}).get("signal_desc")
                    or node.get("properties", {}).get("description")
                )
                matches.append(
                    {
                        "labels": node.get("labels", []),
                        "name": node_name,
                        "description": node_desc,
                        "similarity": sim,
                    }
                )

            key = entity_name or f"{entity.get('label','Entity')}"
            output[key] = {
                "related_entity": {"name": entity_name, "description": entity_desc},
                "embedding_property": embedding_property,
                "query_text": query_text,
                "matches": matches,
            }

            # 记录该实体的 top-n 最优匹配（列表已按相似度排序）
            if nodes:
                # 获取 top-n 个节点
                top_n_nodes = nodes[:return_top_n]
                logger.debug(f"  实体 '{entity_name}' 选取 top-{return_top_n} 个节点作为最优匹配")
                
                if return_top_n == 1:
                    # 向后兼容：返回单个最佳匹配的旧格式
                    top_node = top_n_nodes[0]
                    node_labels = top_node.get("labels", []) or []
                    top_label = node_labels[0] if isinstance(node_labels, list) and node_labels else node_labels
                    best_match_summary[key] = {
                        "label": top_label,
                        "elementId": top_node.get("elementId"),
                    }
                else:
                    # 新格式：返回 top-n 个匹配结果的列表
                    top_matches = []
                    for i, node in enumerate(top_n_nodes):
                        node_labels = node.get("labels", []) or []
                        node_label = node_labels[0] if isinstance(node_labels, list) and node_labels else node_labels
                        top_matches.append({
                            "label": node_label,
                            "elementId": node.get("elementId"),
                            "similarity": float(results[i].get("similarity", 0.0)),
                        })
                    best_match_summary[key] = top_matches

        # 保存结果到指定路径
        save_path_config = (
            self.config.get("signal_parse", {}).get("similarity_results_save_path", "data/output/batch_results/embedding_search")
        )
        # 若配置为目录或无扩展名，则存到目录下的 results.json
        if os.path.isdir(save_path_config) or not os.path.splitext(save_path_config)[1]:
            os.makedirs(save_path_config, exist_ok=True)
            file_path = os.path.join(save_path_config, "results.json")
        else:
            os.makedirs(os.path.dirname(save_path_config) or ".", exist_ok=True)
            file_path = save_path_config

        existing: Dict[str, Any] = {}
        if os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    existing = json.load(f) or {}
            except Exception:
                existing = {}
        existing.update(output)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

        logger.info(f"相似度搜索结果已保存: {file_path}")
        logger.info(f"search_related_nodes 完成，返回 {len(best_match_summary)} 个实体的最优匹配")
        return best_match_summary
    
    def regex_match_signals(self, query: str) -> List[Dict[str, Any]]:
        """通过正则表达式在 query 中匹配 graph.csv 中的 signal_name，返回匹配到的 Signal 节点。
        
        从 Neo4j 数据库中查询匹配的 Signal 节点，而不是直接从 CSV 读取，确保数据一致性。
        
        Args:
            query: 用户查询字符串
            
        Returns:
            List[Dict[str, Any]]: 匹配到的 Signal 节点列表（Neo4j 节点格式）
        """
        # 1. 从配置中获取 graph.csv 路径
        graph_csv_path = self.config.get('entity_extraction', {}).get('csv_path', 'data/input/graph.csv')
        
        # 2. 读取 graph.csv 获取所有 signal_name
        try:
            import pandas as pd
            df = pd.read_csv(graph_csv_path, encoding='utf-8')
            if 'signal_name' not in df.columns:
                logger.warning(f"graph.csv 中未找到 signal_name 列，跳过正则匹配")
                return []
            
            signal_names = df['signal_name'].dropna().unique().tolist()
            logger.info(f"从 {graph_csv_path} 读取了 {len(signal_names)} 个信号名称")
        except Exception as e:
            logger.error(f"读取 graph.csv 失败: {e}")
            return []
        
        # 3. 在 query 中匹配 signal_name（不区分大小写，支持部分匹配）
        matched_names = []
        query_lower = query.lower()
        
        for signal_name in signal_names:
            if not signal_name:
                continue
            signal_name_str = str(signal_name).strip()
            if not signal_name_str:
                continue
                
            # 使用正则表达式进行匹配（支持单词边界匹配）
            # 转义特殊字符，避免正则表达式错误
            escaped_name = re.escape(signal_name_str)
            pattern = r'\b' + escaped_name + r'\b'
            
            if re.search(pattern, query, re.IGNORECASE):
                matched_names.append(signal_name_str)
        
        if not matched_names:
            logger.info("query 中未通过正则匹配到任何信号名称")
            return []
        
        logger.info(f"正则匹配到 {len(matched_names)} 个信号名称: {matched_names[:10]}...")
        
        # 4. 从 Neo4j 查询这些 Signal 节点
        matched_signals = []
        for signal_name in matched_names:
            # 使用 Neo4j 查询获取完整的 Signal 节点信息
            # 注意：run_query() 期望返回的变量名为 'n'
            query_cypher = """
            MATCH (n:Signal {name: $signal_name})
            RETURN n
            """
            results = self.neo4j.run_query(query_cypher, {"signal_name": signal_name})
            
            # run_query() 已经将节点转换为字典，直接添加
            matched_signals.extend(results)
        
        logger.info(f"从 Neo4j 查询到 {len(matched_signals)} 个匹配的 Signal 节点")
        return matched_signals
    def get_connected_nodes(self, best_match_summary: Dict[str, Any]) -> List[Dict[str, Any]]:
        """根据最优匹配结果，按要求遍历 1-hop 关联，返回所有的 Signal 节点。

        规则:
        - 若输入条目的 label 为 Function/Mode/System：
          先收集与其直接相连的Signal，然后收集直接相连的Component和Function，再收集这些Component和Function直接相连的Signal。
        - 若输入条目的 label 为 Component：
          1-hop 过滤为 Signal。

        Args:
            best_match_summary: 由 search_related_nodes 返回的结果
                旧格式: {key: {"label": label, "elementId": element_id}}
                新格式: {key: [{"label": label, "elementId": element_id, "similarity": score}, ...]}

        Returns:
            List[Dict[str, Any]]: 所有去重后的 Signal 节点（Neo4jHandler 返回的字典格式）
        """
        def filter_by_label(nodes: List[Dict[str, Any]], required_label: str) -> List[Dict[str, Any]]:
            filtered = []
            for n in nodes:
                labels = n.get("labels", []) or []
                if isinstance(labels, list) and required_label in labels:
                    filtered.append(n)
            return filtered

        def add_signals_to_collection(signals: List[Dict[str, Any]], collected_signals: List[Dict[str, Any]], seen_ids: set[str]):
            """将Signal节点添加到收集列表中，避免重复"""
            for sig in signals:
                sig_id = sig.get("elementId")
                if sig_id and sig_id not in seen_ids:
                    seen_ids.add(sig_id)
                    collected_signals.append(sig)

        collected_signals: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        logger.debug(f"get_connected_nodes 输入: {len(best_match_summary)} 个实体")
        
        for key, value in best_match_summary.items():
            # 处理两种格式：旧格式（单个字典）和新格式（列表）
            matches = [value] if isinstance(value, dict) and "elementId" in value else value
            
            if not isinstance(matches, list):
                logger.warning(f"实体 {key} 的 value 不是列表也不是字典: {type(value)}")
                continue
            
            logger.debug(f"处理实体 {key}，匹配节点数: {len(matches)}")
            
            # 遍历所有匹配的节点
            for info in matches:
                label = info.get("label")
                start_id = info.get("elementId")
                if not start_id or not label:
                    logger.warning(f"实体 {key} 的匹配节点缺少 label 或 elementId: {info}")
                    continue

                logger.debug(f"  处理节点 {label} ({start_id})")
                
                if label in ("Function", "Mode", "System"):
                    # 获取1-hop连接的所有节点
                    first_hop = self.keyword_searcher.n_hop_search(start_id, 1)
                    logger.debug(f"    1-hop 连接节点数: {len(first_hop)}")
                    
                    # 1. 先收集直接相连的Signal
                    direct_signals = filter_by_label(first_hop, "Signal")
                    logger.debug(f"    直接相连的 Signal 数: {len(direct_signals)}")
                    add_signals_to_collection(direct_signals, collected_signals, seen_ids)
                    
                    # 2. 收集直接相连的Component和Function
                    components = filter_by_label(first_hop, "Component")
                    functions = filter_by_label(first_hop, "Function")
                    logger.debug(f"    直接相连的 Component 数: {len(components)}, Function 数: {len(functions)}")
                    
                    # 3. 对每个Component和Function，收集其直接相连的Signal
                    for node in components + functions:
                        node_id = node.get("elementId")
                        if not node_id:
                            continue
                        second_hop = self.keyword_searcher.n_hop_search(node_id, 1)
                        node_signals = filter_by_label(second_hop, "Signal")
                        logger.debug(f"      2-hop Signal 数 (通过 {node.get('labels', [])[0] if node.get('labels') else 'Unknown'}): {len(node_signals)}")
                        add_signals_to_collection(node_signals, collected_signals, seen_ids)
                        
                elif label == "Component":
                    first_hop = self.keyword_searcher.n_hop_search(start_id, 1)
                    logger.debug(f"    1-hop 连接节点数: {len(first_hop)}")
                    signals = filter_by_label(first_hop, "Signal")
                    logger.debug(f"    筛选出的 Signal 数: {len(signals)}")
                    add_signals_to_collection(signals, collected_signals, seen_ids)
                else:
                    logger.warning(f"  未知的 label 类型: {label}，跳过")

        logger.info(f"get_connected_nodes 完成，共收集 {len(collected_signals)} 个去重后的 Signal")
        return collected_signals

    def debug_main_from_step2(self, query: str) -> str:
        """调试函数：从第二步开始执行 main() 流程，跳过 LLM 解析步骤。
        
        用于排查每一步的可能问题，不重新调用 LLM，而是直接读取已有的 LLM 解析结果。
        根据 query 自动推导 LLM 结果文件路径（与 save_llm_result() 逻辑一致）。
        
        Args:
            query: 用户查询字符串（用于正则匹配、文件命名和定位 LLM 结果）
            
        Returns:
            最终结果文件路径
        """
        # 根据 query 推导 LLM 结果文件路径（模仿 save_llm_result 的逻辑）
        save_dir = self.config.get("signal_parse", {}).get("llm_results_save_dir", "data/output/batch_results/llm_results")
        
        # 清洗文件名并统一 .json 扩展名（与 save_llm_result 保持一致）
        safe_base = self._sanitize_filename(query)
        llm_result_file = os.path.join(save_dir, f"{safe_base}.json")
        
        logger.info(f"=" * 100)
        logger.info(f"调试模式：从第二步开始执行")
        logger.info(f"Query: {query[:100]}...")
        logger.info(f"推导的 LLM 结果文件: {llm_result_file}")
        logger.info(f"=" * 100)
        
        # 1) 读取已有的 LLM 解析结果
        try:
            if not os.path.exists(llm_result_file):
                logger.error(f"✗ LLM 结果文件不存在: {llm_result_file}")
                raise FileNotFoundError(f"LLM 结果文件不存在，请先运行 main() 或检查文件路径: {llm_result_file}")
            
            with open(llm_result_file, 'r', encoding='utf-8') as f:
                parsed = json.load(f)
            logger.info(f"✓ 成功加载 LLM 结果文件")
            
            # 提取 related_entities 信息
            container = parsed.get("result", parsed)
            related_entities = container.get("related_entities", []) or []
            logger.info(f"  - 解析到 {len(related_entities)} 个实体")
            for entity in related_entities:
                logger.info(f"    * {entity.get('label')}: {entity.get('name')}")
        except FileNotFoundError as e:
            logger.error(f"✗ {e}")
            raise
        except Exception as e:
            logger.error(f"✗ 加载 LLM 结果文件失败: {e}")
            raise
        
        print(f"\n{'='*80}")
        print(f"Debug Mode: Starting from Step 2")
        print(f"LLM Result File: {llm_result_file}")
        print(f"{'='*80}\n")
        
        # 2) 相似度搜索（取各实体最优匹配）
        search_mode = self.config.get("signal_parse", {}).get("search_mode", "name_description")
        logger.info(f"\n【步骤 2】相似度搜索")
        logger.info(f"  - 搜索模式: {search_mode}")
        
        best_matches = self.search_related_nodes(parsed, mode=search_mode)
        logger.info(f"  - 结果: 找到 {len(best_matches)} 个实体匹配")
        
        # 详细记录每个实体的匹配结果
        for entity_key, match_value in best_matches.items():
            if isinstance(match_value, list):
                logger.info(f"    * {entity_key}: {len(match_value)} 个匹配")
                for i, m in enumerate(match_value[:3], 1):  # 只显示前3个
                    logger.info(f"      {i}. {m.get('label')} (similarity: {m.get('similarity', 0):.3f})")
            else:
                logger.info(f"    * {entity_key}: {match_value.get('label')} ({match_value.get('elementId', 'N/A')[:20]}...)")
        
        print(f"Step 2 Complete: Found {len(best_matches)} entity matches\n")
        
        # 3) 正则匹配 query 中的信号名称
        logger.info(f"\n【步骤 3】正则匹配")
        regex_matched_signals = self.regex_match_signals(query)
        logger.info(f"  - 结果: 匹配到 {len(regex_matched_signals)} 个信号")
        
        if regex_matched_signals:
            signal_names = [sig.get("properties", {}).get("name", "Unknown") for sig in regex_matched_signals[:5]]
            logger.info(f"    示例: {signal_names}")
            print(f"Step 3 Complete: Regex matched {len(regex_matched_signals)} signals\n")
        else:
            logger.warning(f"    警告: 正则匹配未找到任何信号")
            print(f"Step 3 Complete: No signals matched by regex\n")
        
        # 4) 连接遍历，收集 Signal 节点
        logger.info(f"\n【步骤 4】图遍历")
        signals = self.get_connected_nodes(best_matches)
        logger.info(f"  - 结果: 收集到 {len(signals)} 个信号")
        
        if signals:
            signal_names = [sig.get("properties", {}).get("name", "Unknown") for sig in signals[:5]]
            logger.info(f"    示例: {signal_names}")
            print(f"Step 4 Complete: Graph traversal found {len(signals)} signals\n")
        else:
            logger.warning(f"    警告: 图遍历未找到任何信号")
            print(f"Step 4 Complete: No signals found by graph traversal\n")
        
        # # 4.5) Fallback: 当图遍历和正则匹配都失败时，使用关键词搜索
        # fallback_signals = []
        # if len(signals) == 0 and len(regex_matched_signals) == 0:
        #     logger.warning(f"\n【步骤 4.5】Fallback 搜索（图遍历和正则匹配都失败）")
        #     print("Step 4.5: Attempting fallback keyword search...\n")
            
        #     try:
        #         # 使用 embedding 和 string match 组合搜索
        #         keyword_results = self.keyword_searcher.embedding_similarity_and_string_match_search(
        #             query=query,
        #             threshold=0.2,  # 降低阈值以获取更多结果
        #             embedding_property="name_description_embedding"
        #         )
                
        #         # 只保留 Signal 类型的节点
        #         fallback_signals = [
        #             node for node in keyword_results 
        #             if "Signal" in node.get("labels", [])
        #         ]
                
        #         logger.info(f"  - 结果: Fallback 搜索找到 {len(fallback_signals)} 个信号")
        #         if fallback_signals:
        #             signal_names = [sig.get("properties", {}).get("name", "Unknown") for sig in fallback_signals[:5]]
        #             logger.info(f"    示例: {signal_names}")
        #         print(f"Step 4.5 Complete: Fallback found {len(fallback_signals)} signals\n")
        #     except Exception as e:
        #         logger.error(f"  - 错误: Fallback 搜索失败 - {e}")
        #         print(f"Step 4.5 Failed: {e}\n")
        
        # 5) 合并所有信号（去重）
        logger.info(f"\n【步骤 5】合并与去重")
        seen_ids = set()
        all_signals = []
        
        # 先添加图遍历收集的信号
        for sig in signals:
            sig_id = sig.get("elementId")
            if sig_id and sig_id not in seen_ids:
                seen_ids.add(sig_id)
                all_signals.append(sig)
        
        # 再添加正则匹配的信号
        for sig in regex_matched_signals:
            sig_id = sig.get("elementId")
            if sig_id and sig_id not in seen_ids:
                seen_ids.add(sig_id)
                all_signals.append(sig)
        
        # # 最后添加fallback搜索的信号
        # for sig in fallback_signals:
        #     sig_id = sig.get("elementId")
        #     if sig_id and sig_id not in seen_ids:
        #         seen_ids.add(sig_id)
        #         all_signals.append(sig)
        
        logger.info(f"  - 图遍历: {len(signals)} 个")
        logger.info(f"  - 正则匹配: {len(regex_matched_signals)} 个")
        # logger.info(f"  - Fallback: {len(fallback_signals)} 个")
        logger.info(f"  - 去重后总计: {len(all_signals)} 个")
        print(f"Step 5 Complete: Total {len(all_signals)} unique signals\n")
        
        # 6) 清洗属性并保存到 results 目录
        logger.info(f"\n【步骤 6】保存结果")
        results_dir = self.config.get("signal_parse", {}).get("results", "data/output/batch_results/signals")
        os.makedirs(results_dir, exist_ok=True)
        
        # 添加 debug 前缀以区分调试结果
        out_file = os.path.join(results_dir, f"DEBUG_{self._sanitize_filename(query)}.json")
        
        cleaned_signals = []
        for node in all_signals:
            properties = dict(node.get("properties", {}))
            # 移除包含 embedding 的属性与 id 字段
            properties = {k: v for k, v in properties.items() if (k.lower() != 'id' and 'embedding' not in k.lower())}
            cleaned_signals.append({
                "labels": node.get("labels", []),
                "properties": properties,
            })
        
        payload = {
            "debug_mode": True,
            "llm_result_file": llm_result_file,
            "query": query,
            "signals": cleaned_signals,
            "statistics": {
                "total_signals": len(all_signals),
                "graph_traversal_signals": len(signals),
                "regex_matched_signals": len(regex_matched_signals),
                # "fallback_signals": len(fallback_signals),
                "unique_signals": len(all_signals)
            }
        }
        
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        
        logger.info(f"  - 保存路径: {out_file}")
        logger.info(f"\n{'='*100}")
        logger.info(f"调试完成！")
        logger.info(f"{'='*100}\n")
        
        print(f"\n{'='*80}")
        print(f"Debug Complete!")
        print(f"Results saved to: {out_file}")
        print(f"Total signals: {len(all_signals)}")
        print(f"{'='*80}\n")
        
        return out_file


