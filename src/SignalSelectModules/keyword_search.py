from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from Levenshtein import distance as levenshtein_distance
from src.utils import ConfigLoader
from src.Models import EmbeddingGenerator, LLMClient
from src.utils import Neo4jHandler
import logging
import json
from datetime import datetime
from src.utils.debug_log import logger

class SignalSearcher:
    def __init__(self, neo4j_handler: Neo4jHandler, embedding_generator: EmbeddingGenerator =None, llm_client: LLMClient =None, config: dict = None):
        self.neo4j = neo4j_handler
        self.embedding_generator = embedding_generator
        self.llm_client = llm_client
        self.config = config
        # 缓存依据 (embedding_property, labels_key) 作为键
        self._embedding_nodes_cache: Dict[Any, List[Dict[str, Any]]] = {}

    def _get_all_embedding_nodes(self, embedding_property: str = "embedding", labels: Optional[List[str]] = None):
        """获取所有包含指定embedding属性的节点，可按label过滤
        
        Args:
            embedding_property: embedding属性名，默认为"embedding"
            labels: 仅选择这些label之一的节点；None表示不限制label
        """
        # 生成缓存键
        labels_key = tuple(sorted(labels)) if labels else None
        cache_key = (embedding_property, labels_key)
        if cache_key in self._embedding_nodes_cache:
            return self._embedding_nodes_cache[cache_key]

        if labels:
            query = (
                f"""
                MATCH (n)
                WHERE n.{embedding_property} IS NOT NULL
                  AND any(l IN $labels WHERE l IN labels(n))
                RETURN n
                """
            )
            params = {"labels": labels}
        else:
            query = f"MATCH (n) WHERE n.{embedding_property} IS NOT NULL RETURN n"
            params = None

        result = self.neo4j.run_query(query, params)
        self._embedding_nodes_cache[cache_key] = result
        return result
    def _log_similarity_search(self, query: str, nodes: List[Dict], similarities: List[float]):
        """记录相似度搜索的结果到日志"""
        from src.utils.debug_log import logger
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "results": [
                {
                    "node": {
                        #  "elementId": node["elementId"],
                         "labels": node["labels"],
                         "properties": {
                            "name": node["properties"]["name"],
                            "description": node.get("properties", {}).get("signal_desc") 
                                        or node.get("properties", {}).get("description") 
                                        or "[MISSING]",
                         }
                    },
                    "similarity": sim
                } for node, sim in zip(nodes, similarities)
            ]
        }
        logger.info(json.dumps(log_entry, ensure_ascii=False, indent=2), logger_names = "similarity")

    def embedding_similarity_search(self, query: str, threshold: float = 0.35, top_k: int = 20, embedding_property: str = "embedding", labels: Optional[List[str]] = None, return_scores: bool = False):
        """基于向量embedding的相似度搜索
        
        Args:
            query: 查询字符串
            threshold: 相似度阈值
            top_k: 返回结果数量
            embedding_property: Neo4j中存储embedding的属性名，默认为"embedding"
            labels: 仅在这些label的节点中进行相似度计算；None表示不限制label
            return_scores: 若为 True，返回 [{"node": node, "similarity": score}]；否则仅返回节点列表
        """
        #TODO: top_k未暴露在config中
        logger.debug(f"embedding_similarity_search 开始: query='{query[:50]}...', threshold={threshold}, top_k={top_k}, embedding_property={embedding_property}, labels={labels}")
        
        query_embedding = self.embedding_generator.get_embedding(query)
        if not isinstance(query_embedding, np.ndarray):
            query_embedding = np.array(query_embedding)
        nodes = self._get_all_embedding_nodes(embedding_property, labels=labels)
        
        logger.debug(f"  从数据库加载了 {len(nodes)} 个候选节点（包含 {embedding_property}）")
        similar_nodes = []
        similarities = []
        
        for node in nodes:
            # 检查节点是否包含指定的embedding属性
            if embedding_property not in node["properties"]:
                continue
                
            node_embedding = np.array(node["properties"][embedding_property])
            similarity = cosine_similarity(
                query_embedding.reshape(1, -1),
                node_embedding.reshape(1, -1)
            )[0][0]
            if similarity >= threshold:
                similar_nodes.append(node)
                similarities.append(similarity)

        logger.debug(f"  相似度计算完成，超过阈值 {threshold} 的节点数: {len(similar_nodes)}")
        
        # 根据相似度排序
        sorted_pairs = sorted(zip(similar_nodes, similarities), 
                            key=lambda x: x[1], 
                            reverse=True)
        
        # 分离排序后的节点和相似度
        if sorted_pairs:
            sorted_nodes, sorted_similarities = zip(*sorted_pairs)
            result_nodes = list(sorted_nodes)[:top_k]
            result_similarities = list(sorted_similarities)[:top_k]
        else:
            result_nodes = []
            result_similarities = []
        
        logger.debug(f"  返回 top-{top_k} 结果，实际返回 {len(result_nodes)} 个节点")
        
        # 记录日志
        self._log_similarity_search(str(query), result_nodes, result_similarities)

        if return_scores:
            results = [
                {"node": node, "similarity": sim}
                for node, sim in zip(result_nodes, result_similarities)
            ]
            logger.debug(f"embedding_similarity_search 完成，返回 {len(results)} 个结果（带相似度分数）")
            return results
        
        logger.debug(f"embedding_similarity_search 完成，返回 {len(result_nodes)} 个节点")
        return result_nodes

    def string_match_search(self, query: str) -> List[Dict[str, Any]]:
        """字符串精确匹配搜索"""
        result = self.neo4j.run_query(
            """MATCH (n) 
            WHERE (n.signal_desc CONTAINS $query OR n.description CONTAINS $query) 
            AND NOT 'Subsystem' IN labels(n) 
            RETURN n""",
            {"query": query}
        )
        #TODO: 暂时将string match结果过多，目前：4000,的情况直接丢弃
        if len(result) > 4000:
            return []
        
        data = {
            "query": query,
            "result_len": len(result),
            "nodes": self.get_llm_needed_information_from_neo4j_nodes(result)
        }
        logger.info(f"string match search result: {json.dumps(data, ensure_ascii=False, indent=2)}", logger_names = "string_search") 
        return result

    def edit_distance_search(self, query: str, max_distance: int = 3) -> List[Dict[str, Any]]:
        """基于编辑距离的模糊搜索"""
        #TODO: edit_distance未实现
        result = self.neo4j.run_query(
            "MATCH (n) WHERE NOT 'Subsystem' IN labels(n) RETURN n"
        )
        nodes = result
        similar_nodes = []
        for node in nodes:
            if "content" in node:
                dist = levenshtein_distance(query, node["content"])
                if dist <= max_distance:
                    similar_nodes.append(node)
        return similar_nodes 

    def n_hop_search(self, start_node_id: str, n_hops: int, target_label: Optional[str] = None) -> List[Dict[str, Any]]:
        """图数据库 n 跳搜索

        Args:
            start_node_id: 起始节点的 elementId
            n_hops: 跳数上限（1..n）
            target_label: 仅返回该 label 的节点；None 表示不限制 label
        """
        base = f"""
            MATCH (start) WHERE elementId(start) = $elementId
            MATCH path = (start)-[*1..{n_hops}]-(n)
            WHERE NOT 'Subsystem' IN labels(n)
        """
        if target_label:
            base += "\n            AND $target_label IN labels(n)\n"
        base += "            RETURN DISTINCT n\n        "

        params = {"elementId": start_node_id}
        if target_label:
            params["target_label"] = target_label

        result = self.neo4j.run_query(base, parameters=params)
        return result
    def embedding_similarity_and_string_match_search(self, query: str, threshold: float = 0.35, embedding_property: str = "embedding") -> List[Dict[str, Any]]:
        """基于embedding相似度和字符串匹配的搜索
        
        Args:
            query: 查询字符串
            threshold: 相似度阈值
            embedding_property: Neo4j中存储embedding的属性名，默认为"embedding"
        """
        # if search_config is None:
        #     search_config = self.config.get("search_methods", {})
        results = []
        if query is not None:
            # weight = search_config["embedding"].get("weight", 1.0)
            # threshold = search_config["embedding"].get("threshold", 0.8)
            embedding_results = self.embedding_similarity_search(query, threshold, embedding_property=embedding_property)

        string_results = self.string_match_search(query)
        results = embedding_results + string_results
        return results

    def combined_search(self, query: str, query_embedding: np.ndarray = None, search_config: Dict = None) -> List[Dict[str, Any]]:
        """组合多种搜索方法，根据配置的权重进行综合搜索"""
        #TODO: combined_search未实现
        if search_config is None:
            search_config = self.config.get("search_methods", {})
        results = {}
        final_scores = {}
        if search_config.get("string_match", {}).get("enabled", False):
            weight = search_config["string_match"].get("weight", 1.0)
            string_results = self.string_match_search(query)
            for node in string_results:
                results[node["identity"]] = node
                final_scores[node["identity"]] = final_scores.get(node["identity"], 0) + weight
        if search_config.get("embedding", {}).get("enabled", False) and query_embedding is not None:
            weight = search_config["embedding"].get("weight", 1.0)
            threshold = search_config["embedding"].get("threshold", 0.8)
            embedding_property = search_config["embedding"].get("embedding_property", "embedding")
            embedding_results = self.embedding_similarity_search(query_embedding, threshold, embedding_property=embedding_property)
            for node in embedding_results:
                results[node["identity"]] = node
                final_scores[node["identity"]] = final_scores.get(node["identity"], 0) + weight
        if search_config.get("edit_distance", {}).get("enabled", False):
            weight = search_config["edit_distance"].get("weight", 1.0)
            max_distance = search_config["edit_distance"].get("max_distance", 3)
            edit_results = self.edit_distance_search(query, max_distance)
            for node in edit_results:
                results[node["identity"]] = node
                final_scores[node["identity"]] = final_scores.get(node["identity"], 0) + weight
        sorted_results = sorted(
            [(node_id, score) for node_id, score in final_scores.items()],
            key=lambda x: x[1],
            reverse=True
        )
        return [results[node_id] for node_id, _ in sorted_results]

    @staticmethod
    def _node_to_dict(node):
        return {
            "elementId": node.element_id,
            "labels": list(node.labels),
            "properties": dict(node.items()),
        }
    # def _list_to_np_array(self, list):
    #     return np.array(list, dtype=np.float32)

    def get_llm_needed_information_from_neo4j_nodes(self, nodes):
        """从Neo4j节点中获取LLM所需信息（排除properties中的embedding属性）"""
        if isinstance(nodes, dict):
            nodes = [nodes]
        result = []
        for node in nodes:
            # 复制节点字典，避免修改原始数据
            node_data = {
                "elementId": node.get("elementId"),
                "labels": node.get("labels", []),
                "properties": {}
            }
            
            # 复制properties中除embedding外的所有属性
            properties = node.get("properties", {})
            for key, value in properties.items():
                if key != "embedding":
                    node_data["properties"][key] = value
            
            result.append(node_data)
        return result