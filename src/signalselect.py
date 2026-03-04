from unittest import result
from regex import F
from requests import Response
from enum import Enum
from src.Models import LLMClient, EmbeddingGenerator
from src.SignalSelectModules import SignalSearcher
from src.utils import PromptLoader,ConfigLoader,Neo4jHandler,DebugLogger
from src.utils.debug_log import logger
import asyncio
import json
# from utils import JSONHandler




class SearchMethod(Enum):
    EMBEDDING = "embedding"
    STRING_MATCH = "string_match"
    N_HOP = "n_hop"
    EMBEDDING_STRING_MATCH = "embedding_string_match"
    CUSTOM = "custom"

class SignalSelector:
    """
    已遗弃
    """
    def __init__(self, neo4j_handler: Neo4jHandler, embedding_generator: EmbeddingGenerator, llm_client: LLMClient, config: dict[str, any]):


        self.query = None
        self.neo4j = neo4j_handler
        self.embedding_generator = embedding_generator
        self.llm_client = llm_client
        self.config = config
        self.signalsearcher = SignalSearcher(self.neo4j, self.embedding_generator, self.llm_client)
        self.max_concurrent_batches = self.config.get("llm").get("request_config").get("max_concurrent_batches")
        
    def main(self, query):
            self.query = query
            query_threshold = self.config.get("search_methods").get("embedding").get("threshold").get("query_threshold")
            keyword_threshold = self.config.get("search_methods").get("embedding").get("threshold").get("keyword_threshold")
            
            keywords = self.keywords_extract(self.query)

            data = {
                "Separation": "----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------",
                "phase": "keyword_extract",
                "query_keyword": self.query,
                "extracted_keywords": keywords,
            }
            logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = ["main","extracted_keywords"])

            nodes = []
            keyword_explanations = []
            for keyword in keywords:
                keyword_nodes = self.keyword_searcher(keyword, SearchMethod.EMBEDDING_STRING_MATCH, keyword_threshold)

                data = {
                    "phase": "original_keyword_search",
                    "query_keyword": keyword,
                    "keyword_nodes": keyword_nodes,
                }
                logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = "original_keyword_search")

                # 从neo4j中获取节点需要的属性
                # TODO: 现在是对每个keyword进行augment,要调用多次LLM，效率比较低，也许一次调用augment一个batch的keywords?

                if len(keyword_nodes) > 0:

                    # TODO:在内部的搜索需要输入的粒度更细
                    # TODO:内部词典搜索
                    
                    #这里的log在augment方法里
                    augment_nodes, explanation = self.get_augmented(keyword, keyword_threshold)
                    keyword_explanations.append(explanation)
                    keyword_nodes += augment_nodes
                    
                else:
                    #TODO: 有搜到和没搜到，后续处理的差异？
                    #augment方法中log了searchable keywords
                    augment_nodes, explanation = self.get_augmented(keyword, keyword_threshold)
                    keyword_explanations.append(explanation)
                    keyword_nodes += augment_nodes

                data = {
                    "phase": "keyword_augment",
                    "query_keyword": keyword,
                    "explanation": explanation,
                    "keyword_nodes": keyword_nodes,
                }
                logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = ["main", "keyword_augment"])

                nodes += keyword_nodes
                #TODO: Break为调试用，正式版本应删掉
                #break
            query_nodes = self.keyword_searcher(self.query, SearchMethod.EMBEDDING, query_threshold)

            data = {
                "phase": "query_related_nodes",
                "query": self.query,
                "query_nodes": query_nodes,
            }
            logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = ["main","query_related"])


            nodes += query_nodes
            nodes = list({node["elementId"]: node for node in nodes}.values())
            none_signal_nodes = self.get_none_signal_node(nodes)
            nhop_nodes = self.get_signals_from_none_signal_node_by_n_hop(none_signal_nodes, 1)

            # logger.info(f"nhop nodes: {nhop_nodes}")
            nodes += nhop_nodes
            nodes = self.delete_none_signal_node(nodes)
            nodes = list({node["elementId"]: node for node in nodes}.values())


            #TODO: filter应该把explanation也加上？
            #TODO: 蔚来内部词典查到的东西也放在 filter里？ 
            #TODO: Filter的Prompt需要调整，相关的输入也要进行调整，需要语义加强，放松筛选的要求

            nodes = asyncio.run(self.node_filter(nodes, 100, self.max_concurrent_batches))

            data = {
                "phase": "before_pre_check",
                "nodes": nodes,
            }
            logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = ["main","before_pre_check"])

            #TODO: 上面蔚来内部词典查到的东西加在pre-check里
            response = self.check(nodes)

            data = {
                "phase": "pre_check_response",
                "query": self.query,
                "response": response,
            }
            logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = ["main","pre_check"])



            if response["is_signal_missing"]:
                missing_signals = response.get("missing_signals", [])

                data = {
                    "phase": "pre_check_missed_signals",
                    "missing_signals": missing_signals,
                }
                logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = ["main","pre_check"])

                searched_missing_nodes = []

                for missing_signal in missing_signals:
                    searched_nodes = self.keyword_searcher(missing_signal["description"], SearchMethod.EMBEDDING, query_threshold) 
                    searched_missing_nodes += searched_nodes

                data = {
                    "phase": "pre_check_missed_signals_searched",
                    "searched_nodes": searched_missing_nodes,
                }
                logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = ["main","pre_check"])

                nodes += searched_missing_nodes

                nhop_nodes = self.get_signals_from_none_signal_node_by_n_hop(self.get_none_signal_node(nodes), 1)
                nodes += nhop_nodes
                nodes = self.delete_none_signal_node(nodes)
                nodes = list({node["elementId"]: node for node in nodes}.values())

            data = {
                "phase": "final_signals",
                "query": self.query,
                "final_nodes_count": len(nodes),
                "final_nodes": nodes,
            }
            logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = ["main","final_signals"])

            return nodes

    def check(self, nodes):
        """检查信号是否缺失"""
        # 实现检查逻辑
        return self.llm_client.llm_check_signals(self.query, nodes)

    def get_original_query_related_signals(self, threshold:float):
        """获取原始查询相关信号, **不要用，直接用keyword searcher**"""
        # 实现原始查询相关信号获取逻辑
        return self.keyword_searcher(self.query, SearchMethod.EMBEDDING, threshold)

    def get_augmented_then_filter_signals(self, keyword, threshold:float):

        """获取增强后的关键词并筛选节点"""
        result = self.keyword_augment(keyword)
        #
        explanation = result["explanation"]
        searchable_keywords = result["searchable_keywords"]
        augment_nodes = []
        for searchable_keyword in searchable_keywords:
            augment_nodes += self.keyword_searcher(searchable_keyword, SearchMethod.EMBEDDING_STRING_MATCH, threshold)
        unique_nodes = list({node["elementId"]: node for node in augment_nodes}.values())
        fillterd_nodes = asyncio.run(self.node_filter(unique_nodes, 100 , self.max_concurrent_batches))

        return fillterd_nodes, explanation

    def get_augmented(self, keyword, threshold:float):
        result = self.keyword_augment(keyword)
        #
        explanation = result.get("explanation")
        searchable_keywords = result.get("searchable_keywords")
        data = {
            "phase": "keyword_augment",
            "query_keyword": keyword,
            "explanation": explanation,
            "searchable_keywords": searchable_keywords,
        }
        logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = ["main", "keyword_augment"])
        augment_nodes = []
        for searchable_keyword in searchable_keywords:
            augment_nodes += self.keyword_searcher(searchable_keyword, SearchMethod.EMBEDDING_STRING_MATCH, threshold)
        unique_nodes = list({node["elementId"]: node for node in augment_nodes}.values())
        return unique_nodes, explanation

    def keyword_augment(self, keyword):
        """根据关键词补充相关信号"""
        # 实现关键词补充逻辑
        searchable_keywords = self.llm_client.llm_keyword_explanation_augmentation(self.query, keyword)
        return searchable_keywords
    def keywords_extract(self, query):
        """从LLM响应中提取关键词"""
        # 实现关键词提取逻辑
        keywords = self.llm_client.llm_keywords_extraction(query)
        return keywords["keywords"]

    def keyword_searcher(self, keyword, searchmethod:SearchMethod, threshold:float = 0.5, n_hop:int = 1):
        """根据关键词搜索相关信号"""
        # 实现关键词搜索逻辑
        if searchmethod == SearchMethod.EMBEDDING:
            nodes = self.signalsearcher.embedding_similarity_search(keyword, threshold)
        elif searchmethod == SearchMethod.STRING_MATCH:
            nodes = self.signalsearcher.string_match_search(keyword)
        elif searchmethod == SearchMethod.N_HOP:
            nodes = self.signalsearcher.n_hop_search(keyword, n_hop)
        elif searchmethod == SearchMethod.EMBEDDING_STRING_MATCH:
            nodes = self.signalsearcher.embedding_similarity_and_string_match_search(keyword, threshold)
        elif searchmethod == SearchMethod.CUSTOM:
            nodes = self.signalsearcher.custom_search(keyword)
        unique_nodes = list({node["elementId"]: node for node in nodes}.values())
        unique_nodes = self.get_llm_needed_information_from_neo4j_nodes(unique_nodes)
        return unique_nodes
    async def node_filter(self, nodes, batch_size=100, max_concurrent_batches=5):
        filtered_nodes_name = await self.llm_client.llm_filter_async(nodes, self.query, batch_size, max_concurrent_batches)
        relevant_nodes = filtered_nodes_name["relevant_signals"]
        irrelevant_nodes = filtered_nodes_name["irrelevant_signals"]

        data = {
            "phase": "node_filter",
            "query": self.query,
            "relevant_nodes": relevant_nodes,
            "irrelevant_nodes": irrelevant_nodes,
        }
        logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = "filter_nodes")

        result = []
        for node_name in relevant_nodes:
            node_info = self.get_info_from_neo4j_by_name(node_name)
            if node_info:
                result += node_info
        return result
    def get_none_signal_node(self, nodes):
        """获取无信号节点"""
        # 实现无信号节点获取逻辑
        result = [item for item in nodes if 'Signal' not in item['labels']]
        return result
    def delete_none_signal_node(self, nodes):
        """删除无信号节点"""
        # 实现无信号节点删除逻辑
        result = [item for item in nodes if 'Signal' in item['labels']]
        return result
    def get_signals_from_none_signal_node_by_n_hop(self, nodes, n):
        """根据无信号节点获取相关信号"""
        # 实现无信号节点相关信号获取逻辑
        result = []
        for node in nodes:
            signals = self.keyword_searcher(node["elementId"], SearchMethod.N_HOP, 0, n)
            # signals = self.signalsearcher.n_hop_search(node["elementId"], n)
            data = {
                "phase": "n_hop",
                "query": self.query,
                "original_node": node,
                "signals": signals,
            }
            logger.info(json.dumps(data, ensure_ascii=False, indent=2), logger_names = "n_hop")
            result += signals 
        # 从neo4j中获取节点需要的属性
        # result = self.get_llm_needed_information_from_neo4j_nodes(result)
        return result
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
    def get_info_from_neo4j_by_name(self, node_name):
        """从Neo4j中根据节点名称获取节点信息"""
        query = """
            MATCH (n)
            WHERE n.name = $name
            RETURN n
        """
        params = {"name": node_name}
        results = self.neo4j.run_query(query, params)
        results = self.get_llm_needed_information_from_neo4j_nodes(results)
        # print(results)
        if results and len(results) > 0:
            return [results[0]]
        return None
