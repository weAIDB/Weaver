from src.Models import LLMClient
from src.utils import Neo4jHandler
from src.utils.debug_log import logger
from typing import List, Dict, Any
import json
import asyncio

class SemanticEnhance:
    def __init__(self, llm_client: LLMClient, neo4j: Neo4jHandler, config):
        """
        初始化SemanticEnhance类
        
        参数:
            llm_client: LLM客户端
            neo4j: Neo4j数据库连接
            config: 配置信息
        """
        self.llm_client = llm_client
        self.neo4j = neo4j
        self.config = config
    async def semantic_enhance(self, label: str, source_labels: list) -> None:
        """
        对指定label的节点进行语义增强
        
        参数:
            label: 需要增强的节点标签
            source_labels: 提供上下文信息的相连节点标签列表
        """
        logger.info(f"开始对标签为'{label}'的节点进行语义增强，使用标签为{source_labels}的相连节点作为上下文")
        
        # 查找所有指定label的节点
        target_nodes = self._get_nodes_by_label(label)
        logger.info(f"找到{len(target_nodes)}个标签为'{label}'的节点")
        
        # 对每个节点进行异步处理
        tasks = []
        for node in target_nodes:
            try:
                task = asyncio.create_task(self._enhance_single_node(node, source_labels))
                tasks.append(task)
            except Exception as e:
                logger.error(f"创建增强节点{node.get('name', 'unknown')}的任务时发生错误: {str(e)}")
                continue
        
        # 等待所有任务完成
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        
        logger.info(f"语义增强完成")

    async def all_semantic_enhance(self, label_source_map: Dict[str, list]) -> None:
        """
        对多个标签的节点进行语义增强
        
        参数:
            label_source_map: 目标标签与相连标签列表的映射字典
        """
        tasks = []
        for label, source_labels in label_source_map.items():
            task = asyncio.create_task(self.semantic_enhance(label, source_labels))
            tasks.append(task)
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    
    def semantic_enhance(self, label: str, source_labels: list) -> None:
        """
        对指定label的节点进行语义增强
        
        参数:
            label: 需要增强的节点标签
            source_labels: 提供上下文信息的相连节点标签列表
        """
        logger.info(f"开始对标签为'{label}'的节点进行语义增强，使用标签为{source_labels}的相连节点作为上下文")
        
        # 查找所有指定label的节点
        target_nodes = self._get_nodes_by_label(label)
        logger.info(f"找到{len(target_nodes)}个标签为'{label}'的节点")
        
        # 对每个节点进行处理
        for node in target_nodes:
            try:
                self._enhance_single_node(node, source_labels)
            except Exception as e:
                logger.error(f"增强节点{node.get('name', 'unknown')}时发生错误: {str(e)}")
                continue
        
        logger.info(f"语义增强完成")

    def all_semantic_enhance(self, label_source_map: Dict[str, list]) -> None:
        """
        对多个标签的节点进行语义增强
        
        参数:
            label_source_map: 目标标签与相连标签列表的映射字典
        """
        for label, source_labels in label_source_map.items():
            self.semantic_enhance(label, source_labels)
    
    def _get_nodes_by_label(self, label: str) -> List[Dict[str, Any]]:
        """
        根据标签查找所有节点
        
        参数:
            label: 节点标签
            
        返回:
            节点列表
        """
        query = f"""
        MATCH (n:{label})
        RETURN n
        """
        
        # 使用 Neo4jHandler 的 run_query 方法
        result_nodes = self.neo4j.run_query(query)
        
        # 转换为所需格式，添加id字段
        nodes = []
        for node_dict in result_nodes:
            # Neo4jHandler 返回的格式: {"elementId": ..., "labels": [...], "properties": {...}}
            node_data = node_dict["properties"].copy()
            node_data["elementId"] = node_dict["elementId"]
            node_data["labels"] = node_dict["labels"]
            nodes.append(node_data)
        
    def _get_connected_nodes_info(self, node_element_id: str, source_labels: list) -> str:
        """
        获取指定节点直接相连的具有指定标签的节点信息
        
        参数:
            node_element_id: 目标节点的elementId
            source_labels: 相连节点的标签列表
            
        返回:
            格式化的相连节点信息字符串
        """
        all_connected_info = []
        
        for source_label in source_labels:
            query = f"""
            MATCH (target)-[*1]-(connected:{source_label})
            WHERE elementId(target) = $node_element_id
            RETURN '{source_label}' as label_type, connected.name as name, connected.description as description
            """
            
            with self.neo4j.driver.session() as session:
                result = session.run(query, node_element_id=node_element_id)
                
                for record in result:
                    label_type = record.get("label_type", "Unknown")
                    name = record.get("name", "Unknown")
                    description = record.get("description", "No description available")
                    all_connected_info.append(f"[{label_type}] Name: {name}, Description: {description}")
        
        if not all_connected_info:
            return "No connected nodes found with the specified labels."
        
        return "\n".join(all_connected_info)
    
    def _get_connected_nodes_info(self, node_element_id: str, source_labels: list) -> str:
        """
        获取指定节点直接相连的具有指定标签的节点信息
        
        参数:
            node_element_id: 目标节点的elementId
            source_labels: 相连节点的标签列表
            
        返回:
            格式化的相连节点信息字符串
        """
        all_connected_info = []
        
        for source_label in source_labels:
            query = f"""
            MATCH (target)-[*1]-(connected:{source_label})
            WHERE elementId(target) = $node_element_id
            RETURN '{source_label}' as label_type, connected.name as name, connected.description as description
            """
            
            with self.neo4j.driver.session() as session:
                result = session.run(query, node_element_id=node_element_id)
                
                for record in result:
                    label_type = record.get("label_type", "Unknown")
                    name = record.get("name", "Unknown")
                    description = record.get("description", "No description available")
                    all_connected_info.append(f"[{label_type}] Name: {name}, Description: {description}")
        
        if not all_connected_info:
            return "No connected nodes found with the specified labels."
        
        return "\n".join(all_connected_info)
    
    async def _enhance_single_node(self, node: Dict[str, Any], source_labels: list) -> None:
        """
        增强单个节点的描述
        
        参数:
            node: 目标节点
            source_labels: 提供上下文信息的相连节点标签列表
        """
        node_element_id = node["elementId"]
        current_description = node.get("description", "")
        node_name = node.get("name", "Unknown")
        
        logger.info(f"正在增强节点: {node_name}")
        
        # 获取相连节点信息
        connected_nodes_info = self._get_connected_nodes_info(node_element_id, source_labels)
        
        if connected_nodes_info == "No connected nodes found with the specified labels.":
            logger.warning(f"节点{node_name}没有找到标签为{source_labels}的相连节点，跳过增强")
            return
        
        # 使用异步LLM生成增强描述
        enhanced_result = await self._generate_enhanced_description_async(
            node.get("labels", ["Unknown"])[0] if node.get("labels") else "Unknown",
            current_description,
            connected_nodes_info
        )
        
        # 更新Neo4j中的描述
        if enhanced_result and "enhanced_description" in enhanced_result:
            enhanced_description = enhanced_result["enhanced_description"]
            self._update_node_description(node_element_id, enhanced_description)
            logger.info(f"成功更新节点{node_name}的描述")
        else:
            logger.error(f"LLM返回格式错误，无法更新节点{node_name}的描述")
    
    def _generate_enhanced_description(self, label: str, current_description: str, connected_nodes_info: str) -> Dict[str, Any]:
        """
        使用LLM生成增强描述（同步方法，保留兼容性）
        
        参数:
            label: 节点标签
            current_description: 当前描述
            connected_nodes_info: 相连节点信息
            
        返回:
            LLM生成的增强描述字典
        """
        try:
            result = self.llm_client.llm_semantic_description_enhance(
                label=label,
                current_description=current_description,
                connected_nodes_info=connected_nodes_info
            )
            return result
        except Exception as e:
            logger.error(f"LLM增强描述时发生错误: {str(e)}")
            return {}
    
    async def _generate_enhanced_description_async(self, label: str, current_description: str, connected_nodes_info: str) -> Dict[str, Any]:
        """
        使用异步LLM生成增强描述
        
        参数:
            label: 节点标签
            current_description: 当前描述
            connected_nodes_info: 相连节点信息
            
        返回:
            LLM生成的增强描述字典
        """
        try:
            import asyncio
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, self.llm_client.llm_semantic_description_enhance,
                                                label, current_description, connected_nodes_info)
            return result
        except Exception as e:
            logger.error(f"异步LLM增强描述时发生错误: {str(e)}")
            return {}
    
    def _update_node_description(self, node_element_id: str, enhanced_description: str) -> None:
        """
        更新Neo4j中节点的描述
        
        参数:
            node_element_id: 节点的elementId
            enhanced_description: 增强后的描述
        """
        query = """
        MATCH (n)
        WHERE elementId(n) = $node_element_id
        SET n.description = $description
        """
        
        # 使用 Neo4jHandler 的 run_write 方法
        self.neo4j.run_write(query, {
            "node_element_id": node_element_id,
            "description": enhanced_description
        })
