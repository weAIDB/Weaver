from src.Models import EmbeddingGenerator
from src.utils import ConfigLoader
from src.utils import Neo4jHandler
from src.Models.llm_processing import LLMClient
from src.GraphBuilderModules import EntityExtract, EntityLinking, SemanticEnhance
from src.utils.debug_log import logger
import asyncio
import json
import os
import csv
import chardet
import re

class GraphBuilder:
    def __init__(self, neo4j_handler: Neo4jHandler, embedding_generator: EmbeddingGenerator, llm_client: LLMClient, config):
        self.neo4j = neo4j_handler
        self.embedding_generator = embedding_generator
        self.llm_client = llm_client
        self.entityextract = EntityExtract(self.llm_client, self.embedding_generator, config, self.neo4j)
        self.entitylinking = EntityLinking(config, self.llm_client, self.neo4j, self.embedding_generator)
        self.semanticenhance = SemanticEnhance(self.llm_client, self.neo4j, config)
        self.config = config
        
        # 状态管理文件路径
        self.state_file = self.config.get('state_file', 'data/process/graphbuild_state.json')
        self.max_retry_attempts = 3
    def load_state(self):
        """加载GraphBuilder状态"""
        try:
            if os.path.exists(self.state_file):
                with open(self.state_file, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                    logger.info(f"加载状态文件: {self.state_file}")
                    return state
        except Exception as e:
            logger.warning(f"加载状态文件失败: {str(e)}")
        
        # 返回默认状态
        return {
            "entity_extract_completed": False,
            "entities_deduplication_completed": False,
            "entities_embedding_deduplication_completed": False,
            "add_entities_to_graph_completed": False,
            "entity_linking_completed": False,
            "add_embeddings_completed": False,
            "add_link_completed": False,
            "semantic_enhance_completed": False,
            "last_updated": None
        }
    
    def save_state(self, state):
        """保存GraphBuilder状态"""
        try:
            import datetime
            state["last_updated"] = datetime.datetime.now().isoformat()
            
            os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
            with open(self.state_file, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            logger.info(f"保存状态文件: {self.state_file}")
        except Exception as e:
            logger.error(f"保存状态文件失败: {str(e)}")
    
    def main(self):
        """主流程，根据状态执行相应步骤"""
        state = self.load_state()
        logger.info("开始GraphBuilder主流程")
        
        try:
            # 步骤1: 实体提取（包含重试机制）
            if not state.get("entity_extract_completed", False):
                logger.info("开始实体提取流程")
                success = self.entity_extract_with_retry()
                if success:
                    state["entity_extract_completed"] = True
                    self.save_state(state)
                    logger.info("实体提取流程完成")
                else:
                    logger.error("实体提取流程失败，终止程序")
                    return False
            else:
                logger.info("实体提取流程已完成，跳过")
            
            # 步骤2: 实体去重
            if not state.get("entities_deduplication_completed", False):
                logger.info("开始实体去重")
                self.entities_deduplication()
                state["entities_deduplication_completed"] = True
                self.save_state(state)
                logger.info("实体去重完成")
            else:
                logger.info("实体去重已完成，跳过")

            # （可选）步骤2.5: 基于Embedding相似度的实体去重/归一化
            # 说明：
            # - 将实体的 name+description 生成 embedding，计算余弦相似度
            # - 当 similarity >= 0.90 时认为同一簇，统一归一到 canonical 的 name/description
            # - 不会减少行数（保留每个 signal 与实体的关系），只会把“相似实体”统一命名
            #
            # if not state.get("entities_embedding_deduplication_completed", False):
            #     logger.info("开始基于Embedding相似度的实体去重/归一化")
            #     dedup_csv = self.entities_embedding_similarity_deduplication(similarity_threshold=0.90)
            #     # 让后续 add_entities_to_graph / entity_linking 使用去重后的CSV
            #     if dedup_csv:
            #         self.config.setdefault('entity_linking', {})['csv_path'] = dedup_csv
            #     state["entities_embedding_deduplication_completed"] = True
            #     self.save_state(state)
            #     logger.info("基于Embedding相似度的实体去重/归一化完成")
            # else:
            #     logger.info("Embedding相似度实体去重已完成，跳过")
            
            # 步骤3: 将实体添加到图数据库
            if not state.get("add_entities_to_graph_completed", False):
                logger.info("开始将实体添加到图数据库")
                self.add_entities_to_graph()
                state["add_entities_to_graph_completed"] = True
                self.save_state(state)
                logger.info("实体添加到图数据库完成")
            else:
                logger.info("实体添加到图数据库已完成，跳过")
            
            # 步骤4: 实体链接（包含重试机制）
            if not state.get("entity_linking_completed", False):
                logger.info("开始实体链接流程")
                success = self.entity_linking_with_retry()
                if success:
                    # 只有实体链接成功后才执行图链接
                    self.add_link_to_neo4j()
                    state["entity_linking_completed"] = True
                    self.save_state(state)
                    logger.info("实体链接流程完成")
                else:
                    logger.error("实体链接流程失败，终止程序")
                    return False
            else:
                logger.info("实体链接已完成，跳过")
            
            # 步骤5: 添加嵌入
            if not state.get("add_embeddings_completed", False):
                logger.info("开始添加嵌入")
                self.add_embeddings_to_neo4j()
                state["add_embeddings_completed"] = True
                self.save_state(state)
                logger.info("添加嵌入完成")
            else:
                logger.info("添加嵌入已完成，跳过")
            
            # 步骤6: 添加link
            if not state.get("add_link_completed", False):
                logger.info("开始添加link")
                self.add_link_to_neo4j()
                state["add_link_completed"] = True
                self.save_state(state)
                logger.info("添加link完成")
            # # 步骤6: 语义增强 (未来可启用)
            # if not state.get("semantic_enhance_completed", False):
            #     logger.info("开始语义增强")
            #     asyncio.run(self.semantic_enhance_nodes())
            #     state["semantic_enhance_completed"] = True
            #     self.save_state(state)
            #     logger.info("语义增强完成")
            # else:
            #     logger.info("语义增强已完成，跳过")
            
            logger.info("GraphBuilder主流程全部完成")
            return True
            
        except Exception as e:
            logger.error(f"GraphBuilder主流程发生错误: {str(e)}")
            return False
        
    def entity_extract_with_retry(self):
        """
        带重试机制的实体提取流程
        """
        retry_count = 0
        first_run = True
        
        while retry_count <= self.max_retry_attempts:
            if retry_count == 0:
                logger.info("开始首次实体提取")
            else:
                logger.info(f"开始第{retry_count}次重试实体提取")
            
            # 执行实体提取 - 只在首次运行时执行
            if first_run:
                no_missing = self.entity_extract()
                first_run = False
            else:
                # 重试时直接检查遗漏信号，不再重新运行主提取流程
                sig_cfg = self.config.get('entity_extraction', {})
                processed_csv = sig_cfg.get('processed_output_csv', 'data/output/entity_extraction_processed.csv')
                missing_csv = sig_cfg.get('missing_output_csv', 'data/output/entity_extraction_missing.csv')
                no_missing = self.check_missing_signals(processed_csv, missing_csv)
            
            if no_missing:
                logger.info("实体提取完成，没有遗漏的信号")
                return True
            
            # 有遗漏的信号，需要重试
            logger.warning(f"发现遗漏的信号，准备重试 (尝试 {retry_count + 1}/{self.max_retry_attempts + 1})")
            
            if retry_count < self.max_retry_attempts:
                # 处理遗漏的信号
                self.process_missing_signals()
                retry_count += 1
            else:
                # 达到最大重试次数
                logger.error(f"已达到最大重试次数 ({self.max_retry_attempts + 1}), 仍有信号未处理")
                
                # 询问用户是否继续
                user_choice = self.ask_user_continue()
                if user_choice:
                    logger.info("用户选择继续，重置重试计数器")
                    retry_count = 0
                    continue
                else:
                    logger.info("用户选择退出程序")
                    return False
        
        return False
    
    def process_missing_signals(self):
        """
        处理遗漏的信号
        支持多次调用，具有去重和状态追踪功能
        """
        # 记录调用计数用于调试
        if not hasattr(self, '_missing_signals_call_count'):
            self._missing_signals_call_count = 0
        self._missing_signals_call_count += 1
        logger.info(f"process_missing_signals 第 {self._missing_signals_call_count} 次调用")
        
        sig_cfg = self.config.get('entity_extraction', {})
        missing_csv = sig_cfg.get('missing_output_csv', 'data/output/entity_extraction_missing.csv')
        processed_csv = sig_cfg.get('processed_output_csv', 'data/output/entity_extraction_processed.csv')

        if not os.path.exists(missing_csv):
            logger.warning("遗漏信号文件不存在")
            return
        
        # 读取遗漏的信号
        missing_signals = []
        with open(missing_csv, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                signal_name = row.get('signal_name')
                if signal_name:
                    missing_signals.append({'signal_name': signal_name.strip()})
        
        if not missing_signals:
            logger.info("没有遗漏的信号需要处理")
            return
        
        logger.info(f"开始处理 {len(missing_signals)} 个遗漏的信号")
        
        # 为遗漏的信号创建临时输入文件
        temp_input_csv = 'data/process/temp_missing_input.csv'
        os.makedirs(os.path.dirname(temp_input_csv), exist_ok=True)
        
        with open(temp_input_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['signal_name'])
            writer.writeheader()
            writer.writerows(missing_signals)
        
        # 使用EntityExtract处理遗漏的信号
        try:
            # 临时修改配置指向遗漏的信号文件，并使用独立的断点文件
            original_csv_path = self.config['entity_extraction']['csv_path']
            original_checkpoint_file = self.config['entity_extraction'].get('checkpoint_file', 'data/process/entity_extraction_checkpoint.json')
            
            # 为遗漏信号处理使用独立的断点文件
            temp_checkpoint_file = 'data/process/temp_missing_entity_extraction_checkpoint.json'
            
            # 临时修改配置
            self.config['entity_extraction']['csv_path'] = temp_input_csv
            self.config['entity_extraction']['checkpoint_file'] = temp_checkpoint_file
            
            # 确保临时断点文件不存在（从头开始处理）
            if os.path.exists(temp_checkpoint_file):
                os.remove(temp_checkpoint_file)
            
            # 处理遗漏的信号
            results_wrapper = asyncio.run(self.entityextract.async_batch_entity_extract())
            results = results_wrapper.get("entities", [])
            
            # 恢复原始配置
            self.config['entity_extraction']['csv_path'] = original_csv_path
            self.config['entity_extraction']['checkpoint_file'] = original_checkpoint_file
            
            # 清理临时断点文件
            if os.path.exists(temp_checkpoint_file):
                os.remove(temp_checkpoint_file)
            
            # 解析结果并追加到已处理文件
            new_processed_rows = []
            for resp in results:
                if not isinstance(resp, dict):
                    continue
                result_list = resp.get("result") or resp.get("results")
                if not isinstance(result_list, list):
                    continue
                for item in result_list:
                    signal_parsed = item.get("signal_parsed")
                    entities = item.get("entities", [])
                    if entities:
                        for ent in entities:
                            new_processed_rows.append({
                                "signal_parsed": signal_parsed,
                                "label": ent.get("label"),
                                "name": ent.get("name"),
                                "description": ent.get("description")
                            })
                    else:
                        new_processed_rows.append({
                            "signal_parsed": signal_parsed,
                            "label": None,
                            "name": None,
                            "description": None
                        })
            
            # 追加到已处理文件 - 使用去重逻辑避免重复数据
            if new_processed_rows:
                # 先读取现有数据，建立已存在的signal_parsed集合
                existing_signals = set()
                if os.path.exists(processed_csv):
                    try:
                        with open(processed_csv, 'r', encoding='utf-8', newline='') as f:
                            reader = csv.DictReader(f)
                            for row in reader:
                                signal_parsed = row.get('signal_parsed')
                                if signal_parsed:
                                    existing_signals.add(signal_parsed.strip())
                    except Exception as e:
                        logger.warning(f"读取现有processed文件失败: {str(e)}")
                
                # 过滤掉已存在的记录，避免重复
                unique_new_rows = []
                for row in new_processed_rows:
                    signal_parsed = row.get('signal_parsed', '').strip()
                    if signal_parsed and signal_parsed not in existing_signals:
                        unique_new_rows.append(row)
                        existing_signals.add(signal_parsed)  # 防止同批次内重复
                
                if unique_new_rows:
                    with open(processed_csv, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=["signal_parsed", "label", "name", "description"])
                        writer.writerows(unique_new_rows)
                    logger.info(f"已将 {len(unique_new_rows)} 条新处理的记录追加到 {processed_csv}")
                    logger.info(f"跳过了 {len(new_processed_rows) - len(unique_new_rows)} 条重复记录")
                else:
                    logger.info("本次处理的信号均已存在，无需追加新记录")
            
            # 清理临时文件
            if os.path.exists(temp_input_csv):
                os.remove(temp_input_csv)
            
        except Exception as e:
            logger.error(f"处理遗漏信号时发生错误: {str(e)}")
            # 恢复原始配置
            if 'original_csv_path' in locals():
                self.config['entity_extraction']['csv_path'] = original_csv_path
            if 'original_checkpoint_file' in locals():
                self.config['entity_extraction']['checkpoint_file'] = original_checkpoint_file
            
            # 清理临时文件，避免残留影响后续调用
            if 'temp_checkpoint_file' in locals() and os.path.exists(temp_checkpoint_file):
                try:
                    os.remove(temp_checkpoint_file)
                    logger.info(f"清理临时断点文件: {temp_checkpoint_file}")
                except Exception as cleanup_e:
                    logger.warning(f"清理临时断点文件失败: {str(cleanup_e)}")
            
            if 'temp_input_csv' in locals() and os.path.exists(temp_input_csv):
                try:
                    os.remove(temp_input_csv)
                    logger.info(f"清理临时输入文件: {temp_input_csv}")
                except Exception as cleanup_e:
                    logger.warning(f"清理临时输入文件失败: {str(cleanup_e)}")
    
    def ask_user_continue(self):
        """
        询问用户是否继续处理遗漏的信号
        """
        try:
            print("\n" + "="*50)
            print("检测到仍有信号未被LLM处理完成")
            print(f"已重试 {self.max_retry_attempts + 1} 次")
            print("="*50)
            
            while True:
                choice = input("是否继续重试3次? (y/n): ").strip().lower()
                if choice in ['y', 'yes', '是']:
                    return True
                elif choice in ['n', 'no', '否']:
                    return False
                else:
                    print("请输入 y/n")
        except KeyboardInterrupt:
            print("\n用户中断程序")
            return False
        except:
            print("输入错误，默认退出")
            return False
    
    def entity_linking_with_retry(self):
        """
        带重试机制的实体链接流程
        """
        retry_count = 0
        first_run = True
        
        while retry_count <= self.max_retry_attempts:
            if retry_count == 0:
                logger.info("开始首次实体链接")
            else:
                logger.info(f"开始第{retry_count}次重试实体链接")
            
            # 执行实体链接 - 只在首次运行时执行
            if first_run:
                success = self.entity_linking()
                if not success:
                    logger.error("实体链接执行失败")
                    return False
                first_run = False
            else:
                # 重试时直接检查遗漏实体，不再重新运行主链接流程
                logger.info("重试中：跳过主链接流程，直接检查遗漏实体")
                
            # 检查是否有遗漏的实体
            no_missing = self.check_missing_entities()
            
            if no_missing:
                logger.info("实体链接完成，没有遗漏的实体")
                return True
            
            # 有遗漏的实体，需要重试
            logger.warning(f"发现遗漏的实体，准备重试 (尝试 {retry_count + 1}/{self.max_retry_attempts + 1})")
            
            if retry_count < self.max_retry_attempts:
                # 处理遗漏的实体
                success = self.process_missing_entities()
                if not success:
                    logger.error("处理遗漏实体失败")
                    return False
                retry_count += 1
            else:
                # 达到最大重试次数
                logger.error(f"已达到最大重试次数 ({self.max_retry_attempts + 1}), 仍有实体未处理")
                
                # 询问用户是否继续
                user_choice = self.ask_user_continue_entity_linking()
                if user_choice:
                    logger.info("用户选择继续，重置重试计数器")
                    retry_count = 0
                    continue
                else:
                    logger.info("用户选择退出程序")
                    return False
        
        return False
    
    def check_missing_entities(self):
        """
        检查是否有遗漏的实体未被处理
        
        注意：现在直接使用async_batch_entity_linking生成的unprocessed文件
        避免重复的遗漏检测逻辑
        
        Returns:
            bool: True表示没有遗漏，False表示有遗漏
        """
        ent_config = self.config.get('entity_linking', {})
        
        # 直接检查async_batch_entity_linking生成的遗漏实体文件
        unprocessed_csv_path = ent_config.get('unprocessed_output_csv', 'data/output/entity_linking_unprocessed.csv')
        
        # 如果遗漏文件不存在，说明没有遗漏
        if not os.path.exists(unprocessed_csv_path):
            logger.info("没有遗漏实体文件，说明所有实体都已处理")
            return True
        
        # 检查遗漏文件是否为空
        try:
            with open(unprocessed_csv_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
                reader = csv.DictReader(f)
                unprocessed_count = sum(1 for _ in reader)
                
            if unprocessed_count == 0:
                logger.info("遗漏实体文件为空，所有实体都已处理")
                # 清理空的遗漏文件
                try:
                    os.remove(unprocessed_csv_path)
                except Exception:
                    pass
                return True
            else:
                logger.info(f"发现 {unprocessed_count} 个遗漏的实体")
                return False
                
        except Exception as e:
            logger.error(f"读取遗漏实体文件失败: {str(e)}")
            return False
    
    def process_missing_entities(self):
        """
        处理遗漏的实体
        简化版本：直接使用async_batch_entity_linking处理遗漏文件
        
        Returns:
            bool: 处理成功返回True，失败返回False
        """
        ent_config = self.config.get('entity_linking', {})
        unprocessed_csv_path = ent_config.get('unprocessed_output_csv', 'data/output/entity_linking_unprocessed.csv')
        
        # 检查遗漏文件是否存在
        if not os.path.exists(unprocessed_csv_path):
            logger.info("没有遗漏实体文件，无需处理")
            return True
        
        logger.info("开始处理遗漏的实体...")
        
        try:
            # 直接使用async_batch_entity_linking处理遗漏文件
            # 这会自动更新possible_components.csv并检测新的遗漏实体
            result = asyncio.run(self.entitylinking.async_batch_entity_linking(
                csv_path=unprocessed_csv_path
            ))
            
            if result:
                # 不删除unprocessed文件，让check_missing_entities()判断是否还有遗漏
                # async_batch_entity_linking会在处理完成后重新生成unprocessed文件
                # 如果还有未处理的实体，新的unprocessed文件会包含它们
                # 如果没有遗漏，check_missing_entities()会检测到空文件或无文件
                logger.info("遗漏实体处理完成")
                return True
            else:
                logger.error("遗漏实体处理失败")
                return False
                
        except Exception as e:
            logger.error(f"处理遗漏实体时发生异常: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def ask_user_continue_entity_linking(self):
        """
        询问用户是否继续处理遗漏的实体
        """
        try:
            print("\n" + "="*50)
            print("检测到仍有实体未被LLM链接处理完成")
            print(f"已重试 {self.max_retry_attempts + 1} 次")
            print("="*50)
            
            while True:
                choice = input("是否继续重试3次? (y/n): ").strip().lower()
                if choice in ['y', 'yes', '是']:
                    return True
                elif choice in ['n', 'no', '否']:
                    return False
                else:
                    print("请输入 y/n")
        except KeyboardInterrupt:
            print("\n用户中断程序")
            return False
        except:
            print("输入错误，默认退出")
            return False

    def add_embeddings_to_neo4j(self, properties=["name","description"], embedding_property_name="name_description_embedding"):
        self.embedding_generator.add_embeddings_to_neo4j(labels=["Function","Component","System","Mode"], properties=properties, embedding_property_name=embedding_property_name)

    def entity_extract(self):
        # 运行批量提取
        results_wrapper = asyncio.run(self.entityextract.async_batch_entity_extract())
        results = results_wrapper.get("entities", [])

        # 从配置获取输出路径
        sig_cfg = self.config.get('entity_extraction', {})
        processed_csv = sig_cfg.get('processed_output_csv', 'data/output/entity_extraction_processed.csv')
        missing_csv = sig_cfg.get('missing_output_csv', 'data/output/entity_extraction_missing.csv')

        # 解析 LLM 返回结构：期望每个响应为 {"result": [{"signal_parsed": str, "entities": [...]}, ...]}
        processed_rows = []
        for resp in results:
            if not isinstance(resp, dict):
                continue
            result_list = resp.get("result") or resp.get("results")
            if not isinstance(result_list, list):
                continue
            for item in result_list:
                signal_parsed = item.get("signal_parsed")
                entities = item.get("entities", [])
                # 展平写入：每个实体一行；若无实体也保留占位
                if entities:
                    for ent in entities:
                        processed_rows.append({
                            "signal_parsed": signal_parsed,
                            "label": ent.get("label"),
                            "name": ent.get("name"),
                            "description": ent.get("description")
                        })
                else:
                    processed_rows.append({
                        "signal_parsed": signal_parsed,
                        "label": None,
                        "name": None,
                        "description": None
                    })

        # 写入已处理结果到 CSV
        import csv
        import os
        os.makedirs(os.path.dirname(processed_csv), exist_ok=True)
        with open(processed_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=["signal_parsed", "label", "name", "description"])
            writer.writeheader()
            writer.writerows(processed_rows)

        # 检查缺失的信号
        return self.check_missing_signals(processed_csv, missing_csv)

    def check_missing_signals(self, processed_csv_path, missing_csv_path):
        """
        检查缺失的信号名称
        
        Args:
            processed_csv_path: 已处理信号的CSV文件路径
            missing_csv_path: 缺失信号输出CSV文件路径
            
        Returns:
            bool: True表示没有缺失，False表示有缺失
        """
        import csv
        import os
        
        # 从已处理的CSV中读取已解析的信号名称
        parsed_signals = set()
        try:
            with open(processed_csv_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    signal_parsed = row.get('signal_parsed')
                    if signal_parsed:
                        parsed_signals.add(str(signal_parsed).strip())
        except FileNotFoundError:
            print(f"Warning: Processed CSV file not found: {processed_csv_path}")
            return False

        # 读取 graph.csv 中全部 signal_name（容错解析）
        graph_csv_path = self.config.get('entity_extraction', {}).get('csv_path', 'data/input/graph.csv')
        all_signal_names = set()
        try:
            with open(graph_csv_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    name = row.get('signal_name')
                    if name is None:
                        continue
                    name_str = str(name).strip()
                    if name_str:
                        all_signal_names.add(name_str)
        except FileNotFoundError:
            print(f"Warning: Graph CSV file not found: {graph_csv_path}")
            return False

        # 找出缺失：存在于 graph.csv 但不在 parsed_signals 中
        missing = sorted(name for name in all_signal_names if name not in parsed_signals)

        # 写入缺失列表到 CSV
        os.makedirs(os.path.dirname(missing_csv_path), exist_ok=True)
        with open(missing_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=["signal_name"])
            writer.writeheader()
            for name in missing:
                writer.writerow({"signal_name": name})

        # 返回布尔：true 表示没有缺失
        return len(missing) == 0
    # def signal_link(self):
    #     result = asyncio.run(self.entitylinking.get_signal_link())
    #     # 调用convert_json_to_csv将结果转换为CSV
    #     self.entitylinking.convert_json_to_csv(result, 'data/output/signal_links.csv')
    def add_entity_to_neo4j(self):
        import csv
        import chardet
        """
        Abandoned
        """
        # 自动检测CSV文件编码
        with open('data/output/entities_deduplicated.csv', 'rb') as file:
            raw_data = file.read()
            encoding = chardet.detect(raw_data)['encoding']

        # 读取CSV文件
        entities = []
        with open('data/output/entities_deduplicated.csv', encoding=encoding) as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                entities.append({
                    'label': row['label'],
                    'name': row['name'],
                    'description': row['description']
                })

        # 过滤只保留指定标签的实体
        allowed_labels = ['Component', 'System', 'Function', 'Mode']
        entities = [e for e in entities if e['label'] in allowed_labels]

        # 按标签分组实体
        from collections import defaultdict
        grouped_entities = defaultdict(list)
        for entity in entities:
            grouped_entities[entity['label']].append(entity)

        # 批量写入Neo4j
        batch_size = 1000
        for label, group in grouped_entities.items():
            for i in range(0, len(group), batch_size):
                batch = group[i:i + batch_size]
                query = """
                UNWIND $entities AS entity
                MERGE (n:{label} {{name: entity.name}})
                SET n.description = entity.description
                """.format(label=label)
                self.neo4j.run_write(query, {"entities": [ {k: v for k, v in e.items() if k != 'label'} for e in batch ]})

    def save_entities_to_csv(self, json_path, csv_path):
        # 加载 JSON 文件
        with open(json_path, 'r') as f:
            json_data = json.load(f)
        
        # 提取所有 entities
        all_results = json_data.get('results', [])
        entities = []
        for result in all_results:
            entities.extend(result.get('entities', []))
        
        # 写入 CSV
        import csv
        with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['label', 'name', 'description']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for entity in entities:
                writer.writerow({'label': entity.get('label'), 'name': entity.get('name'), 'description': entity.get('description')})
    def entity_linking(self):
        """
        实体链接方法 - 简化版本
        
        直接调用 async_batch_entity_linking，不再生成额外的CSV文件
        async_batch_entity_linking 已经直接输出 possible_components.csv 格式
        
        输入: entities_deduplicated.csv (去重后的实体)
        输出: possible_components.csv (直接由 async_batch_entity_linking 生成)
        
        CSV格式:
        - parsed_label: Entity标签 (Function/System/Mode)
        - parsed_name: Entity名称
        - component_label: Component标签
        - component_description: Component描述
        - component_name: Component名称
        """
        ent_config = self.config.get('entity_linking', {})

        # 输入文件：去重后的实体
        input_csv_path = ent_config.get('csv_path', 'data/output/entities_deduplicated.csv')
        # 输出文件：直接生成 possible_components.csv
        output_csv_path = ent_config.get('output_csv_path', 'data/output/possible_components.csv')
        
        logger.info(f"实体链接 - 输入文件: {input_csv_path}")
        logger.info(f"实体链接 - 输出文件: {output_csv_path}")
        
        # 检查输入文件是否存在
        if not os.path.exists(input_csv_path):
            logger.error(f"输入文件不存在: {input_csv_path}")
            return False
        
        try:
            # 直接调用 async_batch_entity_linking
            # 它会自动生成 possible_components.csv 格式的文件
            result_csv = asyncio.run(self.entitylinking.async_batch_entity_linking())
            
            # 验证结果文件是否存在
            if not os.path.exists(result_csv):
                logger.error(f"处理结果文件不存在: {result_csv}")
                return False
            
            # 统计处理结果
            import csv
            with open(result_csv, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                record_count = sum(1 for _ in reader)
            
            logger.info(f"实体链接完成，处理了 {record_count} 条记录")
            logger.info(f"结果保存到: {result_csv}")
            return True
            
        except Exception as e:
            logger.error(f"实体链接过程中发生错误: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    def missed_entity_linking(self):
        ent_config = self.config.get('entity_linking', {})
        unprocessed_csv_path = ent_config.get('unprocessed_output_csv', 'data/output/entity_linking_unprocessed.csv')
        
        # 第一步：从 entities_deduplicated.csv 补充完整信息到 entity_linking_unprocessed.csv
        import csv
        import os
        import pandas as pd
        
        # 读取 entities_deduplicated.csv 建立 name -> 完整行 的映射
        entities_dedup_path = ent_config.get('csv_path', 'data/output/entities_deduplicated.csv')
        entities_map = {}
        try:
            with open(entities_dedup_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    name = row.get('name', '').strip()
                    if name:
                        entities_map[name] = row
        except FileNotFoundError:
            print(f"Error: entities_deduplicated.csv not found: {entities_dedup_path}")
            return None
        
        # 读取并补充 entity_linking_unprocessed.csv
        unprocessed_rows = []
        try:
            with open(unprocessed_csv_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    name = row.get('name', '').strip()
                    if name in entities_map:
                        # 补充完整信息
                        full_row = entities_map[name]
                        unprocessed_rows.append(full_row)
                    else:
                        # 如果找不到对应信息，保留原行
                        unprocessed_rows.append(row)
        except FileNotFoundError:
            print(f"Warning: entity_linking_unprocessed.csv not found: {unprocessed_csv_path}")
            return None
        
        # 重写补充后的 entity_linking_unprocessed.csv
        if unprocessed_rows:
            fieldnames = list(unprocessed_rows[0].keys())
            os.makedirs(os.path.dirname(unprocessed_csv_path), exist_ok=True)
            with open(unprocessed_csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(unprocessed_rows)
        
        # 第二步：调用 async_batch_entity_linking 处理补充后的数据
        entity_results_csv = asyncio.run(self.entitylinking.async_batch_entity_linking(csv_path=unprocessed_csv_path))
        
        # 第三步：将结果追加到 unprocessed_components.csv
        output_csv_path = ent_config.get('output_csv_path', 'data/output/unprocessed_components.csv')
        
        # 验证结果文件是否存在
        if not os.path.exists(entity_results_csv):
            print(f"Error: Entity linking results file not found: {entity_results_csv}")
            return None
        
        # 读取实体链接结果CSV文件
        linked_data = []
        with open(entity_results_csv, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 将entity_results.csv格式转换为unprocessed_components.csv格式
                linked_data.append({
                    'parsed_label': row.get('entity_parsed_label', ''),
                    'parsed_name': row.get('entity_parsed_name', ''),
                    'component_label': row.get('original_label', ''),
                    'component_description': row.get('original_description', ''),
                    'component_name': row.get('original_name', '')
                })
        
        # 追加到现有文件（如果文件不存在则创建）
        fieldnames = ['parsed_label', 'parsed_name', 'component_label', 'component_description', 'component_name']
        
        # 检查文件是否存在，如果不存在则创建并写入表头
        file_exists = os.path.exists(output_csv_path)
        
        with open(output_csv_path, 'a', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # 如果文件不存在，先写入表头
            if not file_exists:
                writer.writeheader()
            
            # 追加数据
            writer.writerows(linked_data)
        
        print(f"Missed entity linking results appended to: {output_csv_path}")
        return linked_data
    def add_link_to_neo4j(self):
        self.entitylinking.add_link_to_neo4j("name_embedding")
    def add_signal_link_to_neo4j(self):
        self.entitylinking.add_signal_link_to_neo4j(input_file="data/output/signal_links.csv", graph_file="data/input/graph.csv", embedding_property="name_embedding", similarity_output_file="data/output/signal_similarity_results.csv")
    def entities_deduplication(self, input_csv_path: str = None, output_csv_path: str = None):
        """
        从处理后的CSV中读取实体，对 name 进行标准化（不去重）：
        1) 符号映射：将'+'映射为'plus'
        2) 命名格式改为驼峰命名法（CamelCase）
        3) 统一后缀规则（基于相同前缀的分组）：
           - 若该前缀组中存在后缀为 component 的行，则全部统一为 'Component'
           - 否则（没有 component），统一为 'Function'
           - 当统一为某后缀时，同步将 label 字段改为该后缀（Component/Function）
        4) 不做去重，保持原CSV的行数与其它字段不变，仅标准化 name 与同步 label
        
        Args:
            input_csv_path: 输入CSV，默认取配置中的 processed_output_csv
            output_csv_path: 输出CSV，默认为 data/output/entities_deduplicated.csv 或配置项
        """
        import csv
        import os
        import re
        ee_cfg = self.config.get('entity_extraction', {})
        if input_csv_path is None:
            input_csv_path = ee_cfg.get('output_csv_path', 'data/output/entity_extraction_processed.csv')
        sig_cfg = self.config.get('entity_linking', {})
        if output_csv_path is None:
            output_csv_path = sig_cfg.get('csv_path', 'data/output/entities_deduplicated.csv')

        # 读取输入CSV
        rows = []
        try:
            with open(input_csv_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append(row)
        except FileNotFoundError:
            print(f"Error: Input CSV not found: {input_csv_path}")
            return

        # 工具函数：从原始 name 提取 (核心前缀的 CamelCase, 原始后缀的小写)
        def parse_name(original_name: str):
            if original_name is None:
                return '', ''
            name_str = str(original_name)
            # 符号映射：'+' -> 'plus'
            name_str = name_str.replace('+', ' plus ')

            # 按非字母数字分割，保留数字
            tokens = [t for t in re.split(r'[^A-Za-z0-9]+', name_str) if t]
            if not tokens:
                return '', ''

            # 后缀候选
            suffix_candidates = {'component', 'function', 'system', 'mode'}
            last_token = tokens[-1].lower()
            has_suffix = last_token in suffix_candidates
            core_tokens = tokens[:-1] if has_suffix else tokens
            suffix = last_token if has_suffix else ''

            # 转 CamelCase
            def to_camel(parts):
                camel = ''
                for p in parts:
                    if not p:
                        continue
                    camel += p[0].upper() + p[1:].lower()
                return camel

            core_camel = to_camel(core_tokens)
            return core_camel, suffix

        # 第一遍：为每个 core_camel 统计是否出现过 component 后缀
        core_to_suffixes = {}
        for row in rows:
            core_camel, suffix = parse_name(row.get('name'))
            if core_camel not in core_to_suffixes:
                core_to_suffixes[core_camel] = set()
            if suffix:
                core_to_suffixes[core_camel].add(suffix)

        # 计算每个 core 的统一后缀：有 component 用 Component，否则 Function
        core_to_unified_suffix = {}
        for core_camel, suffixes in core_to_suffixes.items():
            if 'component' in suffixes:
                core_to_unified_suffix[core_camel] = 'Component'
            else:
                core_to_unified_suffix[core_camel] = 'Function'

        # 第二遍：重写每行的 name，并同步统一 label
        standardized_rows = []
        for row in rows:
            core_camel, _suffix = parse_name(row.get('name'))
            unified_suffix = core_to_unified_suffix.get(core_camel, 'Function')
            normalized_name = (core_camel or '') + unified_suffix

            new_row = dict(row)
            new_row['name'] = normalized_name
            # 同步更新 label 为统一后缀
            new_row['label'] = unified_suffix
            # 不修改 description/signal_parsed 等其它字段
            standardized_rows.append(new_row)

        # 写出CSV（保持原字段集）
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        if rows:
            fieldnames = list(rows[0].keys())
            if 'name' not in fieldnames:
                fieldnames.append('name')
        else:
            fieldnames = ['signal_parsed', 'label', 'name', 'description']

        with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in standardized_rows:
                writer.writerow(r)

        print(f"Entities standardized and saved to: {output_csv_path}")

    def entities_embedding_similarity_deduplication(
        self,
        input_csv_path: str = None,
        output_csv_path: str = None,
        mapping_csv_path: str = None,
        similarity_threshold: float = 0.90,
        embedding_batch_size: int = 32,
        group_by_label: bool = True,
    ):
        """对实体做 embedding 相似度去重（>= threshold 视为同一实体），并将同簇实体归一化。

        设计目标：
        - 只做实体层面的“归一化”，不删除行，确保每个 signal 对实体的关系仍然保留；
        - 输出 CSV 与输入 CSV 字段保持一致（至少包含 signal_parsed/label/name/description 时效果最佳）。

        Args:
            input_csv_path: 输入实体CSV，默认使用 entity_linking.csv_path (通常是 entities_deduplicated.csv)
            output_csv_path: 输出归一化后的CSV，默认 data/output/entities_embedding_deduplicated.csv
            mapping_csv_path: 输出聚类映射表CSV，默认 data/output/entities_embedding_dedup_mapping.csv
            similarity_threshold: 余弦相似度阈值，默认 0.90
            embedding_batch_size: 异步生成 embedding 的 batch size
            group_by_label: 是否按 label 分组后再做相似度比较（建议 True，避免跨类型误合并）
        """
        import csv
        import os
        import numpy as np
        from collections import defaultdict

        ent_cfg = self.config.get('entity_linking', {})
        if input_csv_path is None:
            input_csv_path = ent_cfg.get('csv_path', 'data/output/entities_deduplicated.csv')

        if output_csv_path is None:
            output_csv_path = 'data/output/entities_embedding_deduplicated.csv'

        if mapping_csv_path is None:
            mapping_csv_path = 'data/output/entities_embedding_dedup_mapping.csv'

        if similarity_threshold is None:
            similarity_threshold = 0.90

        if not os.path.exists(input_csv_path):
            logger.error(f"Embedding去重输入文件不存在: {input_csv_path}")
            return None

        # 读取输入CSV
        rows: list[dict] = []
        with open(input_csv_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            for row in reader:
                rows.append(row)

        if not rows:
            logger.warning("Embedding去重输入CSV为空，跳过")
            return None

        # 构造候选实体集合（按 label/name/description 唯一化）
        def _norm_text(value: str) -> str:
            if value is None:
                return ''
            return str(value).strip()

        # key: (label, name, description)
        unique_entities: list[tuple[str, str, str]] = []
        key_to_idx: dict[tuple[str, str, str], int] = {}

        for row in rows:
            label = _norm_text(row.get('label'))
            name = _norm_text(row.get('name'))
            description = _norm_text(row.get('description'))
            if not label or not name:
                continue
            key = (label, name, description)
            if key not in key_to_idx:
                key_to_idx[key] = len(unique_entities)
                unique_entities.append(key)

        if not unique_entities:
            logger.warning("Embedding去重没有有效实体(label/name缺失)，跳过")
            return None

        # 为每个唯一实体生成 embedding（name + description）
        texts: list[str] = []
        for (label, name, description) in unique_entities:
            if description:
                texts.append(f"{name}. {description}")
            else:
                texts.append(name)

        async def _embed_all(text_list: list[str]):
            embeddings_all: list[list[float]] = []
            for i in range(0, len(text_list), max(1, int(embedding_batch_size))):
                batch = text_list[i:i + max(1, int(embedding_batch_size))]
                batch_embeddings = await self.embedding_generator.async_get_embeddings(batch)
                embeddings_all.extend(batch_embeddings)
            return embeddings_all

        try:
            embeddings_list = asyncio.run(_embed_all(texts))
        except RuntimeError:
            # 在已有事件循环的环境下兜底（例如某些notebook/嵌套调用）
            loop = asyncio.get_event_loop()
            embeddings_list = loop.run_until_complete(_embed_all(texts))

        if not embeddings_list or len(embeddings_list) != len(unique_entities):
            logger.error("Embedding去重生成embedding失败或数量不匹配")
            return None

        emb = np.array(embeddings_list, dtype=np.float32)
        if emb.ndim != 2:
            logger.error(f"Embedding矩阵维度异常: {emb.shape}")
            return None

        # 归一化，避免除零
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        emb_norm = emb / norms

        # 构建按 label 的索引集合
        label_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, (label, _name, _desc) in enumerate(unique_entities):
            label_key = label if group_by_label else '__ALL__'
            label_to_indices[label_key].append(idx)

        # 相似度聚类（贪心）：将每个实体分配到第一个相似度达标的 canonical，否则自成簇
        assigned_to: dict[int, int] = {}
        clusters: dict[int, list[int]] = defaultdict(list)

        def _cos_sim(i: int, j: int) -> float:
            return float(np.dot(emb_norm[i], emb_norm[j]))

        for _label, indices in label_to_indices.items():
            canonicals: list[int] = []
            for i in indices:
                found = None
                for c in canonicals:
                    if _cos_sim(i, c) >= similarity_threshold:
                        found = c
                        break
                if found is None:
                    found = i
                    canonicals.append(i)
                assigned_to[i] = found
                clusters[found].append(i)

        # 为每个簇选一个“更好的”代表（描述更长优先，其次名字更短优先，其次原顺序）
        canonical_of_cluster: dict[int, int] = {}

        def _score_entity(idx: int) -> tuple[int, int, int]:
            _label, name, desc = unique_entities[idx]
            desc_len = len(desc or '')
            name_len = len(name or '')
            # 说明：desc 越长越好；name 越短越好；idx 越小越好
            return (desc_len, -name_len, -idx)

        for cluster_root, members in clusters.items():
            best = max(members, key=_score_entity)
            canonical_of_cluster[cluster_root] = best

        # 生成 key -> canonical(entity tuple)
        idx_to_canonical_idx: dict[int, int] = {}
        for idx, root in assigned_to.items():
            best = canonical_of_cluster.get(root, root)
            idx_to_canonical_idx[idx] = best

        key_to_canonical: dict[tuple[str, str, str], tuple[str, str]] = {}
        for key, idx in key_to_idx.items():
            canonical_idx = idx_to_canonical_idx.get(idx, idx)
            _label, canonical_name, canonical_desc = unique_entities[canonical_idx]
            key_to_canonical[key] = (canonical_name, canonical_desc)

        # 重写输出 rows：保持原行数与 signal_parsed 关系，但归一化 name/description
        rewritten_rows: list[dict] = []
        changed_count = 0
        for row in rows:
            label = _norm_text(row.get('label'))
            name = _norm_text(row.get('name'))
            description = _norm_text(row.get('description'))
            if not label or not name:
                rewritten_rows.append(row)
                continue
            key = (label, name, description)
            canonical = key_to_canonical.get(key)
            if canonical is None:
                rewritten_rows.append(row)
                continue
            canonical_name, canonical_desc = canonical
            if canonical_name != name or (canonical_desc and canonical_desc != description):
                changed_count += 1
            new_row = dict(row)
            new_row['name'] = canonical_name
            # 仅当 canonical_desc 非空时覆盖，避免把有描述的行覆盖成空
            if canonical_desc:
                new_row['description'] = canonical_desc
            rewritten_rows.append(new_row)

        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames if fieldnames else list(rewritten_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rewritten_rows)

        # 输出 mapping 文件，便于审计
        try:
            os.makedirs(os.path.dirname(mapping_csv_path), exist_ok=True)
            with open(mapping_csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        'label',
                        'original_name',
                        'original_description',
                        'canonical_name',
                        'canonical_description',
                    ],
                )
                writer.writeheader()
                for (label, name, desc), (c_name, c_desc) in key_to_canonical.items():
                    if name == c_name and (not c_desc or desc == c_desc):
                        continue
                    writer.writerow(
                        {
                            'label': label,
                            'original_name': name,
                            'original_description': desc,
                            'canonical_name': c_name,
                            'canonical_description': c_desc,
                        }
                    )
        except Exception as e:
            logger.warning(f"写入Embedding去重mapping文件失败: {str(e)}")

        logger.info(
            f"Embedding去重完成: unique_entities={len(unique_entities)}, clusters={len(set(idx_to_canonical_idx.values()))}, changed_rows={changed_count}, output={output_csv_path}"
        )

        return output_csv_path

    def add_entities_to_graph(self, entities_csv_path: str = None, graph_csv_path: str = None, batch_size: int = 1000):
        """
        读取标准化后的实体CSV与 graph.csv：
        - 为每个 signal_parsed（匹配 graph.csv 的 signal_name）创建/更新 :Signal 节点
          属性来源：msg_id, signal_name, signal_offset, signal_min, signal_max,
                   signal_unit, signal_choices, inferred_signal_description, signal_scale
          统一属性命名：name 使用 signal_name；description 使用 inferred_signal_description
        - 为每个实体行创建/更新对应标签节点（来自 CSV 的 label），属性：name（CSV 的 name）、description（CSV 的 description）
        - 创建关系：(:Signal {name: signal_parsed})-[:MONITORS]->(:<Label> {name: name})
        - 对相同 name/标签的节点仅添加一次（MERGE）
        
        Args:
            entities_csv_path: 输入实体CSV，默认从配置 'deduplicated_output_csv'
            graph_csv_path: 输入图谱CSV，默认从配置 'csv_path'
            batch_size: 批处理大小
        """
        import csv
        import os

        sig_cfg = self.config.get('entity_linking', {})
        if entities_csv_path is None:
            entities_csv_path = sig_cfg.get('csv_path', 'data/output/entities_deduplicated.csv')
        graph_cfg = self.config.get('entity_extraction', {})
        if graph_csv_path is None:
            graph_csv_path = graph_cfg.get('csv_path', 'data/input/graph.csv')

        # 读取 graph.csv，建立 signal_name -> 属性 映射
        signal_props_by_name = {}
        try:
            with open(graph_csv_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    signal_name = (row.get('signal_name') or '').strip()
                    if not signal_name:
                        continue
                    signal_props_by_name[signal_name] = {
                        'name': signal_name,
                        'description': (row.get('inferred_signal_description') or '').strip(),
                        'msg_id': (row.get('msg_id') or '').strip(),
                        'signal_offset': (row.get('signal_offset') or '').strip(),
                        'signal_min': (row.get('signal_min') or '').strip(),
                        'signal_max': (row.get('signal_max') or '').strip(),
                        'signal_unit': (row.get('signal_unit') or '').strip(),
                        'signal_choices': (row.get('signal_choices') or '').strip(),
                        'signal_scale': (row.get('signal_scale') or '').strip(),
                    }
        except FileNotFoundError:
            print(f"Error: Graph CSV not found: {graph_csv_path}")
            return

        # 读取实体CSV
        entity_rows = []
        try:
            with open(entities_csv_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    entity_rows.append(row)
        except FileNotFoundError:
            print(f"Error: Entities CSV not found: {entities_csv_path}")
            return

        if not entity_rows:
            print("No entities to add.")
            return

        # 准备 Signal 节点批次（根据 signal_parsed 对应 graph.csv 的 signal_name）
        signals_to_merge = []
        for row in entity_rows:
            signal_name = (row.get('signal_parsed') or '').strip()
            if not signal_name:
                continue
            props = signal_props_by_name.get(signal_name)
            if props is None:
                # graph.csv 中未找到该 signal_name，跳过该行的 Signal 创建
                continue
            signals_to_merge.append(props)

        # 去重：按 name 合并 signal 批次
        unique_signals = {}
        for s in signals_to_merge:
            unique_signals[s['name']] = s
        signals_to_merge = list(unique_signals.values())

        # 批量写入/更新 Signal 节点
        for i in range(0, len(signals_to_merge), batch_size):
            batch = signals_to_merge[i:i + batch_size]
            query = (
                "UNWIND $nodes AS row "
                "MERGE (s:Signal {name: row.name}) "
                "SET s.description = row.description, "
                "    s.msg_id = row.msg_id, "
                "    s.signal_offset = row.signal_offset, "
                "    s.signal_min = row.signal_min, "
                "    s.signal_max = row.signal_max, "
                "    s.signal_unit = row.signal_unit, "
                "    s.signal_choices = row.signal_choices, "
                "    s.signal_scale = row.signal_scale"
            )
            self.neo4j.run_write(query, {"nodes": batch})

        # 准备实体节点与关系，按标签分组以便动态标签
        from collections import defaultdict
        label_to_entities = defaultdict(list)
        relations = []  # (signal_name, entity_name, entity_label)

        for row in entity_rows:
            signal_name = (row.get('signal_parsed') or '').strip()
            entity_label = (row.get('label') or '').strip()
            entity_name = (row.get('name') or '').strip()
            entity_desc = (row.get('description') or '').strip()
            if not entity_label or not entity_name:
                continue
            label_to_entities[entity_label].append({
                'name': entity_name,
                'description': entity_desc
            })
            # 仅当该 signal 存在于图谱映射中时，才创建关系
            if signal_name in signal_props_by_name:
                relations.append((signal_name, entity_name, entity_label))

        # 为每个标签批量写入实体节点
        for label, nodes in label_to_entities.items():
            # 去重：相同 name 的同标签只创建一次
            seen = {}
            for n in nodes:
                seen[n['name']] = n
            nodes_unique = list(seen.values())

            for i in range(0, len(nodes_unique), batch_size):
                batch = nodes_unique[i:i + batch_size]
                # 动态标签通过字符串格式化插入
                query = (
                    f"UNWIND $nodes AS row "
                    f"MERGE (n:{label} {{name: row.name}}) "
                    f"SET n.description = row.description"
                )
                self.neo4j.run_write(query, {"nodes": batch})

        # 批量创建关系 MONITORS
        # 关系创建也分标签批量，避免动态标签在参数中
        label_to_rels = defaultdict(list)
        for sig_name, ent_name, ent_label in relations:
            label_to_rels[ent_label].append({
                'signal_name': sig_name,
                'entity_name': ent_name
            })

        for label, rels in label_to_rels.items():
            for i in range(0, len(rels), batch_size):
                batch = rels[i:i + batch_size]
                query = (
                    f"UNWIND $rels AS r "
                    f"MATCH (s:Signal {{name: r.signal_name}}) "
                    f"MATCH (e:{label} {{name: r.entity_name}}) "
                    f"MERGE (s)-[:MONITORS]->(e)"
                )
                self.neo4j.run_write(query, {"rels": batch})

        print("Entities and relationships added to Neo4j graph.")

    async def semantic_enhance_nodes(self):
        """
        对图中的节点进行语义增强
        - Component 节点使用 Signal 节点作为语料增强
        - Function 节点使用 Component 和 Signal 节点作为语料增强
        """
        logger.info("开始进行节点语义增强")
        
        # 定义增强映射：目标标签 -> 源标签列表
        enhance_mapping = {
            "Component": ["Signal"],
            "Function": ["Component", "Signal"]
        }
        
        try:
            await self.semanticenhance.all_semantic_enhance(enhance_mapping)
            logger.info("节点语义增强完成")
        except Exception as e:
            logger.error(f"节点语义增强过程中发生错误: {str(e)}")
            raise