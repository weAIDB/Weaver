from src.Models import LLMClient, EmbeddingGenerator
import csv
import asyncio
# from src.utils.config_loader import ConfigLoader
import json
from tqdm import tqdm
import os
from src.utils.debug_log import logger
import pandas as pd
import chardet
import numpy as np
from src.utils.neo4jhandler import Neo4jHandler
from src.Models.embedding import EmbeddingGenerator
from tqdm import tqdm

class EntityLinking:
    def __init__(self, config: dict[str, any], llm_processing: LLMClient, neo4j_handler: Neo4jHandler, embedding_generator: EmbeddingGenerator):
        self.config = config
        self.llm_processing = llm_processing
        self.neo4j_handler = neo4j_handler
        self.embedding_generator = embedding_generator
    def detect_encoding(self, csv_path: str) -> str:
        with open(csv_path, 'rb') as f:
            rawdata = f.read(102400)  # Read up to 100KB for better detection without loading entire file
            result = chardet.detect(rawdata)
            return result['encoding'] if result['encoding'] else 'utf-8'
    def read_csv_batch(self, filtered_df: pd.DataFrame, component_df: pd.DataFrame, columns: list[str], start_row: int, batch_size: int, num_examples: int = 10) -> tuple[list[str], list[str]]:
        end_row = min(start_row + batch_size, len(filtered_df))
        batch_df = filtered_df.iloc[start_row:end_row]
        
        # 主 texts 转换为 JSON
        main_jsons = []
        for _, row in batch_df.iterrows():
            row_dict = {col: str(row.get(col, '')) for col in columns if pd.notna(row.get(col))}
            main_jsons.append(json.dumps(row_dict))
        
        # 随机选择 examples
        if len(component_df) > 0:
            random_components = component_df.sample(n=min(num_examples, len(component_df)), random_state=None)
            example_jsons = [json.dumps({col: str(row.get(col, '')) for col in columns if pd.notna(row.get(col))}) for _, row in random_components.iterrows()]
        else:
            example_jsons = []
        
        return main_jsons, example_jsons
    
    async def async_batch_entity_linking(self, csv_path: str = None, output_csv: str = None):
        config = self.config
        ent_config = config.get('entity_linking', {})
        if csv_path is None:
            csv_path = ent_config.get('csv_path', 'data/output/entities_deduplicated.csv')
        else:
            csv_path = csv_path
        if output_csv is None:
            # 直接输出到 possible_components.csv，不再需要中间文件
            output_csv = ent_config.get('output_csv_path', 'data/output/possible_components.csv')
        csv_columns = ent_config.get('csv_columns', ['label','name','description'])
        batch_size = ent_config.get('batch_size', 10)
        max_concurrent = ent_config.get('max_concurrent_llm_calls', 5)
        checkpoint_file = ent_config.get('checkpoint_file', 'data/process/entity_linking_checkpoint.json')
        num_examples = 10  # 可配置
        
        # 一次性读取 CSV
        encoding = self.detect_encoding(csv_path)
        with open(csv_path, 'r', encoding=encoding, errors='replace') as f:
            df = pd.read_csv(f)
        
        filtered_df = df[df['label'].isin(['System', 'Function', 'Mode'])]
        component_df = df[df['label'] == 'Component']

        # 去重：避免对相同 name 反复处理
        try:
            filtered_df = filtered_df.drop_duplicates(subset=['name'], keep='first').reset_index(drop=True)
        except Exception:
            if 'name' in filtered_df.columns:
                filtered_df = filtered_df.drop_duplicates(subset=['name'], keep='first').reset_index(drop=True)
            else:
                filtered_df = filtered_df.drop_duplicates().reset_index(drop=True)
        try:
            component_df = component_df.drop_duplicates(subset=['name'], keep='first').reset_index(drop=True)
        except Exception:
            if 'name' in component_df.columns:
                component_df = component_df.drop_duplicates(subset=['name'], keep='first').reset_index(drop=True)
            else:
                component_df = component_df.drop_duplicates().reset_index(drop=True)

        total_rows = len(filtered_df)
        
        # 初始化检查点和CSV结果文件
        try:
            # 根据输入文件路径生成唯一的checkpoint文件名
            import os
            import hashlib
            csv_basename = os.path.basename(csv_path)
            csv_hash = hashlib.md5(csv_path.encode()).hexdigest()[:8]
            dynamic_checkpoint_file = checkpoint_file.replace('.json', f'_{csv_basename}_{csv_hash}.json')
            
            with open(dynamic_checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
            processed_rows = checkpoint.get('processed_rows', 0)
            
            # 重要：如果checkpoint记录的行数超过当前文件总行数，说明是旧checkpoint，需要重置
            if processed_rows >= total_rows:
                logger.warning(f"Checkpoint记录的行数({processed_rows})超过当前文件总行数({total_rows})，重置为0")
                processed_rows = 0
        except FileNotFoundError:
            processed_rows = 0
        
        # 初始化CSV结果文件（仅在文件不存在且从头开始时）
        # 关键修复：检查文件是否存在，避免重试时覆盖已有数据
        if processed_rows == 0 and not os.path.exists(output_csv):
            os.makedirs(os.path.dirname(output_csv), exist_ok=True)
            with open(output_csv, 'w', newline='', encoding='utf-8') as f:
                # 直接使用 possible_components.csv 格式，不再需要中间转换
                # parsed_* = entity信息 (Function/System/Mode)
                # component_* = LLM推断的Component信息
                fieldnames = [
                    'parsed_label',          # Entity标签 (Function/System/Mode)
                    'parsed_name',           # Entity名称
                    'component_label',       # Component标签
                    'component_description', # Component描述
                    'component_name'         # Component名称
                ]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                logger.info(f"创建新的输出文件: {output_csv}")
        elif processed_rows == 0 and os.path.exists(output_csv):
            logger.info(f"输出文件已存在，将追加数据: {output_csv}")
        
        semaphore = asyncio.Semaphore(max_concurrent)
        start_row = processed_rows
        max_retries = 3  # 每个批次的最大重试次数
        
        with tqdm(total=total_rows, initial=start_row, desc="Entity Linking Progress") as pbar:
            while start_row < total_rows:
                main_texts, example_jsons = self.read_csv_batch(filtered_df, component_df, csv_columns, start_row, batch_size)
                if not main_texts:
                    break
                
                # 组合批次字符串
                main_str = "\n".join(main_texts)
                examples_str = "\n".join(example_jsons) if example_jsons else ""
                combined_text = f"Main items:\n{main_str}\n\nExamples of Components:\n{examples_str}"
                
                # 带重试的批次处理
                batch_output = None
                for retry in range(max_retries):
                    async def process_batch():
                        async with semaphore:
                            return await self.llm_processing.async_entity_link(combined_text)
                    
                    # 调用LLM处理
                    batch_results = await asyncio.gather(process_batch())
                    batch_output = batch_results[0]
                    
                    # 检查是否是错误响应
                    if isinstance(batch_output, dict) and 'error' in batch_output and 'results' not in batch_output:
                        if retry < max_retries - 1:
                            logger.warning(f"批次处理失败 (尝试 {retry + 1}/{max_retries}): {batch_output['error']}")
                            await asyncio.sleep(2)  # 等待2秒后重试
                            continue
                        else:
                            logger.error(f"批次处理失败，已达最大重试次数: {batch_output['error']}")
                            break
                    else:
                        # 成功获取结果，跳出重试循环
                        break
                
                # 将批次结果写入CSV文件
                if batch_output:
                    self._write_batch_results_to_csv(batch_output, output_csv, main_texts, filtered_df.iloc[start_row:start_row + len(main_texts)])
                
                # 更新进度条和 checkpoint
                main_count = len(main_texts)
                pbar.update(main_count)
                # 优化checkpoint：只保存processed_rows
                checkpoint = {'processed_rows': start_row + main_count}
                with open(dynamic_checkpoint_file, 'w') as f:
                    json.dump(checkpoint, f, indent=4)
                
                start_row += batch_size
        
        # 处理完成后，比较是否全部处理：从输出CSV文件读取已解析的名称
        try:
            unprocessed_out = ent_config.get('unprocessed_output_csv', 'data/output/entity_linking_unprocessed.csv')
            import os as _os
            import csv as _csv
            
            # 从已存储的CSV文件中提取已解析名称集合
            parsed_names = set()
            if _os.path.exists(output_csv):
                with open(output_csv, 'r', newline='', encoding='utf-8') as f:
                    reader = _csv.DictReader(f)
                    for row in reader:
                        # 使用新的字段名 parsed_name
                        pname = row.get('parsed_name')
                        if pname is not None:
                            pname_str = str(pname).strip()
                            if pname_str:
                                parsed_names.add(pname_str)
            
            # 找出未处理的实体（从filtered_df中筛选）
            unprocessed_rows = []
            for _, row in filtered_df.iterrows():
                name = str(row.get('name', '')).strip()
                if name and name not in parsed_names:
                    # 保留完整的行信息（label, name, description等）
                    unprocessed_rows.append({
                        'label': row.get('label', ''),
                        'name': name,
                        'description': row.get('description', '')
                    })
            
            # 覆盖写出CSV（包含完整字段）
            _os.makedirs(_os.path.dirname(unprocessed_out), exist_ok=True)
            with open(unprocessed_out, 'w', newline='', encoding='utf-8') as f:
                # 使用完整字段名，与输入CSV格式一致
                writer = _csv.DictWriter(f, fieldnames=['label', 'name', 'description'])
                writer.writeheader()
                writer.writerows(unprocessed_rows)
            
            if unprocessed_rows:
                logger.info(f"发现 {len(unprocessed_rows)} 个未处理实体，已写入 {unprocessed_out}")
            else:
                logger.info(f"所有实体已处理完成")
                # 所有实体处理完成，清理checkpoint文件
                try:
                    if _os.path.exists(dynamic_checkpoint_file):
                        _os.remove(dynamic_checkpoint_file)
                        logger.info(f"已清理checkpoint文件: {dynamic_checkpoint_file}")
                except Exception as cleanup_e:
                    logger.warning(f"清理checkpoint文件失败: {str(cleanup_e)}")
        except Exception as _e:
            logger.warning(f"计算/写入未处理实体时失败: {_e}")
            import traceback
            logger.warning(traceback.format_exc())

        return output_csv  # 返回结果CSV文件路径
        
        # 上面的 return results 使下面的代码不可达，如需写未处理清单，应在返回前执行。
        # 请确保将以下逻辑置于 return 之前。

    def _write_batch_results_to_csv(self, batch_output, output_csv: str, main_texts: list[str], batch_df: pd.DataFrame):
        """
        将批次处理结果写入CSV文件，直接使用 possible_components.csv 格式
        
        注意：根据prompt.yaml，LLM返回格式为一对多关系：
        一个 entity_parsed (Function/System/Mode) 对应多个 components
        CSV中每一行表示一个 entity -> component 的映射关系
        
        CSV格式 (possible_components.csv):
        - parsed_label: Entity标签 (Function/System/Mode)
        - parsed_name: Entity名称
        - component_label: Component标签
        - component_description: Component描述
        - component_name: Component名称
        """
        if not batch_output:
            logger.warning("批次输出为空，跳过写入")
            return
        
        # 检查是否是错误响应
        if isinstance(batch_output, dict) and 'error' in batch_output and 'results' not in batch_output:
            logger.error(f"批次处理返回错误: {batch_output['error']}")
            logger.warning(f"受影响的实体数量: {len(batch_df)}")
            # 错误响应不写入CSV，让这些实体保持未处理状态
            return
        
        # 处理不同格式的LLM返回结果
        results_to_write = []
        if isinstance(batch_output, dict) and 'results' in batch_output:
            results_to_write = batch_output['results']
        elif isinstance(batch_output, list):
            results_to_write = batch_output
        elif isinstance(batch_output, dict):
            results_to_write = [batch_output]
        else:
            logger.error(f"意外的输出类型: {type(batch_output)}")
            return
        
        # 写入CSV文件（追加模式）
        successful_entities = 0
        total_component_mappings = 0
        
        with open(output_csv, 'a', newline='', encoding='utf-8') as f:
            # 直接使用 possible_components.csv 格式
            fieldnames = ['parsed_label', 'parsed_name', 'component_label', 'component_description', 'component_name']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            
            for i, result in enumerate(results_to_write):
                if i >= len(batch_df):
                    logger.warning(f"结果索引 {i} 超出批次数据范围 (batch_df 长度: {len(batch_df)})")
                    continue
                    
                original_row = batch_df.iloc[i]
                
                # 从LLM结果中提取解析后的实体信息
                entity_parsed = result.get('entity_parsed', {}) if isinstance(result, dict) else {}
                
                # 验证entity_parsed是否有效
                entity_name = entity_parsed.get('name', '') if isinstance(entity_parsed, dict) else ''
                entity_label = entity_parsed.get('label', '') if isinstance(entity_parsed, dict) else ''
                
                if not entity_name.strip():
                    logger.warning(f"跳过无效的解析结果 (索引 {i}): entity_parsed={entity_parsed}, original_name={original_row.get('name', '')}")
                    continue
                
                # 获取该实体对应的所有 components
                components = result.get('components', []) if isinstance(result, dict) else []
                
                # 如果没有 components，写入一条记录（component字段为空）
                if not components or not isinstance(components, list) or len(components) == 0:
                    logger.info(f"实体 {entity_name} 没有关联的 components，写入空映射记录")
                    row_data = {
                        'parsed_label': entity_label,
                        'parsed_name': entity_name,
                        'component_label': '',
                        'component_description': '',
                        'component_name': ''
                    }
                    writer.writerow(row_data)
                    successful_entities += 1
                else:
                    # 为每个 component 创建一条记录
                    # 将一对多关系展开成多行
                    valid_components = 0
                    for comp_idx, component in enumerate(components):
                        if not isinstance(component, dict):
                            logger.warning(f"跳过非字典类型的 component (实体: {entity_name}, component索引: {comp_idx})")
                            continue
                        
                        comp_name = component.get('name', '').strip()
                        comp_label = component.get('label', '').strip()
                        comp_description = component.get('description', '').strip()
                        
                        # component 至少要有 name
                        if not comp_name:
                            logger.warning(f"跳过无效的 component (实体: {entity_name}, component索引: {comp_idx}): {component}")
                            continue
                        
                        # 写入一条映射关系记录：entity -> component
                        row_data = {
                            'parsed_label': entity_label,
                            'parsed_name': entity_name,
                            'component_label': comp_label,
                            'component_description': comp_description,
                            'component_name': comp_name
                        }
                        writer.writerow(row_data)
                        valid_components += 1
                        total_component_mappings += 1
                    
                    if valid_components > 0:
                        successful_entities += 1
                        logger.debug(f"实体 {entity_name} 成功写入 {valid_components} 个 component 映射")
        
        logger.info(f"成功处理 {successful_entities}/{len(results_to_write)} 个实体，生成 {total_component_mappings} 条组件映射关系")

    def _compute_embedding(self, text: str, embedding_generator: EmbeddingGenerator) -> np.ndarray:
        return np.array(embedding_generator.get_embedding(text))

    def _query_nodes_with_embedding(self, embedding_property: str) -> list[dict]:
        query = f"""
        MATCH (n:Component)
        WHERE n.{embedding_property} IS NOT NULL
        RETURN n
        """
        results = self.neo4j_handler.run_query(query)
        nodes = []
        for record in results:
            name = record['properties'].get('name')
            embedding = record['properties'].get(embedding_property)
            if name is not None and embedding is not None:
                nodes.append({'name': name, 'embedding': embedding})
        return nodes

    def _compute_top_similar(self, query_embedding: np.ndarray, nodes: list[dict], top_k: int = 10) -> list[tuple[str, float]]:
        similarities = []
        for node in nodes:
            node_emb = np.array(node['embedding'])
            # 计算范数，避免除零错误
            query_norm = np.linalg.norm(query_embedding)
            node_norm = np.linalg.norm(node_emb)
            
            # 如果任一向量范数为0或接近0，跳过该节点
            if query_norm < 1e-10 or node_norm < 1e-10:
                logger.warning(f"跳过零向量节点: {node['name']}", logger_names="entity_linking")
                continue
            
            similarity = np.dot(query_embedding, node_emb) / (query_norm * node_norm)
            similarities.append((node['name'], similarity))
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def _record_top10(self, component_name: str, top_similar: list[tuple[str, float]], output_file: str):
        with open(output_file, 'a') as f:
            f.write(f"Component: {component_name}\n")
            for name, sim in top_similar:
                f.write(f"{name}: {sim}\n")
            f.write("\n")

    def _create_relationship(self, source_name: str, target_name: str):
        query = f"""
        MATCH (source) WHERE source.name = $source_name
        MATCH (target) WHERE target.name = $target_name
        MERGE (source)-[:BELONGS_TO]->(target)
        """
        self.neo4j_handler.run_write(query, {'source_name': source_name, 'target_name': target_name})

    def add_link_to_neo4j(self, embedding_property: str, csv_path: str = 'data/output/possible_components.csv', output_file: str = 'data/output/top_similar.txt'):
        """
        将组件链接到Neo4j数据库中的实体节点
        
        该方法通过计算组件名称的嵌入向量与数据库中已有节点的相似度，
        为每个组件找到最相似的实体节点，并建立BELONGS_TO关系。
        同时记录相似度排名前10的候选节点到输出文件。
        
        Args:
            embedding_property (str): Neo4j节点中存储嵌入向量的属性名
            csv_path (str): 包含组件信息的CSV文件路径，默认读取未处理的组件数据
            output_file (str): 输出相似度结果的文本文件路径，记录每个组件的top10相似节点
        
        Returns:
            None: 方法执行完成后直接更新Neo4j数据库和输出文件
            
        CSV文件格式要求:
            - 必须包含 'component_name' 列：组件的原始名称
            - 必须包含 'parsed_name' 列：解析后的目标实体名称
            
        Neo4j操作:
            - 查询具有指定嵌入属性的Component节点
            - 为每个组件计算与现有节点的余弦相似度
            - 创建BELONGS_TO关系：组件 -> 最相似的实体节点
            
        输出文件格式:
            每个组件的相似度排名，格式为：
            Component: [组件名]
            [候选节点名]: [相似度分数]
            [候选节点名]: [相似度分数]
            ...
        """
        # 读取包含组件信息的CSV文件
        df = pd.read_csv(csv_path)
        
        # 从Neo4j查询所有具有指定嵌入属性的Component节点
        nodes = self._query_nodes_with_embedding(embedding_property)

        # 遍历每个组件，计算相似度并建立链接关系
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Linking Progress"):
            # 获取组件的原始名称和解析后的目标名称
            component_name = row['component_name']
            parsed_name = row['parsed_name']
            
            # 确保 component_name 是字符串类型
            if pd.isna(component_name):
                logger.warning(f"跳过空的component_name，parsed_name={parsed_name}", logger_names="entity_linking")
                continue
            
            component_name = str(component_name).strip()
            if not component_name:
                logger.warning(f"跳过空字符串component_name，parsed_name={parsed_name}", logger_names="entity_linking")
                continue
            
            # 计算组件名称的嵌入向量
            try:
                query_emb = self._compute_embedding(component_name, self.embedding_generator)
            except Exception as e:
                logger.error(f"为 component_name='{component_name}' 生成嵌入时出错: {e}", logger_names="entity_linking")
                continue
            
            # 计算与现有节点的相似度，获取top10候选
            top_similar = self._compute_top_similar(query_emb, nodes)
            
            # 将相似度结果记录到输出文件
            self._record_top10(component_name, top_similar, output_file)
            
            # 如果找到相似节点，创建BELONGS_TO关系
            if top_similar:
                top_name = top_similar[0][0]  # 获取相似度最高的节点名
                self._create_relationship(top_name, parsed_name)
    def read_csv_batch_simple(self, csv_path: str, columns: list[str], start_row: int, batch_size: int) -> list[str]:
        encoding = self.detect_encoding(csv_path)
        df = pd.read_csv(csv_path, encoding=encoding, skiprows=range(1, start_row + 1), nrows=batch_size)
        texts = []
        for _, row in df.iterrows():
            # 按照prompt示例格式，构建JSON格式的输入
            formatted_data = {}
            for col in columns:
                if pd.notna(row.get(col)):
                    # 将列名映射到prompt中期望的格式
                    if col == "inferred_signal_description":
                        formatted_data["signal_desc"] = row.get(col)
                    else:
                        formatted_data[col] = row.get(col)
            
            # 转换为JSON字符串，保持与prompt示例一致的格式
            import json
            combined = json.dumps(formatted_data, indent=2, ensure_ascii=False)
            texts.append(combined)
        return texts

    async def get_signal_link(self):
        config = self.config
        link_config = config.get('signal_linking', {})
        csv_path = link_config.get('csv_path', 'data/input/graph.csv')
        csv_columns = link_config.get('csv_columns', ['query'])
        batch_size = link_config.get('batch_size', 10)
        max_concurrent = link_config.get('max_concurrent_llm_calls', 5)
        checkpoint_file = link_config.get('checkpoint_file', 'data/process/signal_linking_checkpoint.json')

        try:
            with open(checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
            all_results = checkpoint.get('results', [])
            start_row = checkpoint.get('start_row', 0)
        except FileNotFoundError:
            all_results = []
            start_row = 0

        with open(csv_path, 'rb') as f:
            total_rows = sum(1 for _ in f) - 1  # 减去标题行

        remaining_rows = max(0, total_rows - start_row)
        pbar = tqdm(total=remaining_rows, desc="Signal Linking", unit="row")

        semaphore = asyncio.Semaphore(max_concurrent)

        while start_row < total_rows:
            texts = self.read_csv_batch_simple(csv_path, csv_columns, start_row, batch_size)
            if not texts:
                break

            async def process_text(text):
                async with semaphore:
                    return await self.llm_processing.async_signal_link(text)

            tasks = [process_text(text) for text in texts]
            batch_results = await asyncio.gather(*tasks)
            # 假设每个 batch_result 是 dict {'result': [...]}，提取并扩展
            for res in batch_results:
                if isinstance(res, dict) and 'result' in res:
                    all_results.extend(res['result'])
                else:
                    all_results.append(res)  # 回退处理

            processed = len(texts)
            start_row += processed
            pbar.update(processed)

            with open(checkpoint_file, 'w') as f:
                json.dump({'start_row': start_row, 'results': all_results}, f, indent=4)

        pbar.close()
        return {'result': all_results}  # 统一键名以匹配 convert 函数

    def convert_json_to_csv(self, json_data: dict, output_csv_path: str = 'data/output/signal_links.csv'):
        if 'result' not in json_data:
            raise ValueError("Invalid JSON format: missing 'result'")
    
        rows = []
        for item in json_data['result']:
            signal_parsed = item.get('signal_parsed', '')
            entities = item.get('entities', [])
            for entity in entities:
                row = {
                    'signal_parsed': signal_parsed,
                    'label': entity.get('label', ''),
                    'name': entity.get('name', ''),
                    'description': entity.get('description', '')
                }
                rows.append(row)
    
        if not rows:
            return
    
        fieldnames = ['signal_parsed', 'label', 'name', 'description']
    
        with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    def _normalize_to_camel(self, raw_name: str) -> str:
        if raw_name is None:
            return ""
        # Split by underscore, dash, or whitespace
        import re
        tokens = [t for t in re.split(r"[_\-\s]+", str(raw_name).strip()) if t]
        if not tokens:
            return ""
        parts: list[str] = []
        for idx, token in enumerate(tokens):
            # Heuristic per examples: keep acronyms of length <= 5 fully uppercased
            if token.isupper() and len(token) <= 5:
                parts.append(token)
            else:
                # Title-case other tokens
                parts.append(token.lower().capitalize())
        return "".join(parts)

    def _fetch_nodes_with_embeddings_by_label(self, label: str, embedding_property: str) -> list[dict]:
        # Return nodes having the given label and the embedding property present
        query = f"""
        MATCH (n:`{label}`)
        WHERE n.{embedding_property} IS NOT NULL
        RETURN n
        """
        results = self.neo4j_handler.run_query(query)
        nodes: list[dict] = []
        for record in results:
            name = record['properties'].get('name')
            embedding = record['properties'].get(embedding_property)
            if name is not None and embedding is not None:
                nodes.append({'name': name, 'embedding': embedding})
        return nodes

    @staticmethod
    def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        denom = norm_a * norm_b
        # 避免除零错误
        if denom < 1e-10:
            return 0.0
        return float(np.dot(vec_a, vec_b) / denom)

    def _read_csv_safe(self, path: str) -> pd.DataFrame:
        """Read CSV robustly with detected encoding and error replacement, with fallbacks."""
        enc = self.detect_encoding(path)
        try:
            with open(path, 'r', encoding=enc or 'utf-8', errors='replace') as f:
                return pd.read_csv(f)
        except Exception as e1:
            logger.warning(f"Primary CSV read failed for {path} with encoding={enc}: {e1}", logger_names="signal_link")
            for fallback in ['utf-8', 'utf-8-sig', 'latin1']:
                try:
                    with open(path, 'r', encoding=fallback, errors='replace') as f:
                        return pd.read_csv(f)
                except Exception as e2:
                    last_err = e2
                    continue
            # re-raise last error if all fail
            raise last_err

    @staticmethod
    def _clean_property_value(value):
        try:
            import numpy as _np
            import pandas as _pd
            if value is None:
                return None
            if isinstance(value, _np.generic):
                return value.item()
            if isinstance(value, (_np.ndarray,)):
                return value.tolist()
            if _pd.isna(value):
                return None
            return value
        except Exception:
            return value

    def add_signal_link_to_neo4j(self,
                                 input_file: str = 'data/output/signal_links.csv',
                                 graph_file: str = 'data/input/graph.csv',
                                 embedding_property: str = 'embedding',
                                 similarity_output_file: str = 'data/output/signal_similarity_results.csv',
                                 checkpoint_file: str = 'data/process/signal_neo4j_checkpoint.json',
                                 resume: bool = True):
        # Load signal links
        links_df = self._read_csv_safe(input_file)

        # Load graph metadata and index by signal_name for exact match lookup
        graph_df = self._read_csv_safe(graph_file)
        if 'signal_name' not in graph_df.columns:
            raise ValueError("graph.csv must contain column 'signal_name'")
        graph_index = graph_df.set_index('signal_name')

        # Prepare similarity results CSV
        sim_fieldnames = [
            'signal_parsed', 'label', 'original_name', 'normalized_name',
            'candidate_rank', 'candidate_name', 'similarity'
        ]
        # Load checkpoint
        start_index = 0
        if resume and os.path.exists(checkpoint_file):
            try:
                with open(checkpoint_file, 'r', encoding='utf-8') as cf:
                    ck = json.load(cf)
                    start_index = int(ck.get('start_index', 0))
            except Exception as e:
                logger.warning(f"Failed to read checkpoint: {e}", logger_names="signal_link")
                start_index = 0

        # Ensure directory for similarity output
        os.makedirs(os.path.dirname(similarity_output_file), exist_ok=True)
        # Write header only when starting from scratch or file missing
        if start_index == 0 or not os.path.exists(similarity_output_file):
            with open(similarity_output_file, 'w', newline='', encoding='utf-8') as simf:
                writer = csv.DictWriter(simf, fieldnames=sim_fieldnames)
                writer.writeheader()

        # Cache nodes per label to avoid repeated DB hits
        label_to_nodes_cache: dict[str, list[dict]] = {}

        total_rows = len(links_df)
        remaining = max(0, total_rows - start_index)
        pbar = tqdm(total=remaining, desc="Signal→Neo4j", unit="row")

        # Iterate rows with checkpoint resume
        for idx in range(start_index, total_rows):
            row = links_df.iloc[idx]
            signal_parsed = row.get('signal_parsed')
            label = row.get('label')
            original_name = row.get('name')
            if pd.isna(signal_parsed) or pd.isna(label) or pd.isna(original_name):
                logger.warning(f"Skip row due to NaN columns: signal_parsed={signal_parsed}, label={label}, name={original_name}", logger_names="signal_link")
                continue

            normalized_name = self._normalize_to_camel(str(original_name))
            if not normalized_name:
                logger.warning(f"Skip row due to empty normalized name: original_name={original_name}", logger_names="signal_link")
                continue

            # Get embedding for normalized name
            try:
                query_emb = np.array(self.embedding_generator.get_embedding(normalized_name), dtype=float)
            except Exception as e:
                logger.error(f"Embedding failed for name={normalized_name}: {e}", logger_names="signal_link")
                continue

            # Fetch candidates for the given label
            label_str = str(label)
            if label_str not in label_to_nodes_cache:
                try:
                    label_to_nodes_cache[label_str] = self._fetch_nodes_with_embeddings_by_label(label_str, embedding_property)
                except Exception:
                    label_to_nodes_cache[label_str] = []
            nodes = label_to_nodes_cache.get(label_str, [])

            # Compute similarities
            sims: list[tuple[str, float]] = []
            for n in nodes:
                node_emb = np.array(n.get('embedding', []), dtype=float)
                if node_emb.size == 0:
                    continue
                sim = self._cosine_similarity(query_emb, node_emb)
                sims.append((n.get('name', ''), sim))

            sims.sort(key=lambda x: x[1], reverse=True)
            top10 = sims[:10]

            # Append similarity results
            with open(similarity_output_file, 'a', newline='', encoding='utf-8') as simf:
                writer = csv.DictWriter(simf, fieldnames=sim_fieldnames)
                for rank, (cand_name, sim) in enumerate(top10, start=1):
                    writer.writerow({
                        'signal_parsed': signal_parsed,
                        'label': label_str,
                        'original_name': original_name,
                        'normalized_name': normalized_name,
                        'candidate_rank': rank,
                        'candidate_name': cand_name,
                        'similarity': sim,
                    })
            # Update checkpoint after similarity write
            try:
                os.makedirs(os.path.dirname(checkpoint_file), exist_ok=True)
                with open(checkpoint_file, 'w', encoding='utf-8') as cf:
                    json.dump({'start_index': idx + 1}, cf, ensure_ascii=False, indent=2)
            except Exception as e:
                logger.warning(f"Failed to write checkpoint at index {idx}: {e}", logger_names="signal_link")

            # Graph metadata lookup by exact match on signal_name
            if str(signal_parsed) not in graph_index.index:
                logger.warning(f"No exact match in graph.csv for signal_parsed={signal_parsed}", logger_names="signal_link")
                continue

            meta = graph_index.loc[str(signal_parsed)]
            # If multiple rows match, meta can be DataFrame; handle by taking first
            if isinstance(meta, pd.DataFrame):
                meta = meta.iloc[0]

            # Extract required fields with safe defaults
            def safe_get(sr: pd.Series, key: str):
                return None if key not in sr or pd.isna(sr.get(key)) else sr.get(key)

            msg_id = safe_get(meta, 'msg_id')
            # signal_name is the index after set_index('signal_name')
            signal_name = str(getattr(meta, 'name', signal_parsed)) if not pd.isna(signal_parsed) else None
            signal_scale = safe_get(meta, 'signal_scale')
            signal_offset = safe_get(meta, 'signal_offset')
            signal_min = safe_get(meta, 'signal_min')
            signal_max = safe_get(meta, 'signal_max')
            signal_unit = safe_get(meta, 'signal_unit')
            signal_choices = safe_get(meta, 'signal_choices')
            inferred_desc = safe_get(meta, 'inferred_signal_description')

            # Create/Update Signal node
            if signal_name is None:
                logger.warning(f"Missing signal_name for signal_parsed={signal_parsed}; skip creating node and relation", logger_names="signal_link")
                continue
            # Clean values for Neo4j driver
            cleaned_props = {
                'description': self._clean_property_value(inferred_desc),
                'msg_id': self._clean_property_value(msg_id),
                'signal_scale': self._clean_property_value(signal_scale),
                'signal_offset': self._clean_property_value(signal_offset),
                'signal_min': self._clean_property_value(signal_min),
                'signal_max': self._clean_property_value(signal_max),
                'signal_unit': self._clean_property_value(signal_unit),
                'signal_choices': self._clean_property_value(signal_choices),
            }
            create_signal_query = """
            MERGE (s:Signal {name: $name})
            SET s += $props
            RETURN s
            """
            try:
                self.neo4j_handler.run_write(create_signal_query, {'name': str(signal_name), 'props': cleaned_props})
            except Exception as e:
                # If write fails, skip relation
                logger.error(f"Neo4j write failed creating/merging Signal(name={signal_name}): {e}", logger_names="signal_link")
                print("neo4j write error with exception.")
                continue

            # Create MONITORS relation to best candidate if similarity > 0
            if top10 and top10[0][1] > 0:
                best_name = top10[0][0]
                create_rel_query = f"""
                MATCH (s:Signal {{name: $signal_name}})
                MATCH (t:`{label_str}` {{name: $target_name}})
                MERGE (s)-[:MONITORS]->(t)
                """
                try:
                    self.neo4j_handler.run_write(create_rel_query, {
                        'signal_name': signal_name,
                        'target_name': best_name,
                    })
                except Exception:
                    # ignore relation creation errors for robustness
                    pass
            else:
                logger.info(f"No similar node found with positive similarity for name={normalized_name}, label={label_str}", logger_names="signal_link")

            # progress update
            pbar.update(1)

        pbar.close()