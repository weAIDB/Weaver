from src.Models import LLMClient, EmbeddingGenerator
import csv
import asyncio
# from src.utils.config_loader import ConfigLoader
import json
from tqdm import tqdm
import pandas as pd
import chardet

class EntityExtract:
    def __init__(self, llm_client: LLMClient, embedding_generator: EmbeddingGenerator, config, neo4j):
        self.llm_client = llm_client
        self.embedding_generator = embedding_generator
        self.config = config
        self.neo4j = neo4j
    def batch_extract(self, texts: list[str]):
        embeddings = self.embedding_generator.batch_generate(texts)
        return embeddings

    def detect_encoding(self, csv_path: str) -> str:
        with open(csv_path, 'rb') as f:
            rawdata = f.read(102400)  # Read up to 100KB for better detection without loading entire file
            result = chardet.detect(rawdata)
            return result['encoding'] if result['encoding'] else 'utf-8'

    def read_csv_batch(self, csv_path: str, columns: list[str], start_row: int, batch_size: int) -> list[str]:
        encoding = self.detect_encoding(csv_path)
        texts = []
        with open(csv_path, 'r', encoding=encoding, errors='replace', newline='') as f:
            reader = csv.DictReader(f)
            # 跳过前 start_row 行数据
            for _ in range(start_row):
                try:
                    next(reader)
                except StopIteration:
                    return []
            # 读取 batch_size 行
            for _ in range(batch_size):
                try:
                    row = next(reader)
                except StopIteration:
                    break
                # 将行映射为 signals_linking 期望的 key:value 结构
                # 配置中的列 -> 提示中的键
                key_mapping = {
                    "signal_name": "signal_name",
                    "inferred_signal_description": "signal_desc",
                    "msg_id": "msg_id",
                    "signal_offset": "signal_offset",
                    "signal_scale": "signal_scale",
                    "signal_min": "signal_min",
                    "signal_max": "signal_max",
                    "signal_unit": "signal_unit",
                    "signal_choices": "signal_choices",
                }
                obj = {}
                for col in columns:
                    mapped_key = key_mapping.get(col)
                    if not mapped_key:
                        continue
                    value = row.get(col, '')
                    if value is None:
                        value = ''
                    value_str = str(value).strip()
                    if value_str != '':
                        obj[mapped_key] = value_str
                # 仅当有 signal_desc 或 signal_name 时才认为是有效输入
                if obj.get("signal_desc") or obj.get("signal_name"):
                    texts.append(json.dumps(obj, ensure_ascii=False))
        return texts

    async def async_batch_entity_extract(self):
        config = self.config
        ent_config = config.get('entity_extraction', {})
        csv_path = ent_config.get('csv_path', 'data/input/graph.csv')
        csv_columns = ent_config.get('csv_columns', ['query'])
        batch_size = ent_config.get('batch_size', 10)
        max_concurrent = ent_config.get('max_concurrent_llm_calls', 5)
        checkpoint_file = ent_config.get('checkpoint_file', 'data/process/entity_extraction_checkpoint.json')  # 新增配置

        # 加载断点
        try:
            with open(checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
            all_results = checkpoint['results']
            start_row = checkpoint['start_row']
        except FileNotFoundError:
            all_results = []
            start_row = 0

        # 计算总行数（仅数据行，不含表头）
        encoding = self.detect_encoding(csv_path)
        with open(csv_path, 'r', encoding=encoding, errors='replace', newline='') as f:
            reader = csv.DictReader(f)
            total_rows = sum(1 for _ in reader)

        remaining_rows = max(0, total_rows - start_row)
        pbar = tqdm(total=remaining_rows, desc="Entity Extraction", unit="row")

        semaphore = asyncio.Semaphore(max_concurrent)

        while True:
            texts = self.read_csv_batch(csv_path, csv_columns, start_row, batch_size)
            if not texts:
                break

            async def process_text(text):
                async with semaphore:
                    # 输入结构说明（传入到 async_signal_link 的 text）
                    # 根据 prompts/prompt/prompt.yaml 中的 "signals_linking" 提示，{query} 理想形式为：
                    # 1) 单条或多条信号的 JSON 对象（或可被模型解析为等价结构的文本），典型包含以下键：
                    #    - signal_min: 信号最小值
                    #    - signal_scale: 信号缩放系数
                    #    - signal_offset: 信号偏移量
                    #    - signal_choices: 离散取值/含义（可为字典或类字典字符串）
                    #    - signal_desc: 信号描述（主要的语义来源）
                    #    - signal_name: 信号名称（模型会在输出中以此进行解析标注）
                    # 2) 如果为自然语言文本，也应能明确包含上述关键信息中的一部分（尤其是 signal_desc 与 signal_name），
                    #    以便模型按提示抽取实体。
                    # 因此这里传入的 text 应为：
                    # - 结构化 JSON 字符串，或
                    # - 含有信号名称与描述的可读文本（可由多列合并形成）。
                    return await self.llm_client.async_signal_link(text)

            tasks = [process_text(text) for text in texts]
            results = await asyncio.gather(*tasks)
            # 返回结构说明（来自 signals_linking 的期望）：
            # LLM 返回示例（精简）：
            # {
            #   "result": [
            #     {
            #       "signal_parsed": "WinFrntLeInitLossSts",
            #       "entities": [
            #         {"label": "Component", "name": "front left window component", "description": "..."},
            #         {"label": "Function",  "name": "anti-pinch system",            "description": "..."}
            #       ]
            #     }
            #   ]
            # }
            # 当前逻辑：不在此处展开/重组上述字段，而是直接累加原始响应对象，供后续统一处理。
            all_results.extend(results)
            start_row += len(texts)
            pbar.update(len(texts))

            # 保存断点
            with open(checkpoint_file, 'w') as f:
                json.dump({'start_row': start_row, 'results': all_results}, f)

        pbar.close()
        # 可选：处理完成后删除checkpoint
        # 汇总返回说明：此处返回的是各批次 LLM 原始响应的列表封装。
        # 若需严格对齐 signals_linking 的结构，可在上游调用处遍历 all_results，
        # 读取每个响应中的 "result" 数组，逐一汇聚其 "signal_parsed" 与对应 "entities"。
        return {'entities': all_results}  # 上游可按需解析展开