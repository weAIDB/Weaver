from sentence_transformers import SentenceTransformer
from src.utils.neo4jhandler import Neo4jHandler
from typing import List
from tqdm import tqdm
from enum import Enum
# import os
from openai import OpenAI
import asyncio
import aiohttp
import pandas as pd

class Provider(Enum):
    DASHSCOPE = "dashscope"
    OPENAI = "openai"
    HUGGINGFACE = "huggingface"
    SENTENCE_TRANSFORMERS = "sentence_transformers"
    AZURE = "azure"
    GPT4ALL = "gpt4all"
    CUSTOM = "custom"


class EmbeddingGenerator:
    def __init__(self, neo4j_handler, config):
        self.neo4j = neo4j_handler
        self.embedding_config = config.get("embedding_model", {})
        self.provider = self.embedding_config.get("provider", "sentence_transformers")
        self.model_name = self.embedding_config.get("model", "all-MiniLM-L6-v2")
        print(f"Embedding config: {self.embedding_config}")
        
        # 初始化模型
        self._init_model()

    def _init_model(self):
        """初始化embedding模型"""
        try:
            if self.provider == Provider.SENTENCE_TRANSFORMERS.value:
                self.model = SentenceTransformer(self.model_name)
                print(f"Initialized SentenceTransformer with model: {self.model_name}")
            elif self.provider == Provider.OPENAI.value:
                # OpenAI模型不需要预加载，在调用时创建客户端
                self.model = None
                print(f"Using OpenAI embedding model: {self.model_name}")
            else:
                print(f"Provider {self.provider} not fully implemented, falling back to sentence_transformers")
                self.provider = Provider.SENTENCE_TRANSFORMERS.value
                self.model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception as e:
            print(f"Error initializing embedding model: {e}")
            # 降级到默认模型
            self.provider = Provider.SENTENCE_TRANSFORMERS.value
            self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def get_embedding(self, text: str) -> List[float]:
        """生成单个文本的embedding"""
        try:
            if not text or not text.strip():
                # 返回零向量
                if self.provider == Provider.OPENAI.value:
                    dimensions = self.embedding_config.get("dimensions", 1024)
                else:
                    dimensions = 384  # sentence-transformers默认维度
                return [0.0] * dimensions
                
            if self.provider == Provider.OPENAI.value:
                client = OpenAI(
                    api_key=self.embedding_config.get("api_key"),
                    base_url=self.embedding_config.get("api_base"),
                )
                response = client.embeddings.create(
                    model=self.model_name,
                    input=text,
                    dimensions=self.embedding_config.get("dimensions", 1024),
                    encoding_format=self.embedding_config.get("encoding_format", "float"),
                )
                return response.data[0].embedding
            elif self.provider == Provider.SENTENCE_TRANSFORMERS.value:
                if self.model is None:
                    self._init_model()
                embedding = self.model.encode(text)
                return embedding.tolist() if hasattr(embedding, 'tolist') else list(embedding)
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
        except Exception as e:
            print(f"Error generating embedding: {e}")
            # 返回零向量作为fallback
            dimensions = self.embedding_config.get("dimensions", 384)
            return [0.0] * dimensions

    # def list_to_np(self, list):
    #     return np.array(list, dtype=np.float32)
    async def async_get_embeddings(self, texts: list) -> list:
        """异步生成多个文本的embedding"""
        try:
            if self.provider == Provider.OPENAI.value:
                async with aiohttp.ClientSession() as session:
                    url = self.embedding_config.get("api_base") + "/embeddings"
                    headers = {"Authorization": f"Bearer {self.embedding_config.get('api_key')}", "Content-Type": "application/json"}
                    payload = {
                        "model": self.model_name,
                        "input": texts,
                        "dimensions": self.embedding_config.get("dimensions", 1024),
                        "encoding_format": self.embedding_config.get("encoding_format", "float")
                    }
                    async with session.post(url, json=payload, headers=headers) as resp:
                        data = await resp.json()
                        return [item["embedding"] for item in data["data"]]
            elif self.provider == Provider.SENTENCE_TRANSFORMERS.value:
                if self.model is None:
                    self._init_model()
                loop = asyncio.get_event_loop()
                embeddings = await loop.run_in_executor(None, self.model.encode, texts)
                # 确保返回的是列表格式
                if hasattr(embeddings, 'tolist'):
                    return embeddings.tolist()
                else:
                    return [emb.tolist() if hasattr(emb, 'tolist') else list(emb) for emb in embeddings]
            else:
                # 其他provider可按需扩展
                return [[] for _ in texts]
        except Exception as e:
            print(f"Error in async embedding: {e}")
            return [[] for _ in texts]

    def add_embeddings_to_neo4j(self, labels, properties, embedding_property_name='embedding', batch_size=10):
        #TODO: batch_size暴露在config中，相关逻辑
        label_condition = " OR ".join([f"n:{label}" for label in labels])
        property_selections = ", ".join([f"n.{prop} AS {prop}" for prop in properties])
        id_query = f"""
        MATCH (n)
        WHERE {label_condition} AND n.{embedding_property_name} IS NULL
        RETURN n
        """
        all_ids = [record["elementId"] for record in self.neo4j.run_query(id_query)]
        total_ids = len(all_ids)
        if not total_ids:
            print("No nodes requiring embeddings")
            return
        pbar = tqdm(total=total_ids, desc="Embedding Progress")
        processed_ids = set()
        async def process_batches():
            nonlocal all_ids
            while all_ids:
                batch_ids = all_ids[:batch_size]
                all_ids = all_ids[batch_size:]
                query = f"""
                UNWIND $ids AS id
                MATCH (n) WHERE elementId(n) = id
                RETURN n
                """
                result = self.neo4j.run_query(query, {"ids": batch_ids})
                records = list(result)
                texts = [", ".join(str(record["properties"].get(prop, '')) for prop in properties) for record in records]
                try:
                    embeddings = await self.async_get_embeddings(texts)
                except Exception as e:
                    print(f"Error in async embedding: {str(e)}")
                    embeddings = [[] for _ in texts]
                update_data = []
                for record, embedding in zip(records, embeddings):
                    update_data.append({"elementId": record["elementId"], "embedding_value": embedding, "prop_name": embedding_property_name})
                try:
                    with self.neo4j.driver.session() as session:
                        with session.begin_transaction() as tx:
                            tx.run("""
                            UNWIND $data AS row
                            MATCH (n) WHERE elementId(n) = row.elementId
                            SET n[row.prop_name] = row.embedding_value
                            """, data=update_data)
                            tx.commit()
                    pbar.update(len(update_data))
                    processed_ids.update([d["elementId"] for d in update_data])
                except Exception as e:
                    print(f"Batch update failed: {str(e)}. Retrying later.")
                    all_ids.extend([d["elementId"] for d in update_data])
        asyncio.run(process_batches())
        pbar.close()
        if len(processed_ids) != total_ids:
            print(f"Warning: Only {len(processed_ids)}/{total_ids} nodes processed")

    def add_embeddings_to_csv(self, columns: List[str], embedding_column_name: str, csv_file_path: str, batch_size: int = 10):
        """
        为CSV文件添加embeddings
        
        Args:
            columns: 用于生成embedding的列名列表
            embedding_column_name: 存储embedding的新列名
            batch_size: 异步处理的批次大小
            csv_file_path: CSV文件路径
        """
        try:
            # 1. 读取CSV文件
            print(f"Reading CSV file: {csv_file_path}")
            df = pd.read_csv(csv_file_path)
            
            # 检查指定的列是否存在
            missing_columns = [col for col in columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Columns not found in CSV: {missing_columns}")
            
            # 检查embedding列是否已存在
            if embedding_column_name in df.columns:
                print(f"Warning: Column '{embedding_column_name}' already exists, it will be overwritten")
            
            total_rows = len(df)
            print(f"Total rows to process: {total_rows}")
            
            # 2. 准备文本数据（合并指定列）
            texts = []
            for idx, row in df.iterrows():
                text_parts = [str(row[col]) if pd.notna(row[col]) else '' for col in columns]
                combined_text = ", ".join(text_parts)
                texts.append(combined_text)
            
            # 3. 批量生成embeddings
            all_embeddings = []
            pbar = tqdm(total=total_rows, desc="Generating embeddings")
            
            async def process_all_batches():
                nonlocal all_embeddings
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i + batch_size]
                    try:
                        batch_embeddings = await self.async_get_embeddings(batch_texts)
                        all_embeddings.extend(batch_embeddings)
                        pbar.update(len(batch_texts))
                    except Exception as e:
                        print(f"Error processing batch {i//batch_size}: {e}")
                        # 使用零向量作为fallback
                        dimensions = self.embedding_config.get("dimensions", 384)
                        all_embeddings.extend([[0.0] * dimensions for _ in batch_texts])
                        pbar.update(len(batch_texts))
            
            asyncio.run(process_all_batches())
            pbar.close()
            
            # 4. 将embeddings添加到DataFrame
            df[embedding_column_name] = all_embeddings
            
            # 5. 保存回CSV文件
            print(f"Saving embeddings to CSV file: {csv_file_path}")
            df.to_csv(csv_file_path, index=False)
            print(f"Successfully added embeddings to column '{embedding_column_name}'")
            
        except Exception as e:
            print(f"Error in add_embeddings_to_csv: {e}")
            raise
