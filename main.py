from LLMAsAnalyst import LLMAsAnalyst


# 实例化LLMAsAnalyst
llm_analyst = LLMAsAnalyst()

# 测试 FNN 对应的查询（TPMS 查询，索引 7）
# 这将重新调用 LLM 并使用改进后的 JSON 解析逻辑
# results = llm_analyst.single_iterative_sql_generation(
#     query_index=7,  # TPMS 查询
#     retry_times=5,
#     max_iterations=3,
#     top_k_additional=6
# )

# llm_analyst.batch_generate_sql()
# llm_analyst.embedding_generator.add_embeddings_to_csv(
#     columns=["signal_name", "inferred_signal_description"], 
#     csv_file_path="data/input/graph_embedding.csv", 
#     embedding_column_name="name_description_embedding", 
#     batch_size=10)
llm_analyst.buildgraph()
llm_analyst.signalparse()
llm_analyst.batch_iterative_sql_generation()