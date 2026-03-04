import json
from typing import Any, Union, Dict, List

def smart_json_parse(json_content: Union[str, dict, list]) -> Any:
    """智能解析JSON内容并转换为对应的Python数据类型
    
    Args:
        json_content: JSON字符串或已经是字典/列表的数据
        
    Returns:
        解析后的Python数据类型(dict, list, str, int, float, bool, None)
    """
    
    # 如果输入已经是字典或列表,直接返回
    if isinstance(json_content, (dict, list)):
        return json_content
        
    try:
        # 尝试解析JSON字符串
        if isinstance(json_content, str):
            parsed_data = json.loads(json_content)
            return parsed_data
            
    except json.JSONDecodeError as e:
        # JSON解析失败时返回原始内容
        return json_content
        
    # 其他类型直接返回
    return json_content

def save_to_json(data: Any, filepath: str, ensure_ascii: bool = False) -> None:
    """将Python数据保存为JSON文件
    
    Args:
        data: 要保存的Python数据
        filepath: 保存的文件路径
        ensure_ascii: 是否确保ASCII编码,默认False以支持中文
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=ensure_ascii, indent=2)

def load_from_json(filepath: str) -> Any:
    """从JSON文件加载数据
    
    Args:
        filepath: JSON文件路径
        
    Returns:
        解析后的Python数据
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)
