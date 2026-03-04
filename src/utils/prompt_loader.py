import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional

class PromptLoader:
    """
    用于加载和管理 prompt 模板的类。
    支持从多个prompt文件中加载，可以灵活切换不同的prompt配置。
    
    使用示例:
        # 默认加载 prompt.yaml
        loader = PromptLoader()
        
        # 加载指定文件
        loader = PromptLoader(prompt_file="decompose.yaml")
        
        # 或使用完整路径
        loader = PromptLoader(prompt_path="/path/to/custom.yaml")
        
        # 切换到其他prompt文件
        loader.switch_prompt("decompose.yaml")
        
        # 列出所有可用的prompt文件
        files = loader.list_available_files()
    """
    
    def __init__(self, prompt_path: str = None, prompt_file: str = None):
        """
        初始化PromptLoader
        
        Args:
            prompt_path: prompt文件的完整路径（优先级最高）
            prompt_file: prompt文件名（如 "decompose.yaml"），会在默认目录中查找
                        如果都不指定，默认加载 "prompt.yaml"
        """
        # 默认prompt目录
        self.prompts_dir = Path(__file__).parent.parent.parent / "prompts" / "prompt"
        
        # 确定要加载的文件路径
        if prompt_path:
            # 使用完整路径
            self.prompt_path = Path(prompt_path)
        elif prompt_file:
            # 使用文件名，在默认目录中查找
            self.prompt_path = self.prompts_dir / prompt_file
        else:
            # 默认加载 prompt.yaml
            self.prompt_path = self.prompts_dir / "prompt.yaml"
        
        self.current_file = self.prompt_path.name
        self.prompts: Dict[str, Any] = {}
        self.load_prompts()
    
    def load_prompts(self) -> None:
        """从yaml文件加载prompt模板"""
        try:
            with open(self.prompt_path, 'r', encoding='utf-8') as f:
                self.prompts = yaml.safe_load(f)
            print(f"✓ 成功加载prompt文件: {self.current_file}")
        except FileNotFoundError:
            raise FileNotFoundError(f"未找到prompt文件: {self.prompt_path}")
        except yaml.YAMLError as e:
            raise Exception(f"YAML格式错误: {str(e)}")
        except Exception as e:
            raise Exception(f"加载prompt文件失败: {str(e)}")
    
    def get_prompt(self, prompt_name: str) -> str:
        """
        获取指定名称的prompt模板
        
        Args:
            prompt_name: prompt模板的名称
            
        Returns:
            对应的prompt模板字符串
            
        Raises:
            KeyError: 当找不到指定名称的prompt时
        """
        if prompt_name not in self.prompts:
            available = list(self.prompts.keys())
            raise KeyError(
                f"未找到名为 '{prompt_name}' 的prompt模板。\n"
                f"当前文件: {self.current_file}\n"
                f"可用的prompt: {available}"
            )
        return self.prompts[prompt_name]
    
    def get_all_prompts(self) -> Dict[str, Any]:
        """
        获取所有prompt模板
        
        Returns:
            包含所有prompt模板的字典
        """
        return self.prompts
    
    def reload_prompts(self) -> None:
        """重新加载当前prompt文件"""
        self.load_prompts()
    
    def switch_prompt(self, prompt_file: str) -> None:
        """
        切换到另一个prompt文件
        
        Args:
            prompt_file: prompt文件名（如 "decompose.yaml"）或完整路径
            
        Example:
            loader.switch_prompt("decompose.yaml")
        """
        # 检查是否是完整路径
        file_path = Path(prompt_file)
        if file_path.is_absolute() and file_path.exists():
            self.prompt_path = file_path
        else:
            # 在默认目录中查找
            self.prompt_path = self.prompts_dir / prompt_file
        
        if not self.prompt_path.exists():
            raise FileNotFoundError(f"未找到prompt文件: {self.prompt_path}")
        
        self.current_file = self.prompt_path.name
        self.load_prompts()
    
    def list_available_files(self) -> List[str]:
        """
        列出prompts目录下所有可用的yaml文件
        
        Returns:
            yaml文件名列表
        """
        if not self.prompts_dir.exists():
            return []
        
        yaml_files = [f.name for f in self.prompts_dir.glob("*.yaml")]
        return sorted(yaml_files)
    
    def get_current_file(self) -> str:
        """
        获取当前使用的prompt文件名
        
        Returns:
            当前文件名
        """
        return self.current_file
    
    def get_prompt_keys(self) -> List[str]:
        """
        获取当前prompt文件中所有可用的prompt键名
        
        Returns:
            prompt键名列表
        """
        return list(self.prompts.keys())
