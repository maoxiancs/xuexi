from langchain_core.tools import tool
from neo4j import GraphDatabase
import os
from dotenv import load_dotenv
import json
# 移除同步缓存导入，避免启动时创建同步Redis连接

# 加载 .env 文件到环境变量
# 请确保 .env 文件位于项目的根目录下
load_dotenv()

# 从环境变量中获取 Neo4j 连接信息
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# 不再使用同步Neo4j驱动，只使用异步基础设施
driver = None

@tool
def execute_query(query: str, params: dict = {}, use_cache: bool = True) -> list:
    """
    执行给定的 Cypher 查询语句来查询 Neo4j 数据库，支持缓存。
    🔥 Phase 1: 智能异步/同步混合执行模式
    
    你需要提供一个 Cypher 查询语句和一个包含参数的字典。
    在查询硬件信息时，必须总是返回 purchase_url 属性。
    返回一个包含查询结果的列表，其中每个结果都是一个字典。
    
    Args:
        query: Cypher查询语句
        params: 查询参数字典
        use_cache: 是否使用缓存（默认True）
    """
    
    # 🔥 强制异步模式 - 移除所有回退检查
    try:
        # 使用异步适配器的同步包装器
        adapter = AsyncToolAdapter()
        result = adapter.sync_execute_query(query, params, use_cache)
        
        # 检查结果有效性
        if result is None:
            raise Exception("数据库查询返回 None 结果")
        
        if not isinstance(result, list):
            raise Exception(f"数据库查询返回非列表结果: {type(result)}")
            
        if len(result) == 0:
            print(f"[ASYNC] 查询成功但无匹配记录")
            return []
        
        if len(result) == 1 and isinstance(result[0], dict) and result[0].get("error"):
            error_detail = result[0].get("error")
            print(f"[ASYNC ERROR] 数据库查询错误详情: {error_detail}")
            raise Exception(f"数据库查询错误: {error_detail}")
        
        print(f"[ASYNC] 查询成功，返回 {len(result)} 条记录")
        
        # 验证记录格式
        if result and isinstance(result[0], dict):
            sample_keys = list(result[0].keys())
            print(f"[ASYNC] 记录示例字段: {sample_keys}")
        
        return result
        
    except Exception as e:
        error_msg = f"数据库查询执行失败: {str(e)}"
        print(f"[ASYNC EXECUTION ERROR] {error_msg}")
        print(f"[DEBUG] 异常类型: {type(e)}")
        raise Exception(error_msg)

# 在程序退出时关闭驱动连接
import atexit
atexit.register(lambda: driver.close() if driver else None)

# --- LLM 初始化 ---
from langchain_openai import ChatOpenAI

# 从环境变量中获取阿里云的API密钥（统一命名）
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIBABA_API_KEY") or os.getenv("API_KEY")
if not DASHSCOPE_API_KEY:
    print("⚠️ 警告：未找到DASHSCOPE_API_KEY环境变量，请设置DASHSCOPE_API_KEY")

# --- 🔥 Phase 1: 集成异步基础设施 ---
# 检测 Neo4j 异步驱动可用性
try:
    from neo4j import AsyncGraphDatabase, AsyncSession
    NEO4J_ASYNC_AVAILABLE = True
except ImportError:
    NEO4J_ASYNC_AVAILABLE = False

try:
    from async_tools import AsyncToolAdapter, async_execute_query_compat
    from async_neo4j_manager import get_async_neo4j_manager
    ASYNC_INFRASTRUCTURE_AVAILABLE = True
    print("[ASYNC] Async infrastructure loaded, enabling hybrid async mode")
except ImportError as e:
    ASYNC_INFRASTRUCTURE_AVAILABLE = False
    print(f"[WARNING] Async infrastructure unavailable, fallback to sync mode: {e}")
    print(f"   - Neo4j async driver available: {NEO4J_ASYNC_AVAILABLE}")
    print(f"   - Neo4j URI: {NEO4J_URI}")

# --- 🔧 修复：LLM工厂函数模式，避免全局连接池污染 ---

def create_fresh_llm_instance():
    """创建新的LLM思考实例，避免连接池污染 - 使用新的thinking模型"""
    # 🚀 升级到新的thinking模型以处理复杂的预算规划逻辑
    return ChatOpenAI(
        api_key=DASHSCOPE_API_KEY,
        model="qwen3-next-80b-a3b-thinking",  # 升级到最新thinking模型
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0.2,
        # 🔥 关键修复：关闭流式输出，与ainvoke非流式调用方式对齐
        # 当前代码使用ainvoke（非流式），启用streaming会创建无消费的流式通道，浪费资源
        streaming=False,  # 与ainvoke调用方式一致
        # 🔧 thinking模型专用超时配置
        request_timeout=600,  # 10分钟，thinking模型需要更长思考时间
        max_retries=3,
        max_tokens=8192,  # 🔧 修复：直接传递max_tokens参数
        http_client=None,  # 强制创建新HTTP客户端
        # 🔧 修复：移除DashScope专用参数，保持OpenAI兼容性
    )

# 🔥 Phase 1: 异步LLM支持
async def create_async_llm_instance():
    """创建异步LLM实例 - 强制异步模式，非流式调用优化"""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        api_key=DASHSCOPE_API_KEY,
        model="qwen3-next-80b-a3b-thinking",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        # 🔥 关键修复：关闭流式输出，与ainvoke非流式调用方式对齐
        # 当前代码使用ainvoke（非流式），启用streaming会创建无消费的流式通道
        # 导致：1) 浪费连接资源 2) 假"智能超时"（未真正消费token流）
        streaming=False,  # 与ainvoke调用方式一致
        temperature=0.2,
        # 🔧 thinking模型专用超时配置（考虑思考时间）
        request_timeout=600,  # 10分钟，thinking模型需要更长思考时间
        max_retries=3,
        max_tokens=8192,  # 🔧 修复：直接传递max_tokens参数
        http_client=None,
        # 🔧 修复：移除DashScope专用参数，保持OpenAI兼容性
    )

class HybridLLMAdapter:
    """混合LLM适配器 - 智能选择异步或同步执行"""
    
    def __init__(self):
        self._async_llm_cache = None
        self._sync_llm_cache = None
    
    async def ainvoke(self, messages, **kwargs):
        """异步调用LLM - 强制异步模式"""
        if self._async_llm_cache is None:
            self._async_llm_cache = await create_async_llm_instance()

        print("[ASYNC LLM] 使用异步LLM实例")
        return await self._async_llm_cache.ainvoke(messages, **kwargs)
    
    def invoke(self, messages, **kwargs):
        """同步调用已禁用 - 强制异步模式"""
        raise RuntimeError("同步LLM调用已被禁用。请使用异步方法 ainvoke()。")

# 创建混合LLM适配器实例
_hybrid_llm_adapter = HybridLLMAdapter()

def create_fresh_structured_llm():
    """创建新的结构化LLM实例，避免连接池污染"""
    return ChatOpenAI(
        model="qwen3-next-80b-a3b-instruct",
        api_key=DASHSCOPE_API_KEY,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0.0,
        streaming=False,  # 修复: 关闭流式，避免结构化输出解析问题
        request_timeout=120,
        # 🔥 关键修复：强制创建新连接，避免连接池污染
        max_retries=3,
        http_client=None  # 强制创建新HTTP客户端
    )

def get_thinking_llm():
    """获取思考LLM实例（延迟创建，避免全局状态）"""
    print("Creating new thinking LLM instance to avoid connection pool pollution")
    return create_fresh_llm_instance()

def get_structured_llm():  
    """获取结构化LLM实例（延迟创建，避免全局状态）"""
    print("Creating new structured LLM instance to avoid connection pool pollution")
    return create_fresh_structured_llm()

# 🔥 Phase 1: 混合异步LLM代理 - 替换传统代理
class HybridLLMProxy:
    """混合异步LLM代理对象 - 智能选择异步或同步执行"""
    
    def __init__(self, factory_func, is_structured=False):
        self.factory_func = factory_func
        self.is_structured = is_structured
        self._hybrid_adapter = _hybrid_llm_adapter
        
    def invoke(self, *args, **kwargs):
        """代理invoke方法 - 禁用同步调用"""
        raise RuntimeError(f"[HYBRID PROXY] 同步LLM调用已被禁用。请使用异步方法 ainvoke()。")
    
    async def ainvoke(self, *args, **kwargs):
        """异步代理调用 - 强制异步模式"""
        print(f"[ASYNC PROXY] 异步{'结构化' if self.is_structured else '思考'}LLM调用")
        return await self._hybrid_adapter.ainvoke(*args, **kwargs)
    
    def with_structured_output(self, schema):
        """代理with_structured_output方法 - 强制异步模式"""
        print(f"[HYBRID PROXY] 创建结构化输出LLM...")
        instance = self.factory_func()
        return instance.with_structured_output(schema)
    
    def __getattr__(self, name):
        """代理其他属性和方法"""
        instance = self.factory_func()
        return getattr(instance, name)

# 🔥 Phase 1: 创建混合异步代理对象 (向后兼容)
llm = HybridLLMProxy(get_thinking_llm)
structured_llm = HybridLLMProxy(get_structured_llm, is_structured=True)

print("LLM proxy objects initialized - fresh instances will be created on each call")

# --- 为LLM定义的优化工具 ---

from pydantic import BaseModel, Field

@tool
def get_component_info(component_type: str, model_name: str) -> dict:
    """根据组件类型和型号名称，从数据库中获取该组件的详细信息。"""
    label = {
        "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
        "ram": "Ram", "storage": "Storage", "case": "Case",
        "cooler": "Cooler", "psu": "PowerSupply"
    }.get(component_type.lower())

    if not label:
        return {"error": f"未知的组件类型: {component_type}"}

    query = f'MATCH (n:{label}) WHERE n.model = $model_name OR n.name = $model_name RETURN n'
    result = execute_query.invoke({"query": query, "params": {"model_name": model_name}})
    
    if result and not result[0].get('error'):
        return result[0]['n'] # 返回节点的所有属性
    return {"error": f"在数据库中找不到型号为 {model_name} 的 {component_type}。"}

class UpgradeSchema(BaseModel):
    """用于寻找所有兼容升级选项的工具的输入模式。"""
    current_config: dict = Field(description="当前已选定的、包含所有组件详细信息的配置字典。")
    remaining_budget: float = Field(description="可用于升级的剩余预算。")
    personalization_data: dict = Field(default={}, description="用户个性化偏好数据，包含颜色和品牌要求。")

@tool(args_schema=UpgradeSchema)
def find_all_possible_upgrades(current_config: dict, remaining_budget: float, personalization_data: dict = {}) -> dict:
    """根据当前配置和剩余预算，为所有组件并行查找所有价格更高且兼容的升级选项。支持个性化颜色约束。"""
    
    all_upgrades = {}
    LABEL_MAPPING = {
        "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
        "ram": "Ram", "storage": "Storage", "case": "Case",
        "cooler": "Cooler", "psu": "PowerSupply", "ssd": "Storage"
    }
    
    for component_type, current_component in current_config.items():
        label = LABEL_MAPPING.get(component_type)
        if not label or not current_component:
            continue

        current_price = current_component.get("price", 0)
        # 升级后的价格上限是“当前价格 + 剩余预算”
        max_price = current_price + remaining_budget

        # 基础查询
        query = f"MATCH (n:{label}) WHERE n.price > {current_price} AND n.price <= {max_price}"

        # --- 添加针对每个组件的兼容性约束 ---
        temp_state_for_check = {"locked_components": current_config}
        if component_type == "motherboard":
            cpu_socket = current_config.get("cpu", {}).get("socket")
            ram_type = current_config.get("ram", {}).get("ram_type")
            if cpu_socket: query += f" AND n.socket = '{cpu_socket}'"
            if ram_type: query += f" AND n.ram_type_supported = '{ram_type}'"
        
        elif component_type == "cpu":
            mb_socket = current_config.get("motherboard", {}).get("socket")
            if mb_socket: query += f" AND n.socket = '{mb_socket}'"

        elif component_type == "ram":
            mb_ram_support = current_config.get("motherboard", {}).get("ram_type_supported")
            if mb_ram_support: query += f" AND n.ram_type = '{mb_ram_support}'"
        
        # --- 添加个性化颜色约束 ---
        if personalization_data:
            # 优先检查组件特定颜色要求
            component_prefs = personalization_data.get('component_preferences', {})
            if component_type in component_prefs and component_prefs[component_type].get('color'):
                required_color = component_prefs[component_type]['color']
                # 根据组件类型应用颜色过滤
                if label == "Ram":
                    query += f" AND (n.style_tags IS NOT NULL AND n.style_tags CONTAINS '{required_color}')"
                elif label not in ["CPU", "Storage"]:  # CPU和存储通常没有颜色属性
                    query += f" AND (n.color IS NOT NULL AND n.color = '{required_color}')"
                print(f"  [PERSONALIZATION] {component_type} 升级选项限制为{required_color}")
            
            # 如果没有组件特定要求，检查全局颜色偏好
            elif not component_prefs and personalization_data.get('color_preferences'):
                colors = personalization_data['color_preferences']
                if isinstance(colors, list) and colors and label not in ["CPU", "Storage"]:
                    required_color = colors[0]
                    if label == "Ram":
                        query += f" AND (n.style_tags IS NOT NULL AND n.style_tags CONTAINS '{required_color}')"
                    else:
                        query += f" AND (n.color IS NOT NULL AND n.color = '{required_color}')"
                    print(f"  [GLOBAL PERSONALIZATION] {component_type} 升级选项限制为{required_color}")

        query += f" RETURN n ORDER BY n.price ASC LIMIT 10"
        
        try:
            results = execute_query(query, {})
            # execute_query 返回的是字典列表，我们需要提取出节点本身
            component_nodes = [res.get('n') for res in results if res.get('n')]
            if component_nodes:
                all_upgrades[component_type] = component_nodes
        except Exception as e:
            print(f"Error finding upgrades for {component_type}: {e}")

    print(f"--- Found possible upgrades: { {k: len(v) for k, v in all_upgrades.items()} } ---")
    return all_upgrades