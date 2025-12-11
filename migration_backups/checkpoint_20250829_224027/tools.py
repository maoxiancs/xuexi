from langchain_core.tools import tool
from neo4j import GraphDatabase
import os
from dotenv import load_dotenv
import json
from cache_manager import cache_manager

# 加载 .env 文件到环境变量
# 请确保 .env 文件位于项目的根目录下
load_dotenv()

# 从环境变量中获取 Neo4j 连接信息
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# 初始化 Neo4j 驱动
# 使用 try-except 块来处理潜在的连接错误
try:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    driver.verify_connectivity()
    print("Successfully connected to Neo4j database.")
except Exception as e:
    print(f"Failed to connect to Neo4j: {e}")
    driver = None

@tool
def execute_query(query: str, params: dict = {}, use_cache: bool = True) -> list:
    """
    执行给定的 Cypher 查询语句来查询 Neo4j 数据库，支持缓存。
    你需要提供一个 Cypher 查询语句和一个包含参数的字典。
    在查询硬件信息时，必须总是返回 purchase_url 属性。
    返回一个包含查询结果的列表，其中每个结果都是一个字典。
    
    Args:
        query: Cypher查询语句
        params: 查询参数字典
        use_cache: 是否使用缓存（默认True）
    """
    if not driver:
        return [{"error": "Neo4j driver not initialized. Check connection settings."}]

    # 尝试从缓存获取结果
    if use_cache:
        cached_result = cache_manager.get_query_result(query, params)
        if cached_result is not None:
            # 缓存命中，直接返回结果
            return cached_result

    print(f"--- Executing Cypher Query on Real Database ---")
    print(f"Query: {query}")
    print(f"Params: {params}")

    try:
        with driver.session() as session:
            result = session.run(query, params)
            # 将 Neo4j 的 Record 对象转换为标准的字典列表
            records = [record.data() for record in result]
            print(f"Result: {records}")
            print("-------------------------------------------------")
            
            # 缓存查询结果（仅在成功且有结果时缓存）
            if use_cache and records and not any("error" in record for record in records):
                cache_manager.cache_query_result(query, params, records)
            
            return records
    except Exception as e:
        error_message = f"Failed to execute query: {e}"
        print(error_message)
        return [{"error": error_message}]

# 在程序退出时关闭驱动连接
import atexit
atexit.register(lambda: driver.close() if driver else None)

# --- LLM 初始化 ---
from langchain_openai import ChatOpenAI

# 从环境变量中获取阿里云的API密钥
DASHSCOPE_API_KEY = os.getenv("ALIBABA_API_KEY")
DASHSCOPE_API_KEY2 = os.getenv("API_KEY")
# --- 🔧 修复：LLM工厂函数模式，避免全局连接池污染 ---

def create_fresh_llm_instance():
    """创建新的LLM思考实例，避免连接池污染"""
    # 保持使用thinking模型以处理复杂的预算规划逻辑
    return ChatOpenAI(
        # model="qwen3-235b-a22b-thinking-2507",
        api_key=DASHSCOPE_API_KEY2,
        model="glm-4.5",
        # base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        temperature=0.2,
        # streaming=False,
        request_timeout=300,
        # 🔥 关键修复：强制创建新连接，避免连接池污染
        max_retries=3,
        http_client=None  # 强制创建新HTTP客户端
    )

def create_fresh_structured_llm():
    """创建新的结构化LLM实例，避免连接池污染"""
    return ChatOpenAI(
        model="qwen3-235b-a22b-instruct-2507", 
        api_key=DASHSCOPE_API_KEY,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0.0,
        streaming=False,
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

# Fix: Backward compatibility proxy objects, ensuring new instances on each call
class LLMProxy:
    """LLM代理对象，每次调用都创建新实例"""
    
    def __init__(self, factory_func):
        self.factory_func = factory_func
        
    def invoke(self, *args, **kwargs):
        """代理invoke方法，每次调用创建新的LLM实例"""
        print(f"Creating new LLM instance via proxy...")
        instance = self.factory_func()
        return instance.invoke(*args, **kwargs)
    
    def with_structured_output(self, schema):
        """代理with_structured_output方法"""
        print(f"Creating new structured LLM instance via proxy...")
        instance = self.factory_func()
        return instance.with_structured_output(schema)
    
    def __getattr__(self, name):
        """代理其他属性和方法"""
        instance = self.factory_func()
        return getattr(instance, name)

# 创建向后兼容的全局代理对象
llm = LLMProxy(get_thinking_llm)
structured_llm = LLMProxy(get_structured_llm)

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