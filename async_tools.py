# -*- coding: utf-8 -*-
"""
异步工具模块
Phase 2.1a: 为数据库查询提供异步版本，保持与现有系统的兼容性
"""

import asyncio
import os
import json
import atexit
import concurrent.futures
from langchain_core.tools import tool
from dotenv import load_dotenv

# 导入异步基础设施
from async_neo4j_manager import get_async_neo4j_manager, async_execute_query
from async_infrastructure import AsyncInfrastructure, ImmutableGraphState

# 导入异步缓存管理器（移除同步依赖）
from async_cache_manager import (
    get_async_query_result,
    cache_async_query_result,
    async_cache_health_check
)

# 加载环境变量
load_dotenv()

# ================================
# 模块级线程池单例（复用，避免频繁创建销毁）
# ================================

# 🔥 关键优化：创建模块级单例ThreadPoolExecutor，供同步适配器复用
# 设置max_workers=2，足够处理偶尔的同步调用，避免资源浪费
_SYNC_EXECUTOR: concurrent.futures.ThreadPoolExecutor = concurrent.futures.ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="sync_adapter"
)

def _shutdown_sync_executor():
    """关闭模块级线程池（atexit注册）"""
    global _SYNC_EXECUTOR
    if _SYNC_EXECUTOR:
        print("[SHUTDOWN] 关闭同步适配器线程池...")
        _SYNC_EXECUTOR.shutdown(wait=True)
        print("[SHUTDOWN] 同步适配器线程池已关闭")

# 注册清理函数
atexit.register(_shutdown_sync_executor)

# ================================
# 异步工具函数
# ================================

@tool
async def async_execute_query_tool(query: str, params=None, use_cache: bool = True):
    """
    异步版本的Neo4j数据库查询工具

    执行给定的 Cypher 查询语句来查询 Neo4j 数据库，支持缓存。
    你需要提供一个 Cypher 查询语句和一个包含参数的字典。
    在查询硬件信息时，必须总是返回 purchase_url 属性。
    返回一个包含查询结果的列表，其中每个结果都是一个字典。

    Args:
        query: Cypher查询语句
        params: 查询参数字典
        use_cache: 是否使用缓存（默认True）
    """
    if params is None:
        params = {}
    # 🔧 集成异步缓存系统（真正异步）
    if use_cache:
        # 先尝试从异步缓存获取
        cached_result = await get_async_query_result(query, params)
        if cached_result is not None:
            print(f"[ASYNC CACHE] 使用异步缓存结果")
            return cached_result
    
    print(f"[ASYNC] 执行异步Neo4j查询")
    print(f"Query: {query}")
    print(f"Params: {params}")
    
    try:
        # 使用异步Neo4j管理器执行查询
        results = await async_execute_query(query, params, use_cache=False)  # 避免双重缓存

        print(f"[ASYNC] 查询返回 {len(results)} 条记录")

        # 添加logger输出到session日志
        try:
            from logger_config import get_project_logger, LOGGING_AVAILABLE
            if LOGGING_AVAILABLE:
                logger = get_project_logger("AsyncTools")
                logger.info(f"📊 数据库查询完成 | 返回记录数: {len(results)} | 使用缓存: {use_cache}")
        except Exception:
            pass  # 如果logger不可用，不影响主流程

        # 将结果缓存到异步缓存系统（真正异步）
        if use_cache and results and not any("error" in str(record) for record in results):
            await cache_async_query_result(query, params, results)

        return results
        
    except Exception as e:
        error_message = f"异步查询执行失败: {e}"
        print(f"[ASYNC ERROR] {error_message}")
        return [{"error": error_message}]

# ================================
# 独立查询函数 - 避免全局状态冲突  
# ================================

async def _execute_isolated_query(query: str, params=None, use_cache: bool = True):
    """
    在隔离环境中执行查询，避免事件循环冲突
    创建独立的数据库连接，不依赖全局管理器
    """
    if params is None:
        params = {}

    import os
    
    # 获取数据库连接信息
    NEO4J_URI = os.getenv("NEO4J_URI")
    NEO4J_USERNAME = os.getenv("NEO4J_USERNAME") 
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
    
    if not all([NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
        error_msg = "Neo4j连接信息不完整"
        print(f"[ERROR] {error_msg}")
        return [{"error": error_msg}]
    
    try:
        from neo4j import AsyncGraphDatabase
    except ImportError as import_error:
        error_msg = f"Neo4j异步驱动导入失败: {import_error}"
        print(f"[ERROR] {error_msg}")
        return [{"error": error_msg}]
    
    driver = None
    try:
        # 创建独立的驱动器实例
        driver = AsyncGraphDatabase.driver(
            NEO4J_URI, 
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
            max_connection_pool_size=1,  # 限制连接池大小
            connection_timeout=15.0,  # 增加连接超时时间
            max_transaction_retry_time=10.0  # 增加事务重试时间
        )
        
        # 验证连接
        await driver.verify_connectivity()
        
        # 执行查询
        async with driver.session() as session:
            result = await session.run(query, params or {})
            records = []
            async for record in result:
                records.append(record.data())
            
            return records
            
    except Exception as e:
        error_msg = f"数据库查询执行失败: {e}"
        print(f"[ERROR] {error_msg}")
        return [{"error": error_msg}]
    finally:
        if driver:
            try:
                await driver.close()
            except Exception as close_error:
                print(f"[WARNING] 数据库连接关闭失败: {close_error}")

# ================================
# 兼容性适配器
# ================================

class AsyncToolAdapter:
    """异步工具适配器 - 提供同步/异步混合调用支持"""
    
    @staticmethod
    def sync_execute_query(query: str, params=None, use_cache: bool = True):
        """
        同步兼容包装器 - 将异步查询包装为同步调用
        修复事件循环冲突问题

        🔥 关键优化：复用模块级线程池 _SYNC_EXECUTOR，避免每次创建销毁线程池的开销
        """
        if params is None:
            params = {}

        try:
            def run_async_query():
                """在新线程中运行异步查询"""
                try:
                    # 在新线程中创建新的事件循环和独立的连接
                    new_loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(new_loop)
                    try:
                        # 创建独立的数据库连接，避免共享状态
                        result = new_loop.run_until_complete(
                            _execute_isolated_query(query, params, use_cache)
                        )
                        return result
                    finally:
                        new_loop.close()
                        # 确保线程本地状态清理
                        asyncio.set_event_loop(None)
                except Exception as e:
                    print(f"[ERROR] 异步查询执行失败: {e}")
                    raise

            # 🔥 关键优化：使用全局线程池而非每次创建新的
            # 旧方式：with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            # 新方式：复用 _SYNC_EXECUTOR
            future = _SYNC_EXECUTOR.submit(run_async_query)
            result = future.result(timeout=60)  # 60秒超时，增加时间以应对网络延迟
            return result

        except concurrent.futures.TimeoutError as e:
            error_message = f"查询执行超时（60秒）: 可能是网络连接问题或查询过于复杂"
            print(f"[ERROR] {error_message}")
            return [{"error": error_message}]
        except Exception as e:
            error_message = f"同步适配器执行失败: {e}"
            print(f"[ERROR] {error_message}")
            return [{"error": error_message}]
    
    @staticmethod
    async def async_execute_query_safe(query: str, params=None, use_cache: bool = True):
        """
        安全的异步查询包装器 - 提供额外的错误处理和重试
        """
        if params is None:
            params = {}

        max_retries = 3
        base_delay = 1.0
        
        for attempt in range(max_retries):
            try:
                return await async_execute_query(query, params, use_cache)
            except Exception as e:
                if attempt == max_retries - 1:
                    error_message = f"异步查询重试{max_retries}次后仍失败: {e}"
                    print(f"[ASYNC RETRY ERROR] {error_message}")
                    return [{"error": error_message}]
                
                delay = base_delay * (2 ** attempt)
                print(f"[ASYNC RETRY] 第{attempt + 1}次尝试失败: {e}，{delay}秒后重试")
                await asyncio.sleep(delay)
        
        return [{"error": "未知错误"}]

# ================================
# 异步组件信息查询工具
# ================================

@tool
async def async_get_component_info(component_type: str, model_name: str):
    """
    异步版本：根据组件类型和型号名称，从数据库中获取该组件的详细信息。

    Args:
        component_type: 组件类型 (gpu, cpu, motherboard, ram, storage, case, cooler, psu)
        model_name: 型号名称

    Returns:
        包含组件详细信息的字典，或错误信息
    """
    label_mapping = {
        "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
        "ram": "Ram", "storage": "Storage", "case": "Case",
        "cooler": "Cooler", "psu": "PowerSupply"
    }

    label = label_mapping.get(component_type.lower())
    if not label:
        return {"error": f"未知的组件类型: {component_type}"}

    query = f'MATCH (n:{label}) WHERE n.model = $model_name OR n.name = $model_name RETURN n'
    params = {"model_name": model_name}

    try:
        # 使用异步查询工具
        result = await async_execute_query_tool.ainvoke({"query": query, "params": params, "use_cache": True})

        if result and not result[0].get('error'):
            # 如果查询成功且有结果，返回节点的所有属性
            if 'n' in result[0]:
                return result[0]['n']  # 返回节点的所有属性
            else:
                return {"error": f"查询结果格式异常"}

        return {"error": f"在数据库中找不到型号为 {model_name} 的 {component_type}。"}

    except Exception as e:
        error_message = f"查询组件信息时发生异常: {e}"
        print(f"[ASYNC ERROR] {error_message}")
        return {"error": error_message}

async def async_find_all_possible_upgrades(current_config, remaining_budget: float, personalization_data=None):
    """
    异步版本：根据当前配置和剩余预算，为所有组件并行查找所有价格更高且兼容的升级选项。支持个性化颜色约束。

    Args:
        current_config: 当前已选定的、包含所有组件详细信息的配置字典
        remaining_budget: 可用于升级的剩余预算
        personalization_data: 用户个性化偏好数据，包含颜色和品牌要求

    Returns:
        包含所有组件升级选项的字典
    """
    if current_config is None:
        current_config = {}
    if personalization_data is None:
        personalization_data = {}

    all_upgrades = {}
    LABEL_MAPPING = {
        "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
        "ram": "Ram", "storage": "Storage", "case": "Case",
        "cooler": "Cooler", "psu": "PowerSupply", "ssd": "Storage"
    }

    try:
        # 创建并发任务列表
        tasks = []
        component_types = []

        for component_type, current_component in current_config.items():
            label = LABEL_MAPPING.get(component_type)
            if not label or not current_component:
                continue

            current_price = current_component.get("price", 0)
            # 升级价上限 = "当前价格 + 剩余预算"
            max_price = current_price + remaining_budget

            # 基础查询与参数
            query = f"MATCH (n:{label}) WHERE n.price > $current_price AND n.price <= $max_price"
            params = {
                "current_price": float(current_price or 0),
                "max_price": float(max_price or 0),
            }

            # 对齐同步逻辑：加入兼容性约束
            if component_type == "motherboard":
                cpu_socket = current_config.get("cpu", {}).get("socket")
                ram_type = current_config.get("ram", {}).get("ram_type")
                if cpu_socket:
                    query += " AND n.socket = $cpu_socket"
                    params["cpu_socket"] = cpu_socket
                if ram_type:
                    query += " AND n.ram_type_supported = $ram_type"
                    params["ram_type"] = ram_type
                # Motherboard: 若有板型偏好，直接约束主板 form_factor
                if isinstance(personalization_data, dict) and isinstance(personalization_data.get("form_factor_preferences"), dict):
                    mb_ff = personalization_data["form_factor_preferences"].get("motherboard")
                    if mb_ff:
                        up = str(mb_ff).upper()
                        if "ITX" in up:
                            query += " AND n.form_factor = $mb_form_factor"
                            params["mb_form_factor"] = "ITX"
                        elif ("MATX" in up) or ("MICRO" in up) or ("M-ATX" in up):
                            query += " AND n.form_factor = $mb_form_factor"
                            params["mb_form_factor"] = "MATX"
                        elif "ATX" in up:
                            query += " AND n.form_factor = $mb_form_factor"
                            params["mb_form_factor"] = "ATX"
                        print(f"[FF] async_tools motherboard filter source=personalization ff={up}")
            elif component_type == "cpu":
                mb_socket = current_config.get("motherboard", {}).get("socket")
                if mb_socket:
                    query += " AND n.socket = $mb_socket"
                    params["mb_socket"] = mb_socket
            elif component_type == "ram":
                mb_ram_support = current_config.get("motherboard", {}).get("ram_type_supported")
                if mb_ram_support:
                    query += " AND n.ram_type = $mb_ram_support"
                    params["mb_ram_support"] = mb_ram_support
            elif component_type == "case":
                # Case: 优先使用个性化板型偏好，其次回退到主板板型
                target_ff = None
                if isinstance(personalization_data, dict) and isinstance(personalization_data.get("form_factor_preferences"), dict):
                    target_ff = personalization_data["form_factor_preferences"].get("case")
                if not target_ff:
                    target_ff = current_config.get("motherboard", {}).get("form_factor")
                if target_ff:
                    up = str(target_ff).upper()
                    if "ITX" in up:
                        query += " AND n.supported_form_factors = $case_ff"
                        params["case_ff"] = "ITX"
                    elif ("MATX" in up) or ("MICRO" in up) or ("M-ATX" in up):
                        query += " AND n.supported_form_factors IN $case_ff_list"
                        params["case_ff_list"] = ["ATX", "MATX"]
                    elif "ATX" in up:
                        query += " AND n.supported_form_factors = $case_ff"
                        params["case_ff"] = "ATX"
                    print(f"[FF] async_tools case filter source={'personalization' if (isinstance(personalization_data, dict) and isinstance(personalization_data.get("form_factor_preferences"), dict) and personalization_data["form_factor_preferences"].get("case")) else 'motherboard'} ff={up}")
            elif component_type == "gpu":
                # GPU: 检查个性化约束中的长度限制（ITX约束）
                itx_length_applied = False
                if isinstance(personalization_data, dict) and isinstance(personalization_data.get("component_preferences"), dict):
                    gpu_prefs = personalization_data["component_preferences"].get("gpu", {})
                    length_constraint = gpu_prefs.get("length_constraint")
                    if length_constraint and "≤320mm" in str(length_constraint):
                        # ITX约束：显卡长度≤320mm
                        query += " AND toFloat(coalesce(n.length_mm, '400')) <= $max_gpu_length"
                        params["max_gpu_length"] = 320.0
                        print(f"[GPU] async_tools gpu filter: ITX_length≤320mm")
                        itx_length_applied = True

                # GPU: 添加机箱长度兼容性约束（如果没有ITX约束的话）
                if not itx_length_applied:
                    case_obj = current_config.get("case", {})
                    if case_obj:
                        max_gpu_length = case_obj.get("max_gpu_length_mm")
                        if max_gpu_length:
                            try:
                                max_length = float(max_gpu_length)
                                if max_length > 0:
                                    query += " AND toFloat(coalesce(n.length_mm, '9999')) <= $max_gpu_length"
                                    params["max_gpu_length"] = max_length
                                    print(f"[GPU] async_tools gpu filter: max_length={max_length}mm")
                            except (ValueError, TypeError):
                                pass
                    else:
                        print(f"[GPU] async_tools gpu filter: no constraints applied")
            elif component_type == "cooler":
                # Cooler: CPU插槽兼容性和TDP要求
                cpu_obj = current_config.get("cpu", {})
                if cpu_obj:
                    cpu_socket = cpu_obj.get("socket")
                    if cpu_socket:
                        query += " AND n.supported_sockets CONTAINS $cpu_socket"
                        params["cpu_socket"] = cpu_socket
                    cpu_tdp_str = cpu_obj.get("tdp_watt", "0")
                    import re
                    match = re.search(r'(\d+)', str(cpu_tdp_str))
                    if match:
                        cpu_tdp = int(match.group(1))
                        query += " AND n.tdp_rating_watt >= $min_cooler_tdp"
                        params["min_cooler_tdp"] = cpu_tdp + 20
                        print(f"[COOLER] async_tools cooler filter: min_tdp={cpu_tdp + 20}W")
                # Case约束：散热器高度和AIO支持
                case_obj = current_config.get("case", {})
                if case_obj:
                    import re
                    def _parse_mm_val(v):
                        try:
                            mm = re.search(r'(\d+(?:\.\d+)?)', str(v or ''))
                            return float(mm.group(1)) if mm else 0.0
                        except Exception:
                            return 0.0
                    case_height_limit = _parse_mm_val(
                        case_obj.get('max_cpu_cooler_height_mm') or case_obj.get('cooler_clearance_mm') or case_obj.get('cpu_cooler_clearance_mm')
                    )
                    case_aio_support = _parse_mm_val(
                        case_obj.get('AIO_support') or case_obj.get('aio_support') or case_obj.get('max_radiator_size_mm') or case_obj.get('radiator_support_mm')
                    )
                    air_cond = "(n.type <> 'AIO' OR n.type IS NULL)"
                    if case_height_limit > 0:
                        params["case_height_limit"] = case_height_limit
                        air_cond = f"({air_cond} AND toFloat(n.height_mm) <= $case_height_limit)"
                    if case_aio_support <= 0:
                        # Case不支持AIO：限制为兼容的风冷
                        query += f" AND {air_cond}"
                        print(f"[COOLER] async_tools cooler filter: air_only, max_height={case_height_limit}mm")
                    else:
                        # Case支持AIO：允许兼容的AIO或风冷
                        params["case_aio_support"] = case_aio_support
                        aio_cond = f"(n.type = 'AIO' AND toFloat(n.radiator_size_mm) <= $case_aio_support)"
                        query += f" AND ({aio_cond} OR {air_cond})"
                        print(f"[COOLER] async_tools cooler filter: aio_support={case_aio_support}mm, air_max_height={case_height_limit}mm")
            elif component_type == "psu":
                # PSU: 功率要求（CPU + GPU + 200W余量）
                import re
                total_tdp = 50  # 基础功耗
                cpu_obj = current_config.get("cpu", {})
                if cpu_obj:
                    cpu_tdp_str = cpu_obj.get("tdp_watt", "0")
                    match = re.search(r'(\d+)', str(cpu_tdp_str))
                    if match:
                        total_tdp += int(match.group(1))
                gpu_obj = current_config.get("gpu", {})
                if gpu_obj:
                    gpu_tdp_str = gpu_obj.get("tdp_watt", "0")
                    match = re.search(r'(\d+)', str(gpu_tdp_str))
                    if match:
                        total_tdp += int(match.group(1))
                min_wattage = total_tdp + 200
                query += " AND CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= $min_wattage"
                params["min_wattage"] = min_wattage

                # PSU: 检查个性化约束中的长度限制（ITX约束 vs 标准约束）
                has_itx_constraint = False
                if isinstance(personalization_data, dict) and isinstance(personalization_data.get("component_preferences"), dict):
                    psu_prefs = personalization_data["component_preferences"].get("psu", {})
                    length_constraint = psu_prefs.get("length_constraint")
                    if length_constraint and "≤125mm" in str(length_constraint):
                        # ITX约束：电源长度≤125mm (SFX电源)
                        query += " AND toFloat(coalesce(n.length_mm, '150')) <= $psu_max_length"
                        params["psu_max_length"] = 125.0
                        print(f"[PSU] async_tools psu filter: min_wattage={min_wattage}W, ITX_length≤125mm")
                        has_itx_constraint = True

                # 🛡️ 鲁棒性增强：非ITX配置默认排除过小电源，避免误选SFX电源
                if not has_itx_constraint:
                    # 标准配置：电源长度≥140mm，排除SFX电源，确保ATX机箱兼容性
                    query += " AND (toFloat(coalesce(n.length_mm, '160')) >= $psu_min_length OR n.length_mm IS NULL)"
                    params["psu_min_length"] = 140.0
                    print(f"[PSU] async_tools psu filter: min_wattage={min_wattage}W, 标准配置≥140mm (排除SFX电源)")
            elif component_type == "storage":
                # Storage: 接口兼容性约束（基于主板M.2插槽支持）
                mb_obj = current_config.get("motherboard", {})
                if mb_obj:
                    if mb_obj.get("pcie_5_m2_slots", 0) > 0:
                        # PCIe 5.0 M.2插槽支持所有接口
                        pass
                    elif mb_obj.get("pcie_4_m2_slots", 0) > 0:
                        query += " AND n.interface IN $storage_interfaces"
                        params["storage_interfaces"] = ['PCIe 4.0', 'PCIe 3.0', 'SATA']
                        print(f"[STORAGE] async_tools storage filter: PCIe4_support")
                    elif mb_obj.get("pcie_3_m2_slots", 0) > 0:
                        query += " AND n.interface IN $storage_interfaces"
                        params["storage_interfaces"] = ['PCIe 3.0', 'SATA']
                        print(f"[STORAGE] async_tools storage filter: PCIe3_support")
                    else:
                        query += " AND n.interface = $storage_interface"
                        params["storage_interface"] = 'SATA'
                        print(f"[STORAGE] async_tools storage filter: SATA_only")

            # 颜色/个性化约束（沿用现有逻辑）
            if personalization_data and 'component_preferences' in personalization_data:
                component_prefs = personalization_data['component_preferences'].get(component_type, {})
                if component_prefs.get('color'):
                    # 将颜色要求映射到图属性（与同步逻辑一致：RAM 用 style_tags，其他除 CPU/Storage 外用 color 字段）
                    color = component_prefs['color']
                    if label == "Ram":
                        query += " AND (n.style_tags IS NOT NULL AND n.style_tags CONTAINS $color)"
                        params["color"] = color
                    elif label not in ["CPU", "Storage"]:
                        query += " AND (n.color IS NOT NULL AND n.color = $color)"
                        params["color"] = color

            # 🔧 品牌约束处理 - 修复专家优化节点品牌约束缺失问题
            # 按照async_enhanced_nodes.py:6620-6628的正确逻辑进行修复
            try:
                brand_to_apply = None

                # 方式1：从component_preferences中获取品牌（与初始配置阶段一致）
                if personalization_data and 'component_preferences' in personalization_data:
                    component_prefs = personalization_data['component_preferences'].get(component_type, {})
                    if isinstance(component_prefs, dict) and component_prefs.get('brand'):
                        brand_to_apply = component_prefs['brand']
                        print(f"[PERSONALIZATION] 从component_preferences获取{component_type}品牌: {brand_to_apply}")

                # 方式2：从brand_preferences中获取品牌（作为备选）
                if not brand_to_apply and personalization_data and 'brand_preferences' in personalization_data:
                    brand_prefs = personalization_data['brand_preferences'].get(component_type, [])
                    if isinstance(brand_prefs, list) and brand_prefs:
                        brand_to_apply = brand_prefs[0]  # 取第一个偏好品牌
                        print(f"[PERSONALIZATION] 从brand_preferences获取{component_type}品牌: {brand_to_apply}")
                    elif isinstance(brand_prefs, str):
                        brand_to_apply = brand_prefs
                        print(f"[PERSONALIZATION] 从brand_preferences获取{component_type}品牌: {brand_to_apply}")

                # 应用品牌约束 - 完全按照async_enhanced_nodes.py的逻辑
                if brand_to_apply:
                    if component_type == "cpu" and brand_to_apply in ['Intel', 'AMD']:
                        query += " AND n.brand = $brand"
                        params["brand"] = brand_to_apply.upper()
                        print(f"[PERSONALIZATION] CPU品牌约束已应用: {brand_to_apply}")
                    elif component_type == "gpu":
                        if brand_to_apply == 'NVIDIA':
                            query += " AND ANY(p IN $chip_patterns WHERE n.chip CONTAINS p)"
                            params["chip_patterns"] = ["RTX", "GTX"]
                            print(f"[PERSONALIZATION] GPU品牌约束已应用: NVIDIA (RTX/GTX)")
                        elif brand_to_apply == 'AMD':
                            query += " AND n.chip CONTAINS $chip_prefix"
                            params["chip_prefix"] = "RX"
                            print(f"[PERSONALIZATION] GPU品牌约束已应用: AMD (RX)")
                    else:
                        # 其他组件使用通用品牌约束
                        query += " AND n.brand = $brand"
                        params["brand"] = brand_to_apply
                        print(f"[PERSONALIZATION] {component_type}品牌约束已应用: {brand_to_apply}")

            except Exception as e:
                # 🛡️ 错误容错：品牌约束处理失败不应影响基础查询
                print(f"[PERSONALIZATION] 品牌约束处理异常: {e}")
                print(f"[PERSONALIZATION] 继续执行基础查询（无品牌限制）")

            query += " RETURN n ORDER BY n.price ASC LIMIT 10"
            # 执行异步查询
            task = async_execute_query_tool.ainvoke({"query": query, "params": params, "use_cache": True})
            tasks.append(task)
            component_types.append(component_type)

        # 并行执行所有查询
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理结果
        for i, result in enumerate(results):
            component_type = component_types[i]
            if isinstance(result, Exception):
                print(f"[ERROR] {component_type} 升级查询失败: {result}")
                all_upgrades[component_type] = []
            elif result and not any('error' in str(record) for record in result):
                # 提取节点数据
                upgrades = [record.get('n', {}) for record in result if 'n' in record]
                all_upgrades[component_type] = upgrades
            else:
                all_upgrades[component_type] = []

        return all_upgrades

    except Exception as e:
        error_message = f"查找升级选项时发生异常: {e}"
        print(f"[ASYNC ERROR] {error_message}")
        return {"error": error_message}

# ================================
# 异步LLM工具函数
# ================================

async def get_async_thinking_llm():
    """获取异步思考模型LLM实例（延迟创建，避免全局状态）"""
    try:
        print("Creating new async thinking LLM instance to avoid connection pool pollution")
        # 导入并返回异步thinking LLM，遵循同步模式的模式
        from tools import create_async_llm_instance
        return await create_async_llm_instance()
    except Exception as e:
        print(f"[ERROR] 获取异步thinking LLM失败: {e}")
        raise

async def get_async_structured_llm():
    """获取异步结构化模型LLM实例（延迟创建，避免全局状态）"""
    try:
        print("Creating new async structured LLM instance to avoid connection pool pollution")
        # 导入并返回异步structured LLM，使用结构化模型配置
        from langchain_openai import ChatOpenAI
        import os
        DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")

        return ChatOpenAI(
            model="qwen3-next-80b-a3b-instruct",
            api_key=DASHSCOPE_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=0.0,
            streaming=False,
            request_timeout=120,
            max_retries=3,
            http_client=None  # 强制创建新HTTP客户端
        )
    except Exception as e:
        print(f"[ERROR] 获取异步structured LLM失败: {e}")
        raise

# ================================
# 向后兼容性支持
# ================================

# 创建全局适配器实例
_adapter = AsyncToolAdapter()

# 提供与原tools.py相同的接口
async_execute_query_compat = _adapter.async_execute_query_safe
sync_execute_query_compat = _adapter.sync_execute_query

# ================================
# 测试和验证函数
# ================================

async def test_async_tool_compatibility():
    """测试异步工具的兼容性"""
    print("[TEST] 开始异步工具兼容性测试...")
    
    test_results = {
        "async_neo4j_connection": False,
        "async_query_execution": False,
        "cache_integration": False,
        "error_handling": False
    }
    
    try:
        # 测试1: 异步Neo4j连接
        print("\n[TEST 1] 测试异步Neo4j连接...")
        manager = await get_async_neo4j_manager()
        health = await manager.health_check()
        if health.get("status") == "healthy":
            test_results["async_neo4j_connection"] = True
            print("✅ 异步Neo4j连接正常")
        else:
            print("❌ 异步Neo4j连接失败，系统无法正常工作")
            test_results["async_neo4j_connection"] = False
        
        # 测试2: 异步查询执行
        print("\n[TEST 2] 测试异步查询执行...")
        test_query = "RETURN 1 as test_value"
        result = await async_execute_query(test_query, {})
        if result and len(result) > 0:
            test_results["async_query_execution"] = True
            print("✅ 异步查询执行正常")
        
        # 测试3: 缓存集成
        print("\n[TEST 3] 测试缓存集成...")
        cache_health = await async_cache_health_check()
        if cache_health:
            # 执行查询并检查缓存
            await async_execute_query_tool.ainvoke({
                "query": "RETURN 2 as cache_test",
                "params": {},
                "use_cache": True
            })
            # 再次执行相同查询，应该命中缓存
            cached_result = await get_async_query_result("RETURN 2 as cache_test", {})
            if cached_result:
                test_results["cache_integration"] = True
                print("✅ 缓存集成正常")
        else:
            print("ℹ️ 缓存功能未启用，跳过测试")
            test_results["cache_integration"] = True  # 无缓存也算正常
        
        # 测试4: 错误处理
        print("\n[TEST 4] 测试错误处理...")
        error_query = "INVALID CYPHER SYNTAX"
        error_result = await async_execute_query(error_query, {})
        if error_result and any("error" in str(r) for r in error_result):
            test_results["error_handling"] = True
            print("✅ 错误处理正常")
    
    except Exception as e:
        print(f"❌ 兼容性测试异常: {e}")
        import traceback
        traceback.print_exc()
    
    # 输出测试结果
    print("\n" + "="*50)
    print("📊 异步工具兼容性测试结果:")
    print("="*50)
    
    all_passed = True
    for test_name, result in test_results.items():
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{test_name}: {status}")
        if not result:
            all_passed = False
    
    overall_status = "✅ 全部通过" if all_passed else "⚠️ 部分失败"
    pass_rate = sum(test_results.values()) / len(test_results) * 100
    print(f"\n总体状态: {overall_status} (通过率: {pass_rate:.1f}%)")
    
    return test_results

def test_sync_adapter():
    """测试同步适配器"""
    print("[TEST] 开始同步适配器测试...")
    
    try:
        # 测试同步包装器
        result = _adapter.sync_execute_query("RETURN 3 as sync_test", {})
        if result and len(result) > 0:
            print("✅ 同步适配器工作正常")
            return True
        else:
            print("❌ 同步适配器测试失败")
            return False
    except Exception as e:
        print(f"❌ 同步适配器测试异常: {e}")
        return False

# ================================
# 演示函数
# ================================

async def demo_async_tools():
    """演示异步工具功能"""
    print("[DEMO] 异步工具功能演示")
    print("="*50)
    
    try:
        # 演示1: 异步工具调用
        print("\n[DEMO 1] 异步工具调用:")
        result1 = await async_execute_query_tool.ainvoke({
            "query": "MATCH (n:CPU) RETURN n.name as cpu_name, n.price as price LIMIT 3",
            "params": {},
            "use_cache": True
        })
        print(f"结果: {len(result1)} 条CPU记录")
        
        # 演示2: 同步适配器调用
        print("\n[DEMO 2] 同步适配器调用:")
        result2 = sync_execute_query_compat(
            "MATCH (n:GPU) RETURN n.name as gpu_name, n.price as price LIMIT 2",
            {}
        )
        print(f"结果: {len(result2)} 条GPU记录")
        
        # 演示3: 性能对比（如果可能）
        print("\n[DEMO 3] 缓存效果演示:")
        import time
        
        # 第一次查询
        start_time = time.time()
        await async_execute_query_tool.ainvoke({
            "query": "MATCH (n:Motherboard) RETURN count(n) as total",
            "params": {},
            "use_cache": True
        })
        first_time = time.time() - start_time
        
        # 第二次查询（应该命中缓存）
        start_time = time.time()
        await async_execute_query_tool.ainvoke({
            "query": "MATCH (n:Motherboard) RETURN count(n) as total", 
            "params": {},
            "use_cache": True
        })
        second_time = time.time() - start_time
        
        print(f"第一次查询: {first_time:.3f}s")
        print(f"第二次查询: {second_time:.3f}s")
        if second_time < first_time:
            speedup = first_time / second_time
            print(f"缓存加速: {speedup:.1f}x")
        
    except Exception as e:
        print(f"演示过程异常: {e}")
        import traceback
        traceback.print_exc()

# ================================
# 主入口
# ================================

async def main():
    """主测试函数"""
    print("🚀 异步工具模块测试启动...")
    
    # 运行兼容性测试
    compatibility_results = await test_async_tool_compatibility()
    
    # 运行同步适配器测试
    adapter_result = test_sync_adapter()
    
    # 运行功能演示
    await demo_async_tools()
    
    # 总结
    print("\n" + "="*50)
    print("📝 测试总结:")
    print("="*50)
    
    if all(compatibility_results.values()) and adapter_result:
        print("✅ 异步工具模块完全就绪，可以开始逐步迁移")
        print("📋 建议下一步: 开始迁移关键调用点")
    else:
        print("⚠️ 部分功能存在问题，需要调试后再进行迁移")
        print("🔧 建议: 检查Neo4j连接和缓存配置")

if __name__ == "__main__":
    import sys
    import io
    
    # 设置UTF-8编码
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    
    # 运行测试
    asyncio.run(main())

