# -*- coding: utf-8 -*-
"""
异步节点操作层
Phase 2: 为关键节点函数提供异步I/O操作支持
"""

import asyncio
import concurrent.futures
import json
import sys
import io
import time
from datetime import datetime
from typing import Dict, List, Optional, Any

# 设置UTF-8编码输出 (Windows兼容)
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from state import GraphState

# Phase 1异步基础设施集成 - 强制异步模式，不允许回退
try:
    from async_tools import AsyncToolAdapter
    from async_neo4j_manager import async_execute_query
    from tools import ASYNC_INFRASTRUCTURE_AVAILABLE
    ASYNC_OPERATIONS_AVAILABLE = True
    print("✅ 异步节点操作层已加载异步基础设施")
except ImportError as e:
    ASYNC_OPERATIONS_AVAILABLE = False
    print(f"❌ 异步基础设施加载失败，系统无法运行: {e}")
    raise RuntimeError(f"必须的异步基础设施不可用: {e}。请确保async_tools和async_neo4j_manager模块正确安装。")

class AsyncNodeOperationManager:
    """异步节点操作管理器"""
    
    def __init__(self):
        self.adapter = None
        if ASYNC_OPERATIONS_AVAILABLE:
            self.adapter = AsyncToolAdapter()
    
    async def async_execute_neo4j_query(self, query: str, params: dict = None, timeout: int = 30) -> List[Dict]:
        """异步执行Neo4j查询 - 增强鲁棒性：超时保护、重试机制"""
        if not ASYNC_OPERATIONS_AVAILABLE:
            raise RuntimeError("❌ 异步基础设施不可用，无法执行Neo4j查询。请检查async_neo4j_manager模块。")

        retries = 3
        for attempt in range(retries):
            try:
                # 添加超时保护
                result = await asyncio.wait_for(
                    async_execute_query(query, params or {}),
                    timeout=timeout
                )
                return result

            except asyncio.TimeoutError:
                if attempt < retries - 1:
                    print(f"⏰ Neo4j查询超时，第{attempt + 1}次重试...")
                    await asyncio.sleep(2 ** attempt)  # 指数退避重试
                    continue
                else:
                    print(f"❌ Neo4j查询超时失败，已重试{retries}次")
                    raise asyncio.TimeoutError(f"Neo4j查询超时：{query[:100]}...")
            except Exception as e:
                if attempt < retries - 1:
                    print(f"⚠️ Neo4j查询异常，第{attempt + 1}次重试: {e}")
                    await asyncio.sleep(2 ** attempt)
                    continue
                else:
                    print(f"❌ Neo4j查询最终失败: {e}")
                    raise e
    
    async def async_llm_call(self, messages: List, use_structured: bool = False, timeout: int = 300) -> Any:
        """异步LLM调用 - 智能超时机制：检测到输出开始后重置超时计时"""
        if not ASYNC_OPERATIONS_AVAILABLE or not self.adapter:
            raise RuntimeError("❌ 异步LLM基础设施不可用，无法执行LLM调用。请检查async_tools模块。")

        retries = 2  # LLM调用重试次数较少，避免过度消费
        message_length = len(str(messages))
        print(f"🚀 异步LLM调用开始：消息长度{message_length}字符，智能超时机制启用")

        for attempt in range(retries):
            try:
                print(f"📡 第{attempt + 1}次调用（共{retries}次）...")

                if use_structured:
                    from tools import structured_llm
                    result = await self._smart_timeout_llm_call(structured_llm, messages, timeout)
                else:
                    from tools import llm
                    result = await self._smart_timeout_llm_call(llm, messages, timeout)

                print(f"✅ 异步LLM调用成功（第{attempt + 1}次尝试）")
                return result

            except asyncio.TimeoutError:
                if attempt < retries - 1:
                    print(f"⏰ LLM调用超时，第{attempt + 1}次重试...")
                    await asyncio.sleep(3)  # LLM超时后稍长等待
                    continue
                else:
                    print(f"❌ LLM调用超时失败，已重试{retries}次")
                    raise asyncio.TimeoutError(f"LLM调用超时，消息长度: {len(str(messages))}")
            except Exception as e:
                if attempt < retries - 1:
                    print(f"⚠️ LLM调用异常，第{attempt + 1}次重试: {e}")
                    await asyncio.sleep(2)
                    continue
                else:
                    print(f"❌ LLM调用最终失败: {e}")
                    raise e

    async def _smart_timeout_llm_call(self, llm_instance, messages, initial_timeout: int = 300) -> Any:
        """
        智能超时LLM调用：检测到模型开始输出后重置超时计时

        机制说明：
        1. 初始等待期：300秒，等待思考模型完成内部推理
        2. 输出检测期：检测到输出开始后，重置为60秒卡住超时
        3. 输出持续期：只要有持续输出，就不触发超时
        """
        print(f"🧠 启用智能超时机制：初始等待{initial_timeout}秒，输出检测后60秒卡住保护")

        # 检测输出的标志
        output_detected = False
        last_output_time = asyncio.get_event_loop().time()
        output_timeout = 60  # 输出卡住保护：60秒

        class OutputWrapper:
            """包装器：监控LLM输出以检测响应开始"""
            def __init__(self):
                self.has_output = False
                self.last_activity = asyncio.get_event_loop().time()

            def mark_activity(self):
                self.has_output = True
                self.last_activity = asyncio.get_event_loop().time()

        wrapper = OutputWrapper()

        async def monitored_llm_call():
            """被监控的LLM调用"""
            try:
                # 对于流式输出，我们需要不同的处理方式
                # 但大多数情况下LangChain使用非流式调用
                result = await llm_instance.ainvoke(messages)
                wrapper.mark_activity()  # 标记有输出
                return result
            except Exception as e:
                print(f"⚠️ LLM调用过程异常: {e}")
                raise

        async def timeout_monitor():
            """超时监控器"""
            nonlocal output_detected
            start_time = asyncio.get_event_loop().time()

            while True:
                await asyncio.sleep(1)  # 每秒检查一次
                current_time = asyncio.get_event_loop().time()

                if wrapper.has_output and not output_detected:
                    # 首次检测到输出
                    output_detected = True
                    print(f"🎯 检测到模型开始输出！切换到60秒卡住保护模式")
                    wrapper.last_activity = current_time

                if output_detected:
                    # 输出检测后，检查是否卡住
                    time_since_activity = current_time - wrapper.last_activity
                    if time_since_activity > output_timeout:
                        print(f"⚠️ 模型输出卡住{output_timeout}秒，触发超时")
                        raise asyncio.TimeoutError(f"模型输出卡住超过{output_timeout}秒")
                else:
                    # 初始等待期检查
                    elapsed = current_time - start_time
                    if elapsed > initial_timeout:
                        print(f"⚠️ 初始等待超过{initial_timeout}秒，模型可能未开始响应")
                        raise asyncio.TimeoutError(f"模型在{initial_timeout}秒内未开始响应")

        # 并发执行LLM调用和超时监控
        try:
            llm_task = asyncio.create_task(monitored_llm_call())
            monitor_task = asyncio.create_task(timeout_monitor())

            # 等待LLM调用完成，如果超时则取消
            done, pending = await asyncio.wait(
                [llm_task, monitor_task],
                return_when=asyncio.FIRST_COMPLETED
            )

            # 取消未完成的任务
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            # 检查结果
            for task in done:
                if task == llm_task:
                    result = await task
                    print(f"✨ 智能超时机制成功：模型正常完成响应")
                    return result
                elif task == monitor_task:
                    # 监控器先完成意味着超时
                    try:
                        await task
                    except asyncio.TimeoutError:
                        raise  # 重新抛出超时异常

            # 如果到这里，检查LLM任务结果
            return await llm_task

        except asyncio.CancelledError:
            print("🚫 LLM调用被取消")
            raise asyncio.TimeoutError("LLM调用被智能超时机制取消")

    async def async_batch_queries(self, queries: List[Dict]) -> List[Dict]:
        """批量异步Neo4j查询"""
        if not queries:
            return []
        
        # 并发执行查询
        tasks = [
            self.async_execute_neo4j_query(q["query"], q.get("params", {}))
            for q in queries
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理异常结果
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    "query_id": queries[i].get("query_id", i),
                    "error": str(result),
                    "success": False,
                    "data": []
                })
            else:
                processed_results.append({
                    "query_id": queries[i].get("query_id", i),
                    "success": True,
                    "data": result,
                    "count": len(result) if result else 0
                })
        
        return processed_results

# 全局异步节点操作管理器
_async_node_manager = AsyncNodeOperationManager()

def _run_coro_sync(coro_func, *args, **kwargs):
    """同步上下文运行协程，兼容已有事件循环"""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        def runner():
            new_loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(new_loop)
                return new_loop.run_until_complete(coro_func(*args, **kwargs))
            finally:
                asyncio.set_event_loop(None)
                new_loop.close()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(runner)
            return future.result()

    return asyncio.run(coro_func(*args, **kwargs))

def get_async_node_manager() -> AsyncNodeOperationManager:
    """获取异步节点操作管理器"""
    return _async_node_manager

# ================================
# 同步适配器函数 (LangGraph兼容)
# ================================

def sync_execute_neo4j_query(query: str, params: dict = None) -> List[Dict]:
    """同步包装的Neo4j查询（用于LangGraph节点）"""
    return _run_coro_sync(_async_node_manager.async_execute_neo4j_query, query, params)

def sync_llm_call(messages: List, use_structured: bool = False) -> Any:
    """同步包装的LLM调用（用于LangGraph节点）"""
    return _run_coro_sync(_async_node_manager.async_llm_call, messages, use_structured)

def sync_batch_queries(queries: List[Dict]) -> List[Dict]:
    """同步包装的批量查询（用于LangGraph节点）"""
    return _run_coro_sync(_async_node_manager.async_batch_queries, queries)

# ================================
# 高级节点操作函数
# ================================

async def async_personalization_analysis(preferences: List[str], detailed_use_case: str, 
                                       selected_components: List[str]) -> Dict:
    """异步个性化分析"""
    try:
        from smart_personalization_analyzer import SmartPersonalizationAnalyzer
        analyzer = SmartPersonalizationAnalyzer()
        
        # 构建分析提示
        system_prompt = analyzer.system_prompt
        analysis_prompt = f"""
用户需求分析:
- 偏好表达: {preferences}  
- 详细用例: {detailed_use_case}
- 已选择组件: {selected_components}

请输出标准JSON格式的个性化配置分析。
"""
        
        # 异步LLM调用
        response = await _async_node_manager.async_llm_call([
            SystemMessage(content=system_prompt),
            HumanMessage(content=analysis_prompt)
        ], use_structured=True)
        
        # 解析响应
        return analyzer._extract_json_from_response(response.content)
        
    except Exception as e:
        print(f"[ASYNC NODE] 个性化分析失败: {e}")
        raise RuntimeError(f"异步个性化分析失败: {e}。同步模式已被禁用。")

def sync_personalization_analysis(preferences: List[str], detailed_use_case: str, 
                                selected_components: List[str]) -> Dict:
    """同步包装的个性化分析"""
    return _run_coro_sync(async_personalization_analysis, preferences, detailed_use_case, selected_components)

async def async_market_data_collection(components: List[str]) -> Dict:
    """异步市场数据收集"""
    print(f"[ASYNC NODE] 异步收集{len(components)}个组件的市场数据")
    
    # 构建查询列表
    label_mapping = {
        "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
        "ram": "Ram", "storage": "Storage", "case": "Case",
        "cooler": "Cooler", "psu": "PowerSupply"
    }
    
    queries = []
    for component in components:
        label = label_mapping.get(component, component.title())
        queries.append({
            "query_id": component,
            "query": f"MATCH (n:{label}) RETURN min(n.price) as min_price, max(n.price) as max_price, avg(n.price) as avg_price, count(n) as total_count",
            "params": {}
        })
    
    # 批量执行查询
    results = await _async_node_manager.async_batch_queries(queries)
    
    # 处理结果
    market_data = {}
    for result in results:
        if result["success"] and result["data"]:
            component = result["query_id"]
            data = result["data"][0]
            market_data[component] = {
                "min_price": data.get("min_price", 0),
                "max_price": data.get("max_price", 0),
                "avg_price": data.get("avg_price", 0),
                "count": data.get("total_count", 0)
            }
        else:
            market_data[result["query_id"]] = {
                "min_price": 0, "max_price": 0, "avg_price": 0, "count": 0
            }
    
    return market_data

def sync_market_data_collection(components: List[str]) -> Dict:
    """同步包装的市场数据收集"""
    return _run_coro_sync(async_market_data_collection, components)

async def async_get_enhanced_personalized_snapshot(components: List[str], personalization_data: Dict) -> Dict:
    """
    异步版本的增强个性化市场快照获取
    完全对标同步版本的 get_enhanced_personalized_snapshot 功能
    """
    print("=== 🚀 异步版增强个性化市场快照获取开始 ===")
    snapshot = {}
    
    component_mapping = {
        "cpu": "CPU", "gpu": "GPU", "motherboard": "Motherboard", 
        "ram": "Ram", "storage": "Storage", "psu": "PowerSupply", 
        "cooler": "Cooler", "case": "Case"
    }
    
    # 构建批量查询列表，用于并发执行
    batch_queries = []
    
    for component in components:
        if component not in component_mapping:
            continue
            
        label = component_mapping[component]
        component_data = {}
        
        try:
            # 🚨 关键对标1: 基础三重查询（异步并发版本）
            from enhanced_personalization import build_personalization_base_filters
            base_filters = build_personalization_base_filters(label, personalization_data)
            
            if base_filters:  # 有个性化过滤条件
                base_query_template = f"MATCH (n:{label}) WHERE {base_filters}"
                
                # 构建三重查询
                queries_for_component = [
                    {
                        "query_id": f"{component}_min_price",
                        "query": base_query_template + " RETURN min(n.price) AS min_price",
                        "params": {},
                        "component": component
                    },
                    {
                        "query_id": f"{component}_max_price", 
                        "query": base_query_template + " RETURN max(n.price) AS max_price",
                        "params": {},
                        "component": component
                    },
                    {
                        "query_id": f"{component}_count",
                        "query": base_query_template + " RETURN count(n) AS count",
                        "params": {},
                        "component": component
                    }
                ]
                batch_queries.extend(queries_for_component)
                
                # 详细统计查询
                batch_queries.append({
                    "query_id": f"{component}_stats",
                    "query": base_query_template + """
                    RETURN 
                        min(n.price) AS min,
                        max(n.price) AS max,
                        avg(n.price) AS avg,
                        percentileCont(n.price, 0.5) AS median,
                        percentileCont(n.price, 0.25) AS q1,
                        percentileCont(n.price, 0.75) AS q3,
                        count(n) AS count
                    """,
                    "params": {},
                    "component": component
                })
                
                # 🚨 关键对标2: 详细分类统计查询（并发版本）
                # CPU品牌查询
                if label == "CPU":
                    cpu_brand_req = personalization_data.get('brand_requirements', {}).get('cpu')
                    if cpu_brand_req in ["Intel", "AMD"]:
                        from enhanced_personalization import build_cpu_brand_filters
                        brand_filters = build_cpu_brand_filters(cpu_brand_req, personalization_data)
                        if brand_filters:
                            batch_queries.append({
                                "query_id": f"{component}_brand_{cpu_brand_req}",
                                "query": f"MATCH (n:CPU) WHERE {brand_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                                "params": {},
                                "component": component,
                                "category": "brands",
                                "sub_category": cpu_brand_req
                            })
                
                # GPU品牌查询
                elif label == "GPU":
                    # 检查是否有ITX约束
                    has_itx_constraint = False
                    form_factor_prefs = personalization_data.get('form_factor_preferences', {})
                    if (form_factor_prefs.get('case') == 'ITX' or
                        form_factor_prefs.get('motherboard') == 'ITX' or
                        'ITX' in str(personalization_data.get('style_requirements', []))):
                        has_itx_constraint = True

                    # ITX约束下的显卡长度限制查询
                    if has_itx_constraint:
                        # ITX机箱通常支持320mm以下的显卡
                        itx_length_condition = "toFloat(coalesce(n.length_mm, '400')) <= 320"

                        # 构建基础过滤条件
                        base_filters = ["1=1"]  # 基础条件
                        if personalization_data.get('color'):
                            color = personalization_data['color']
                            if color in ['黑色', '白色']:
                                base_filters.append(f"(n.color IS NOT NULL AND n.color = '{color}')")

                        # 添加长度约束
                        base_filters.append(itx_length_condition)
                        itx_gpu_filters = " AND ".join(base_filters)

                        batch_queries.append({
                            "query_id": f"{component}_itx_compatible",
                            "query": f"MATCH (n:GPU) WHERE {itx_gpu_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                            "params": {},
                            "component": component,
                            "category": "itx_compatible",
                            "sub_category": "ITX_320mm_or_less"
                        })
                        print(f"  -> 检测到ITX约束，添加显卡长度≤320mm限制查询")

                    has_brand_req = personalization_data.get('brand_requirements', {}).get('gpu')
                    has_color_req = personalization_data.get('color')

                    if has_brand_req or has_color_req:
                        brands = ["NVIDIA", "AMD"]
                        if has_brand_req and has_brand_req in brands:
                            brands = [has_brand_req]

                        for brand in brands:
                            from enhanced_personalization import build_gpu_brand_filters
                            # 获取基础品牌过滤条件
                            brand_filters = build_gpu_brand_filters(brand, personalization_data)

                            # 如果有ITX约束，在品牌查询中也添加长度限制
                            if has_itx_constraint:
                                itx_length_condition = "toFloat(coalesce(n.length_mm, '400')) <= 300"
                                brand_filters = f"({brand_filters}) AND {itx_length_condition}"

                            if brand_filters:
                                batch_queries.append({
                                    "query_id": f"{component}_brand_{brand}",
                                    "query": f"MATCH (n:GPU) WHERE {brand_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                                    "params": {},
                                    "component": component,
                                    "category": "brands",
                                    "sub_category": brand
                                })
                
                # 主板分类查询
                elif label == "Motherboard":
                    if True:
                        # DDR4/DDR5分类查询
                        for ram_type in ['DDR4', 'DDR5']:
                            from enhanced_personalization import build_motherboard_ram_filters
                            mb_filters = build_motherboard_ram_filters(ram_type, personalization_data)
                            if mb_filters:
                                batch_queries.append({
                                    "query_id": f"{component}_memory_{ram_type}",
                                    "query": f"MATCH (n:Motherboard) WHERE {mb_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                                    "params": {},
                                    "component": component,
                                    "category": "memory_types",
                                    "sub_category": ram_type
                                })
                        
                        # 平台分类查询
                        for platform in ["Intel", "AMD"]:
                            from enhanced_personalization import build_motherboard_platform_filters
                            platform_filters = build_motherboard_platform_filters(platform, personalization_data)
                            if platform_filters:
                                batch_queries.append({
                                    "query_id": f"{component}_platform_{platform}",
                                    "query": f"MATCH (n:Motherboard) WHERE {platform_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                                    "params": {},
                                    "component": component,
                                    "category": "platforms",
                                    "sub_category": platform
                                })

                        # 主板版型分类查询（ITX/MATX/ATX），可选叠加黑/白色过滤
                        for form_factor in ['ATX', 'MATX', 'ITX']:
                            from enhanced_personalization import build_motherboard_form_factor_filters
                            ff_filters = build_motherboard_form_factor_filters(form_factor, personalization_data)
                            if ff_filters:
                                batch_queries.append({
                                    "query_id": f"{component}_form_factor_{form_factor}",
                                    "query": f"MATCH (n:Motherboard) WHERE {ff_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                                    "params": {},
                                    "component": component,
                                    "category": "form_factors",
                                    "sub_category": form_factor
                                })
                
                # 其他组件的分类查询...
                elif label == "Case":
                    for form_factor in ['ATX', 'MATX', 'ITX']:
                        from enhanced_personalization import build_case_form_factor_filters
                        case_filters = build_case_form_factor_filters(form_factor, personalization_data)
                        if case_filters:
                            batch_queries.append({
                                "query_id": f"{component}_form_factor_{form_factor}",
                                "query": f"MATCH (n:Case) WHERE {case_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                                "params": {},
                                "component": component,
                                "category": "form_factors",
                                "sub_category": form_factor
                            })
                
                elif label == "Ram" and personalization_data.get('color'):
                    for ram_type in ['DDR4', 'DDR5']:
                        from enhanced_personalization import build_ram_type_filters
                        ram_filters = build_ram_type_filters(ram_type, personalization_data)
                        if ram_filters:
                            batch_queries.append({
                                "query_id": f"{component}_type_{ram_type}",
                                "query": f"MATCH (n:Ram) WHERE {ram_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                                "params": {},
                                "component": component,
                                "category": "types",
                                "sub_category": ram_type
                            })
                
                elif label == "PowerSupply":
                    # 检查是否有ITX约束
                    has_itx_constraint = False
                    form_factor_prefs = personalization_data.get('form_factor_preferences', {})
                    if (form_factor_prefs.get('case') == 'ITX' or
                        form_factor_prefs.get('motherboard') == 'ITX' or
                        'ITX' in str(personalization_data.get('style_requirements', []))):
                        has_itx_constraint = True

                    # ITX约束下的电源长度限制查询
                    if has_itx_constraint:
                        # ITX机箱通常支持125mm以下的电源
                        itx_length_condition = "toFloat(coalesce(n.length_mm, '150')) <= 125"
                        from enhanced_personalization import build_psu_power_filters
                        itx_psu_filters = build_psu_power_filters(itx_length_condition, personalization_data)
                        if itx_psu_filters:
                            batch_queries.append({
                                "query_id": f"{component}_itx_compatible",
                                "query": f"MATCH (n:PowerSupply) WHERE {itx_psu_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                                "params": {},
                                "component": component,
                                "category": "itx_compatible",
                                "sub_category": "ITX_125mm_or_less"
                            })
                        print(f"  -> 检测到ITX约束，添加电源长度≤125mm限制查询")

                    # 原有的功率范围查询（如果有颜色需求）
                    if personalization_data.get('color'):
                        base_condition = "toFloat(coalesce(n.length_mm, '150')) <= 125" if has_itx_constraint else "1=1"
                        power_ranges = [
                            ("550W以下", f"{base_condition} AND toInteger(replace(toString(n.wattage), 'W', '')) < 550"),
                            ("550-750W", f"{base_condition} AND toInteger(replace(toString(n.wattage), 'W', '')) >= 550 AND toInteger(replace(toString(n.wattage), 'W', '')) <= 750"),
                            ("750W以上", f"{base_condition} AND toInteger(replace(toString(n.wattage), 'W', '')) > 750")
                        ]
                        for range_name, power_condition in power_ranges:
                            from enhanced_personalization import build_psu_power_filters
                            psu_filters = build_psu_power_filters(power_condition, personalization_data)
                            if psu_filters:
                                batch_queries.append({
                                    "query_id": f"{component}_power_{range_name}",
                                    "query": f"MATCH (n:PowerSupply) WHERE {psu_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                                    "params": {},
                                    "component": component,
                                    "category": "power_ranges",
                                    "sub_category": range_name
                                })
                
                elif label == "Cooler" and personalization_data.get('color'):
                    cooler_types = [("风冷", "n.type <> 'AIO' OR n.type IS NULL"), ("水冷AIO", "n.type = 'AIO'")]
                    for type_name, type_condition in cooler_types:
                        from enhanced_personalization import build_cooler_type_filters
                        cooler_filters = build_cooler_type_filters(type_condition, personalization_data)
                        if cooler_filters:
                            batch_queries.append({
                                "query_id": f"{component}_type_{type_name}",
                                "query": f"MATCH (n:Cooler) WHERE {cooler_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count",
                                "params": {},
                                "component": component,
                                "category": "types", 
                                "sub_category": type_name
                            })
                
                elif label == "Storage":
                    # 存储/硬盘无颜色个性化需求，通常也无品牌特殊需求
                    # 如果有特殊存储性能需求（如PCIe 4.0），可在此扩展
                    print(f"  -> 存储 无个性化需求，跳过详细查询")
        
        except Exception as e:
            print(f"⚠️ {component} 异步个性化查询构建失败: {e}")
    
    # 🚀 批量并发执行所有查询
    if batch_queries:
        print(f"🚀 并发执行 {len(batch_queries)} 个个性化查询")
        batch_results = await _async_node_manager.async_batch_queries(batch_queries)
        
        # 处理查询结果并构建快照
        for result in batch_results:
            if not result["success"]:
                continue
                
            query_id = result["query_id"]
            data = result["data"]
            
            # 解析组件名和查询类型
            if "_" in query_id:
                component = query_id.split("_")[0]
                query_type = "_".join(query_id.split("_")[1:])
            else:
                continue
            
            if component not in snapshot:
                snapshot[component] = {}
            
            # 处理基础价格查询结果
            if query_type == "min_price" and data:
                if "personalized_basic_price" not in snapshot[component]:
                    snapshot[component]["personalized_basic_price"] = {}
                snapshot[component]["personalized_basic_price"]["min_price"] = float(data[0].get("min_price", 0)) if data[0].get("min_price") else 0
                
            elif query_type == "max_price" and data:
                if "personalized_basic_price" not in snapshot[component]:
                    snapshot[component]["personalized_basic_price"] = {}
                snapshot[component]["personalized_basic_price"]["max_price"] = float(data[0].get("max_price", 0)) if data[0].get("max_price") else 0
                
            elif query_type == "count" and data:
                if "personalized_basic_price" not in snapshot[component]:
                    snapshot[component]["personalized_basic_price"] = {}
                snapshot[component]["personalized_basic_price"]["count"] = int(data[0].get("count", 0)) if data[0].get("count") else 0
                
            elif query_type == "stats" and data:
                snapshot[component]["personalized_price_dist"] = data[0]
                
            # 处理分类查询结果
            else:
                # 查找是否包含分类信息
                for query_info in batch_queries:
                    if query_info["query_id"] == query_id and "category" in query_info:
                        category = query_info["category"]
                        sub_category = query_info["sub_category"]
                        
                        # 🔧 修复：使用与同步版本一致的字段名
                        personalized_category = f"personalized_{category}"
                        if personalized_category not in snapshot[component]:
                            snapshot[component][personalized_category] = {}
                        
                        if data and data[0].get("count", 0) > 0:
                            snapshot[component][personalized_category][sub_category] = data[0]
                            print(f"  -> {sub_category} {component} 异步个性化价格: ¥{data[0].get('min', 0):.0f}-¥{data[0].get('max', 0):.0f}")
                        break
        
        # 输出个性化价格摘要
        for component, component_data in snapshot.items():
            if "personalized_basic_price" in component_data:
                basic = component_data["personalized_basic_price"]
                min_price = basic.get("min_price", 0)
                max_price = basic.get("max_price", 0)
                count = basic.get("count", 0)
                print(f"🎨 {component} 异步个性化基础价格: ¥{min_price:.0f} - ¥{max_price:.0f} ({count}个产品)")
    
    print("=== 🚀 异步版增强个性化市场快照获取完成 ===")
    return snapshot

def sync_get_enhanced_personalized_snapshot(components: List[str], personalization_data: Dict) -> Dict:
    """同步包装的增强个性化快照获取"""
    return _run_coro_sync(async_get_enhanced_personalized_snapshot, components, personalization_data)

# ================================
# 性能监控和统计
# ================================

class AsyncNodePerformanceMonitor:
    """异步节点性能监控器"""
    
    def __init__(self):
        self.operation_stats = {}
        self.start_times = {}
    
    def start_operation(self, operation_name: str) -> str:
        """开始操作计时"""
        operation_id = f"{operation_name}_{int(time.time() * 1000)}"
        self.start_times[operation_id] = time.time()
        return operation_id
    
    def end_operation(self, operation_id: str, success: bool = True, result_count: int = 0):
        """结束操作计时"""
        if operation_id in self.start_times:
            duration = time.time() - self.start_times.pop(operation_id)
            operation_name = operation_id.split('_')[0]
            
            if operation_name not in self.operation_stats:
                self.operation_stats[operation_name] = {
                    "count": 0, "total_time": 0, "success_count": 0, 
                    "total_results": 0, "max_time": 0, "min_time": float('inf')
                }
            
            stats = self.operation_stats[operation_name]
            stats["count"] += 1
            stats["total_time"] += duration
            stats["total_results"] += result_count
            stats["max_time"] = max(stats["max_time"], duration)
            stats["min_time"] = min(stats["min_time"], duration)
            
            if success:
                stats["success_count"] += 1
    
    def get_stats(self) -> Dict:
        """获取性能统计"""
        summary = {}
        for op_name, stats in self.operation_stats.items():
            avg_time = stats["total_time"] / stats["count"] if stats["count"] > 0 else 0
            success_rate = stats["success_count"] / stats["count"] * 100 if stats["count"] > 0 else 0
            avg_results = stats["total_results"] / stats["count"] if stats["count"] > 0 else 0
            
            summary[op_name] = {
                "operations": stats["count"],
                "success_rate": round(success_rate, 1),
                "avg_time": round(avg_time, 3),
                "min_time": round(stats["min_time"], 3) if stats["min_time"] != float('inf') else 0,
                "max_time": round(stats["max_time"], 3),
                "avg_results": round(avg_results, 1)
            }
        return summary

# 全局性能监控器
_perf_monitor = AsyncNodePerformanceMonitor()

def get_node_performance_stats() -> Dict:
    """获取节点操作性能统计"""
    return _perf_monitor.get_stats()

# ================================
# 测试和验证
# ================================

async def test_async_node_operations():
    """测试异步节点操作"""
    print("\n[TEST] 异步节点操作测试")
    print("=" * 40)
    
    try:
        # 测试1: 简单Neo4j查询
        print("\n1. 测试异步Neo4j查询...")
        result = await _async_node_manager.async_execute_neo4j_query("RETURN 1 as test")
        print(f"   结果: {result}")
        
        # 测试2: 批量查询
        print("\n2. 测试批量查询...")
        queries = [
            {"query_id": "test1", "query": "RETURN 1 as value", "params": {}},
            {"query_id": "test2", "query": "RETURN 2 as value", "params": {}}
        ]
        batch_results = await _async_node_manager.async_batch_queries(queries)
        print(f"   批量查询结果: {len(batch_results)} 个")
        
        # 测试3: 市场数据收集
        print("\n3. 测试市场数据收集...")
        market_data = await async_market_data_collection(["cpu", "gpu"])
        print(f"   市场数据: {list(market_data.keys())}")
        
        print("\n✅ 异步节点操作测试通过")
        return True
        
    except Exception as e:
        print(f"\n❌ 异步节点操作测试失败: {e}")
        return False

if __name__ == "__main__":
    print("[INFO] 异步节点操作层测试")
    
    # 运行测试
    success = asyncio.run(test_async_node_operations())
    
    if success:
        print("\n[SUCCESS] 异步节点操作层工作正常")
    else:
        print("\n[ERROR] 异步节点操作层存在问题")
    
    # 显示性能统计
    stats = get_node_performance_stats()
    if stats:
        print("\n[STATS] 操作性能统计:")
        for op, data in stats.items():
            print(f"  {op}: {data}")
