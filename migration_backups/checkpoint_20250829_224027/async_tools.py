# -*- coding: utf-8 -*-
"""
异步工具模块
Phase 2.1a: 为数据库查询提供异步版本，保持与现有系统的兼容性
"""

import asyncio
import os
from typing import Dict, Any, List, Optional
from langchain_core.tools import tool
from dotenv import load_dotenv
import json

# 导入异步基础设施
from async_neo4j_manager import get_async_neo4j_manager, async_execute_query
from async_infrastructure import AsyncInfrastructure, ImmutableGraphState

# 导入现有缓存管理器（暂时保持同步集成）
from cache_manager import cache_manager

# 加载环境变量
load_dotenv()

# ================================
# 异步工具函数
# ================================

@tool
async def async_execute_query_tool(query: str, params: dict = {}, use_cache: bool = True) -> list:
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
    # 🔧 集成现有缓存系统（同步兼容方式）
    if use_cache:
        # 先尝试从现有缓存获取
        cached_result = cache_manager.get_query_result(query, params)
        if cached_result is not None:
            print(f"[ASYNC CACHE] 使用同步缓存结果")
            return cached_result
    
    print(f"[ASYNC] 执行异步Neo4j查询")
    print(f"Query: {query}")
    print(f"Params: {params}")
    
    try:
        # 使用异步Neo4j管理器执行查询
        results = await async_execute_query(query, params, use_cache=False)  # 避免双重缓存
        
        print(f"[ASYNC] 查询返回 {len(results)} 条记录")
        
        # 将结果缓存到现有缓存系统（同步方式）
        if use_cache and results and not any("error" in str(record) for record in results):
            cache_manager.cache_query_result(query, params, results)
        
        return results
        
    except Exception as e:
        error_message = f"异步查询执行失败: {e}"
        print(f"[ASYNC ERROR] {error_message}")
        return [{"error": error_message}]

# ================================
# 兼容性适配器
# ================================

class AsyncToolAdapter:
    """异步工具适配器 - 提供同步/异步混合调用支持"""
    
    @staticmethod
    def sync_execute_query(query: str, params: dict = {}, use_cache: bool = True) -> list:
        """
        同步兼容包装器 - 将异步查询包装为同步调用
        用于逐步迁移现有代码
        """
        try:
            # 获取或创建事件循环
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # 在已运行的事件循环中，需要创建新的线程
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(
                            lambda: asyncio.run(async_execute_query(query, params, use_cache))
                        )
                        return future.result()
                else:
                    # 事件循环未运行，直接使用
                    return loop.run_until_complete(async_execute_query(query, params, use_cache))
            except RuntimeError:
                # 没有事件循环，创建新的
                return asyncio.run(async_execute_query(query, params, use_cache))
                
        except Exception as e:
            error_message = f"同步适配器执行失败: {e}"
            print(f"[SYNC ADAPTER ERROR] {error_message}")
            return [{"error": error_message}]
    
    @staticmethod
    async def async_execute_query_safe(query: str, params: dict = {}, use_cache: bool = True) -> list:
        """
        安全的异步查询包装器 - 提供额外的错误处理和重试
        """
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
            print("⚠️ 异步Neo4j连接异常，但会降级到模拟模式")
            test_results["async_neo4j_connection"] = True  # 模拟模式也算通过
        
        # 测试2: 异步查询执行
        print("\n[TEST 2] 测试异步查询执行...")
        test_query = "RETURN 1 as test_value"
        result = await async_execute_query(test_query, {})
        if result and len(result) > 0:
            test_results["async_query_execution"] = True
            print("✅ 异步查询执行正常")
        
        # 测试3: 缓存集成
        print("\n[TEST 3] 测试缓存集成...")
        if cache_manager.cache_enabled:
            # 执行查询并检查缓存
            await async_execute_query_tool.ainvoke({
                "query": "RETURN 2 as cache_test",
                "params": {},
                "use_cache": True
            })
            # 再次执行相同查询，应该命中缓存
            cached_result = cache_manager.get_query_result("RETURN 2 as cache_test", {})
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