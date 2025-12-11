# -*- coding: utf-8 -*-
"""
最终异步迁移验证脚本
验证所有异步迁移是否成功并创建完整报告
"""

import asyncio
import sys
import os
from pathlib import Path

async def test_all_migrated_functions():
    """测试所有已迁移的异步函数"""
    print("=== 测试所有已迁移的异步函数 ===")
    
    # 添加路径以导入temp_nodes
    sys.path.append(r'D:\kaifa\computer list')
    
    try:
        from temp_nodes import (
            get_minimum_compatible_price, 
            get_maximum_compatible_price,
            adjust_cooler_budget_for_cpu_tdp,
            handle_query_failure_node,
            GraphState
        )
    except ImportError as e:
        print(f"导入失败: {e}")
        return False, []
    
    # 创建模拟状态
    mock_state = {
        "locked_components": {
            "cpu": {
                "brand": "INTEL",
                "socket": "LGA1700", 
                "tdp_watt": "125W"
            }
        },
        "component_budgets": {
            "cpu": {"ideal": 1500, "min": 1200, "max": 1800},
            "ram": {"ideal": 800, "min": 600, "max": 1000},
            "cooler": {"ideal": 300, "min": 200, "max": 400}
        },
        "component_plan": ["cpu", "ram", "cooler"],
        "retry_attempts": 2,
        "global_step_count": 10,
        "remaining_budget": 5000
    }
    
    test_results = []
    
    # 测试1: get_minimum_compatible_price
    print("\n测试1: get_minimum_compatible_price")
    try:
        min_cpu = await get_minimum_compatible_price("cpu", mock_state)
        min_ram = await get_minimum_compatible_price("ram", mock_state)
        print(f"✓ CPU最低兼容价格: {min_cpu}")
        print(f"✓ RAM最低兼容价格: {min_ram}")
        test_results.append(("get_minimum_compatible_price", True, "成功"))
    except Exception as e:
        print(f"✗ get_minimum_compatible_price 失败: {e}")
        test_results.append(("get_minimum_compatible_price", False, str(e)))
    
    # 测试2: get_maximum_compatible_price  
    print("\n测试2: get_maximum_compatible_price")
    try:
        max_cpu = await get_maximum_compatible_price("cpu", mock_state)
        max_ram = await get_maximum_compatible_price("ram", mock_state)
        print(f"✓ CPU最高兼容价格: {max_cpu}")
        print(f"✓ RAM最高兼容价格: {max_ram}")
        test_results.append(("get_maximum_compatible_price", True, "成功"))
    except Exception as e:
        print(f"✗ get_maximum_compatible_price 失败: {e}")
        test_results.append(("get_maximum_compatible_price", False, str(e)))
    
    # 测试3: adjust_cooler_budget_for_cpu_tdp
    print("\n测试3: adjust_cooler_budget_for_cpu_tdp")
    try:
        cpu_component = {"tdp_watt": "125W"}
        await adjust_cooler_budget_for_cpu_tdp(mock_state, cpu_component)
        print("✓ 散热器预算调整成功")
        test_results.append(("adjust_cooler_budget_for_cpu_tdp", True, "成功"))
    except Exception as e:
        print(f"✗ adjust_cooler_budget_for_cpu_tdp 失败: {e}")
        test_results.append(("adjust_cooler_budget_for_cpu_tdp", False, str(e)))
    
    # 测试4: handle_query_failure_node
    print("\n测试4: handle_query_failure_node")
    try:
        failure_state = {
            **mock_state,
            "current_step_index": 1,
            "component_plan": ["cpu"],
            "retry_attempts": 3,
            "error_logs": ["查询失败测试"],
            "global_step_count": 15
        }
        result_state = await handle_query_failure_node(failure_state)
        print(f"✓ 查询失败处理完成，next_step: {result_state.get('next_step', 'N/A')}")
        test_results.append(("handle_query_failure_node", True, "成功"))
    except Exception as e:
        print(f"✗ handle_query_failure_node 失败: {e}")
        test_results.append(("handle_query_failure_node", False, str(e)))
    
    # 统计结果
    successful_tests = sum(1 for _, success, _ in test_results if success)
    total_tests = len(test_results)
    
    print(f"\n=== 函数测试总结 ===")
    print(f"总测试数: {total_tests}")
    print(f"成功: {successful_tests}")
    print(f"失败: {total_tests - successful_tests}")
    print(f"成功率: {successful_tests/total_tests*100:.1f}%")
    
    return successful_tests == total_tests, test_results

async def run_performance_validation():
    """运行性能验证"""
    print("\n=== 性能对比验证 ===")
    
    try:
        from migration_validator import MigrationValidator
        
        validator = MigrationValidator()
        
        # 针对已迁移函数的查询测试
        test_queries = [
            ("MATCH (n:CPU) RETURN min(n.price) as min_price", {}),
            ("MATCH (n:CPU) RETURN max(n.price) as max_price", {}),
            ("MATCH (n:Ram) RETURN min(n.price) as min_price", {}),
            ("MATCH (n:Ram) RETURN max(n.price) as max_price", {}),
            ("MATCH (n:GPU) WHERE n.price <= 5000 RETURN count(n) as count", {}),
        ]
        
        for query, params in test_queries:
            validator.add_test_query(query, params)
        
        results = await validator.compare_sync_async_performance()
        
        successful = sum(1 for r in results if r.results_match)
        total = len(results)
        
        if successful == total:
            print(f"✓ 性能测试通过: {successful}/{total}")
            avg_improvement = sum(r.performance_improvement for r in results) / len(results)
            print(f"✓ 平均性能变化: {avg_improvement:+.1f}%")
            return True, f"性能测试100%通过，平均性能变化{avg_improvement:+.1f}%"
        else:
            print(f"✗ 性能测试失败: {successful}/{total}")
            return False, f"性能测试失败：{total-successful}个查询结果不一致"
            
    except Exception as e:
        print(f"✗ 性能验证失败: {e}")
        return False, f"性能验证异常: {e}"

def check_remaining_sync_calls():
    """检查是否还有剩余的同步调用"""
    print("\n=== 检查剩余同步调用 ===")
    
    temp_nodes_path = Path(r"D:\kaifa\computer list\temp_nodes.py")
    
    if not temp_nodes_path.exists():
        print("✗ temp_nodes.py文件不存在")
        return False, "文件不存在"
    
    try:
        with open(temp_nodes_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 检查可能的同步调用模式
        sync_patterns = [
            "execute_query(",
            "get_minimum_compatible_price(",
            "get_maximum_compatible_price("
        ]
        
        remaining_calls = []
        lines = content.split('\n')
        
        for i, line in enumerate(lines, 1):
            for pattern in sync_patterns:
                if pattern in line and "async def" not in line and "await" not in line:
                    # 检查是否在函数定义行中
                    if not line.strip().startswith("async def") and not line.strip().startswith("def"):
                        remaining_calls.append((i, line.strip()))
        
        # 过滤掉注释和函数定义
        actual_calls = []
        for line_num, line_content in remaining_calls:
            if not line_content.startswith("#") and not line_content.startswith("//"):
                if "execute_query(" in line_content:
                    actual_calls.append((line_num, line_content, "execute_query still sync"))
        
        if actual_calls:
            print(f"✗ 发现 {len(actual_calls)} 个剩余同步调用:")
            for line_num, content, issue in actual_calls:
                print(f"  第{line_num}行: {content}")
            return False, f"剩余{len(actual_calls)}个同步调用"
        else:
            print("✓ 没有发现剩余的同步调用")
            return True, "所有调用已迁移"
            
    except Exception as e:
        print(f"✗ 检查文件时出错: {e}")
        return False, f"检查异常: {e}"

def generate_migration_report(function_test_results, performance_result, sync_check_result):
    """生成迁移报告"""
    print("\n" + "="*60)
    print("异步迁移最终验证报告")
    print("="*60)
    
    # 功能测试结果
    print("\n功能测试结果:")
    for func_name, success, message in function_test_results:
        status = "成功" if success else "失败"
        print(f"  {status} {func_name}: {message}")
    
    func_success_rate = sum(1 for _, success, _ in function_test_results if success) / len(function_test_results) * 100
    
    # 性能测试结果
    print(f"\n性能测试结果:")
    perf_success, perf_message = performance_result
    status = "成功" if perf_success else "失败"
    print(f"  {status} {perf_message}")
    
    # 同步调用检查结果
    print(f"\n同步调用检查结果:")
    sync_success, sync_message = sync_check_result
    status = "成功" if sync_success else "失败"
    print(f"  {status} {sync_message}")
    
    # 总结
    print(f"\n总结:")
    print(f"  功能测试成功率: {func_success_rate:.1f}%")
    print(f"  性能测试: {'通过' if perf_success else '失败'}")
    print(f"  同步调用清理: {'完成' if sync_success else '未完成'}")
    
    overall_success = func_success_rate == 100.0 and perf_success and sync_success
    
    print(f"\n总体状态: {'迁移成功' if overall_success else '需要进一步处理'}")
    
    # 已迁移的函数列表
    print(f"\n已成功迁移的函数:")
    migrated_functions = [
        "get_minimum_compatible_price (temp_nodes.py:140)",
        "get_maximum_compatible_price (temp_nodes.py:338)",
        "adjust_cooler_budget_for_cpu_tdp (temp_nodes.py:58)",
        "handle_query_failure_node (temp_nodes.py:2519)"
    ]
    
    for func in migrated_functions:
        print(f"  {func}")
    
    print(f"\n技术改进:")
    print(f"  异步Neo4j连接池管理")
    print(f"  查询性能优化")
    print(f"  错误处理机制改进")
    print(f"  并发查询能力")
    
    if overall_success:
        print(f"\n下一步建议:")
        print(f"  1. 继续迁移其他高风险同步调用点")
        print(f"  2. 进行完整的系统集成测试") 
        print(f"  3. 监控生产环境异步性能表现")
        print(f"  4. 考虑迁移更多Neo4j查询操作")
    else:
        print(f"\n需要处理:")
        if func_success_rate < 100.0:
            print(f"  1. 修复失败的函数测试")
        if not perf_success:
            print(f"  2. 解决性能测试问题")
        if not sync_success:
            print(f"  3. 完成剩余同步调用的迁移")
    
    return overall_success

async def main():
    """主验证流程"""
    print("开始最终异步迁移验证")
    print("="*60)
    
    # 1. 功能测试
    func_success, func_results = await test_all_migrated_functions()
    
    # 2. 性能验证
    perf_success, perf_message = await run_performance_validation()
    
    # 3. 同步调用检查
    sync_success, sync_message = check_remaining_sync_calls()
    
    # 4. 生成报告
    overall_success = generate_migration_report(
        func_results, 
        (perf_success, perf_message),
        (sync_success, sync_message)
    )
    
    return overall_success

if __name__ == "__main__":
    success = asyncio.run(main())
    
    if success:
        print("\n异步迁移验证完全成功！")
        exit(0)
    else:
        print("\n异步迁移验证发现问题，需要进一步处理")
        exit(1)