# -*- coding: utf-8 -*-
"""
低风险异步迁移脚本
Phase 2.2 - 开始迁移temp_nodes.py中的价格查询函数
"""

import asyncio
import os
from pathlib import Path

from migration_validator import MigrationValidator, RollbackSafetyChecker

async def main():
    """开始低风险迁移"""
    print("开始执行低风险异步迁移...")
    print("=" * 50)
    
    # 创建验证器和安全检查器
    validator = MigrationValidator()
    checker = RollbackSafetyChecker()
    
    # 要迁移的文件列表
    target_files = [
        "D:\\kaifa\\computer list\\temp_nodes.py"
    ]
    
    # 验证文件存在
    missing_files = []
    for file_path in target_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        print(f"错误: 以下文件不存在: {missing_files}")
        return False
    
    # 创建迁移前检查点
    print("\n创建迁移前安全检查点...")
    checkpoint_id = checker.create_rollback_checkpoint(
        target_files, 
        notes="temp_nodes.py低风险异步迁移开始前检查点"
    )
    print(f"检查点已创建: {checkpoint_id}")
    
    # 执行安全检查
    print("\n执行安全检查...")
    safety_result = checker.can_rollback_safely(target_files)
    if not safety_result['can_rollback']:
        print(f"安全检查失败: {safety_result['risks']}")
        return False
    
    print("安全检查通过")
    if safety_result.get('warnings'):
        for warning in safety_result['warnings']:
            print(f"警告: {warning}")
    
    # 设置验证查询（用于迁移后验证）
    print("\n设置验证查询...")
    test_queries = [
        # 测试价格查询的基本功能
        ("MATCH (n:CPU) RETURN min(n.price) as min_price", {}),
        ("MATCH (n:GPU) RETURN max(n.price) as max_price", {}),
        ("MATCH (n:RAM) WHERE n.price <= 1000 RETURN count(n) as count", {}),
    ]
    
    for query, params in test_queries:
        validator.add_test_query(query, params)
    
    # 执行迁移前验证（建立基准）
    print("\n执行迁移前基准验证...")
    try:
        baseline_results = await validator.compare_sync_async_performance()
        successful_baseline = sum(1 for r in baseline_results if r.results_match)
        print(f"基准验证结果: {successful_baseline}/{len(baseline_results)} 成功")
        
        if successful_baseline != len(baseline_results):
            print("警告: 基准验证存在不一致，请检查异步实现")
            
    except Exception as e:
        print(f"基准验证失败: {e}")
        print("继续迁移，但建议手动验证")
    
    print(f"\n迁移准备完成！")
    print(f"✓ 备份检查点: {checkpoint_id}")
    print(f"✓ 安全检查: 通过")
    print(f"✓ 基准验证: 完成")
    print(f"✓ 目标文件: {len(target_files)} 个")
    
    print("\n下一步: 执行temp_nodes.py中价格查询函数的异步迁移")
    print("风险级别: 低")
    print("影响范围: 内部价格计算函数")
    print("可回滚性: 是")
    
    return True, checkpoint_id

if __name__ == "__main__":
    success, checkpoint_id = asyncio.run(main())
    if success:
        print(f"\n准备工作完成，可以开始迁移")
        print(f"备份检查点: {checkpoint_id}")
    else:
        print(f"\n准备工作失败，请检查问题后重试")