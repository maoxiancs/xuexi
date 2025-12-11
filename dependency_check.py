# -*- coding: utf-8 -*-
"""
依赖检查和优化脚本
确保系统在缺少可选依赖时仍能正常运行
"""

import sys
import importlib
import os

# 核心依赖（必须安装）
CORE_DEPENDENCIES = [
    'langchain',
    'langgraph', 
    'langchain_openai',
    'neo4j',
    'dotenv',
    'redis',
    'fastapi',
    'uvicorn',
    'pydantic'
]

# 可选依赖（缺失时系统应能降级运行）
OPTIONAL_DEPENDENCIES = [
    'psutil',  # 系统监控
    'concurrent.futures',  # 线程池（Python 3.2+ 自带）
]

# 依赖检查结果
dependency_status = {
    'core': {},
    'optional': {},
    'missing_core': [],
    'missing_optional': []
}

def check_dependency(module_name, is_core=True):
    """检查单个依赖项"""
    try:
        importlib.import_module(module_name)
        print(f"✅ {module_name} - 已安装")
        return True
    except ImportError as e:
        status = "❌ 缺失（致命）" if is_core else "⚠️ 缺失（可选）"
        print(f"{status} {module_name} - {str(e)}")
        return False

def check_all_dependencies():
    """检查所有依赖项"""
    print("🔍 检查系统依赖项...\n")
    
    print("📦 核心依赖项检查:")
    print("-" * 40)
    for dep in CORE_DEPENDENCIES:
        is_available = check_dependency(dep, is_core=True)
        dependency_status['core'][dep] = is_available
        if not is_available:
            dependency_status['missing_core'].append(dep)
    
    print(f"\n📦 可选依赖项检查:")
    print("-" * 40)
    for dep in OPTIONAL_DEPENDENCIES:
        is_available = check_dependency(dep, is_core=False)
        dependency_status['optional'][dep] = is_available
        if not is_available:
            dependency_status['missing_optional'].append(dep)
    
    return dependency_status

def generate_dependency_report():
    """生成依赖检查报告"""
    print("\n" + "=" * 60)
    print("📊 依赖检查报告")
    print("=" * 60)
    
    # 核心依赖统计
    core_installed = sum(dependency_status['core'].values())
    core_total = len(dependency_status['core'])
    core_percentage = (core_installed / core_total) * 100 if core_total > 0 else 0
    
    print(f"🔧 核心依赖: {core_installed}/{core_total} ({core_percentage:.1f}%)")
    if dependency_status['missing_core']:
        print(f"   ❌ 缺失: {', '.join(dependency_status['missing_core'])}")
    else:
        print(f"   ✅ 全部已安装")
    
    # 可选依赖统计
    optional_installed = sum(dependency_status['optional'].values())
    optional_total = len(dependency_status['optional'])
    optional_percentage = (optional_installed / optional_total) * 100 if optional_total > 0 else 0
    
    print(f"⚙️ 可选依赖: {optional_installed}/{optional_total} ({optional_percentage:.1f}%)")
    if dependency_status['missing_optional']:
        print(f"   ⚠️ 缺失: {', '.join(dependency_status['missing_optional'])}")
    else:
        print(f"   ✅ 全部已安装")
    
    # 系统状态评估
    if not dependency_status['missing_core']:
        if not dependency_status['missing_optional']:
            status = "🎉 完美"
            message = "所有依赖项都已安装，系统处于最佳状态"
        else:
            status = "✅ 良好"
            message = "核心功能完整，部分高级功能可能受限"
    else:
        status = "❌ 不可用"
        message = "缺少核心依赖，系统无法正常运行"
    
    print(f"\n🏥 系统状态: {status}")
    print(f"💬 说明: {message}")
    
    return len(dependency_status['missing_core']) == 0

def generate_installation_guide():
    """生成安装指南"""
    if dependency_status['missing_core'] or dependency_status['missing_optional']:
        print(f"\n📋 安装指南")
        print("-" * 40)
        
        if dependency_status['missing_core']:
            print("🚨 必须安装的核心依赖:")
            for dep in dependency_status['missing_core']:
                print(f"   pip install {dep}")
        
        if dependency_status['missing_optional']:
            print("💡 建议安装的可选依赖（提升功能体验）:")
            for dep in dependency_status['missing_optional']:
                print(f"   pip install {dep}")
        
        print(f"\n一键安装所有依赖:")
        all_missing = dependency_status['missing_core'] + dependency_status['missing_optional']
        print(f"pip install {' '.join(all_missing)}")

def test_core_functionality():
    """测试核心功能是否可用"""
    print(f"\n🧪 核心功能测试")
    print("-" * 40)
    
    tests = []
    
    # 测试 API 服务器模块导入
    try:
        from models.api_models import ConfigRequest, ConfigResponse
        print("✅ API 模型导入成功")
        tests.append(True)
    except Exception as e:
        print(f"❌ API 模型导入失败: {e}")
        tests.append(False)
    
    # 测试状态管理
    try:
        from state import GraphState
        print("✅ 状态管理模块导入成功")
        tests.append(True)
    except Exception as e:
        print(f"❌ 状态管理模块导入失败: {e}")
        tests.append(False)
    
    # 测试异步执行器
    try:
        from async_graph import async_app
        print("✅ 异步执行器导入成功")
        print(f"   - 异步调用方法: {'有' if hasattr(async_app, 'ainvoke') else '无'}")
        print(f"   - 异步流方法: {'有' if hasattr(async_app, 'astream') else '无'}")
        tests.append(True)
    except Exception as e:
        print(f"❌ 异步执行器导入失败: {e}")
        tests.append(False)
    
    # 测试环境变量加载
    try:
        from dotenv import load_dotenv
        load_dotenv()
        neo4j_uri = os.getenv('NEO4J_URI')
        if neo4j_uri:
            print("✅ 环境变量加载成功")
            tests.append(True)
        else:
            print("⚠️ 环境变量加载成功但配置可能不完整")
            tests.append(True)
    except Exception as e:
        print(f"❌ 环境变量加载失败: {e}")
        tests.append(False)
    
    success_rate = sum(tests) / len(tests) * 100 if tests else 0
    print(f"\n📊 核心功能测试结果: {sum(tests)}/{len(tests)} ({success_rate:.1f}%)")
    
    return success_rate >= 75  # 75%以上通过率认为可用

def main():
    """主函数"""
    print("🚀 AI装机系统 - 依赖检查和优化工具")
    print("=" * 60)
    
    # 检查依赖
    check_all_dependencies()
    
    # 生成报告
    system_ok = generate_dependency_report()
    
    # 生成安装指南
    generate_installation_guide()
    
    # 测试核心功能
    if system_ok:
        functionality_ok = test_core_functionality()
        
        if functionality_ok:
            print(f"\n🎉 系统检查完成！")
            print(f"✅ 核心依赖完整，功能测试通过")
            print(f"💡 系统已准备好处理装机配置请求")
        else:
            print(f"\n⚠️ 系统检查完成")
            print(f"✅ 依赖项检查通过，但功能测试存在问题")
            print(f"💡 请检查配置文件和模块完整性")
    else:
        print(f"\n❌ 系统检查失败")
        print(f"🚨 请先安装缺失的核心依赖项")
    
    return system_ok

if __name__ == "__main__":
    # 设置编码
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')
    
    success = main()
    sys.exit(0 if success else 1)