#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI装机系统API服务启动脚本 - 彻底修复版
避免所有编码冲突，直接启动uvicorn
"""

import sys
import os
from pathlib import Path

# 仅设置环境变量，不修改sys.stdout/stderr
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def check_dependencies():
    """检查依赖是否安装"""
    print("🔍 检查依赖...")
    
    # 包名到模块名的映射
    package_to_module = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn", 
        "pydantic": "pydantic",
        "langchain": "langchain",
        "langgraph": "langgraph",
        "langchain-openai": "langchain_openai",
        "neo4j": "neo4j",
        "python-dotenv": "dotenv",  # 重要：python-dotenv的模块名是dotenv
        "redis": "redis"
    }
    
    missing_packages = []
    for package, module in package_to_module.items():
        try:
            __import__(module)
            print(f"  ✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"  ❌ {package}")
    
    if missing_packages:
        print(f"\n⚠️  缺少依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    print("✅ 所有依赖检查通过")
    return True

def check_environment():
    """检查环境变量"""
    print("🔍 检查环境变量...")
    
    # 首先尝试加载当前目录下的.env文件
    from pathlib import Path
    env_file = Path(__file__).parent / '.env'
    
    if env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_file)
            print(f"  📄 已加载环境文件: {env_file}")
        except Exception as e:
            print(f"  ⚠️  加载.env文件失败: {e}")
    else:
        print(f"  ⚠️  未找到.env文件: {env_file}")
        print("  💡 提示: 请确保.env文件在项目根目录下")
    
    # 必需的环境变量
    required_env_vars = [
        'NEO4J_URI',
        'NEO4J_USERNAME', 
        'NEO4J_PASSWORD'
    ]
    
    # 可选的环境变量
    optional_env_vars = [
        'OPENAI_API_KEY'
    ]
    
    # 检查必需的环境变量
    missing_required = []
    for var in required_env_vars:
        if not os.getenv(var):
            missing_required.append(var)
            print(f"  ❌ {var} (必需)")
        else:
            print(f"  ✅ {var} (必需)")
    
    # 检查可选的环境变量
    for var in optional_env_vars:
        if not os.getenv(var):
            print(f"  ⚠️  {var} (可选，未设置)")
        else:
            print(f"  ✅ {var} (可选)")
    
    if missing_required:
        print(f"\n⚠️  缺少必需的环境变量: {', '.join(missing_required)}")
        print("💡 解决方案:")
        print(f"   1. 检查项目根目录是否有.env文件")
        print(f"   2. 确保.env文件包含所有必需的环境变量")
        print(f"   3. 当前工作目录: {os.getcwd()}")
        return False
    
    print("✅ 环境变量检查通过")
    if not os.getenv('OPENAI_API_KEY'):
        print("💡 提示: OPENAI_API_KEY未设置，某些AI功能可能受限")
    return True

def start_api_server():
    """启动API服务器 - 直接使用uvicorn避免编码问题"""
    print("🚀 启动AI装机系统API服务...")
    
    try:
        print("🎯 API服务已启动!")
        print("📖 API文档: http://localhost:8001/docs")
        print("🔄 Redoc文档: http://localhost:8001/redoc")
        print("❤️  健康检查: http://localhost:8001/health")
        print("\n按 Ctrl+C 停止服务\n")
        
        # 直接使用uvicorn.run避免subprocess编码问题
        import uvicorn
        uvicorn.run(
            "api_server:app",
            host="0.0.0.0",
            port=8001,
            reload=True,
            reload_dirs=["./"],
            log_level="info",
            access_log=True
        )
        return 0
        
    except KeyboardInterrupt:
        print("\n🛑 服务已停止")
        return 0
    except Exception as e:
        print(f"❌ 启动API服务失败: {e}")
        return 1

def main():
    """主函数"""
    print("="*60)
    print("🤖 AI装机系统API服务 - 启动脚本")
    print("="*60)
    
    # 检查依赖
    if not check_dependencies():
        return 1
    
    # 检查环境变量
    if not check_environment():
        return 1
    
    # 启动API服务器
    return start_api_server()

if __name__ == "__main__":
    sys.exit(main())