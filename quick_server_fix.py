#!/usr/bin/env python3
"""
服务器快速修复脚本 - 一键修复langgraph.prebuilt问题
"""
import subprocess
import sys

def run_cmd(cmd):
    """执行命令"""
    print(f"执行: {cmd}")
    result = subprocess.run(cmd, shell=True)
    return result.returncode == 0

def main():
    print("=== 服务器LangGraph快速修复 ===")
    
    # 方案1: 完全重装
    print("\n步骤1: 卸载相关包...")
    run_cmd("pip uninstall langgraph langgraph-prebuilt langgraph-checkpoint -y")
    
    print("\n步骤2: 重新安装最新版本...")
    success = run_cmd("pip install langgraph --upgrade")
    
    if success:
        print("\n步骤3: 验证安装...")
        try:
            from langgraph.prebuilt import ToolNode
            print("✅ 修复成功！langgraph.prebuilt 现在可以正常导入")
        except ImportError as e:
            print(f"❌ 仍然失败: {e}")
            print("\n尝试备用方案...")
            run_cmd("pip install langgraph==0.6.4 --force-reinstall")
            try:
                from langgraph.prebuilt import ToolNode
                print("✅ 备用方案成功！")
            except ImportError:
                print("❌ 所有方案都失败，请手动检查Python环境")
    else:
        print("❌ 安装失败")

if __name__ == "__main__":
    main()