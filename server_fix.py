#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
服务器LangGraph修复脚本
专门用于解决服务器上langgraph.prebuilt模块缺失问题
"""

import sys
import subprocess
import os
import json

def run_cmd(cmd):
    """执行命令并返回结果"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return result.returncode == 0, result.stdout, result.stderr
    except Exception as e:
        return False, "", str(e)

def check_package_info(package_name):
    """检查包的详细信息"""
    success, stdout, stderr = run_cmd(f"pip show {package_name}")
    if success:
        return stdout
    return None

def main():
    print("=== 服务器LangGraph诊断修复脚本 ===")
    print(f"Python版本: {sys.version}")
    
    # 1. 检查关键包版本
    print("\n--- 1. 检查当前包版本 ---")
    packages = ['langgraph', 'langgraph-prebuilt', 'langchain-core', 'pydantic']
    for pkg in packages:
        info = check_package_info(pkg)
        if info:
            for line in info.split('\n'):
                if line.startswith('Version:'):
                    print(f"{pkg}: {line.split(':', 1)[1].strip()}")
                    break
        else:
            print(f"{pkg}: 未安装")
    
    # 2. 测试导入
    print("\n--- 2. 测试关键导入 ---")
    try:
        import langgraph
        print(f"✓ langgraph 导入成功 (版本: {langgraph.__version__})")
    except Exception as e:
        print(f"✗ langgraph 导入失败: {e}")
        return False
    
    try:
        from langgraph.prebuilt import ToolNode
        print("✓ langgraph.prebuilt.ToolNode 导入成功")
    except Exception as e:
        print(f"✗ langgraph.prebuilt.ToolNode 导入失败: {e}")
        print("\n--- 开始修复 ---")
        
        # 修复方案1: 强制重装langgraph
        print("方案1: 强制重装langgraph...")
        success, stdout, stderr = run_cmd("pip uninstall langgraph langgraph-prebuilt -y")
        if success:
            print("✓ 卸载完成")
        else:
            print(f"卸载时出现警告: {stderr}")
        
        success, stdout, stderr = run_cmd("pip install langgraph>=0.2.0 --force-reinstall")
        if success:
            print("✓ 重装完成")
            # 重新测试
            try:
                from langgraph.prebuilt import ToolNode
                print("✓ 修复成功！langgraph.prebuilt.ToolNode 现在可以导入")
                return True
            except Exception as e2:
                print(f"✗ 修复后仍然失败: {e2}")
        else:
            print(f"✗ 重装失败: {stderr}")
        
        # 修复方案2: 指定特定版本
        print("\n方案2: 安装指定版本...")
        success, stdout, stderr = run_cmd("pip install langgraph==0.6.4 langgraph-prebuilt==0.6.4 --force-reinstall")
        if success:
            print("✓ 指定版本安装完成")
            try:
                from langgraph.prebuilt import ToolNode
                print("✓ 修复成功！langgraph.prebuilt.ToolNode 现在可以导入")
                return True
            except Exception as e3:
                print(f"✗ 修复后仍然失败: {e3}")
        else:
            print(f"✗ 指定版本安装失败: {stderr}")
    
    # 3. 测试项目模块
    print("\n--- 3. 测试项目模块 ---")
    try:
        from graph import app
        print("✓ graph模块导入成功")
        print("✓ 所有测试通过，服务器环境正常！")
        return True
    except Exception as e:
        print(f"✗ graph模块导入失败: {e}")
        
        # 如果是其他依赖问题，提供解决方案
        if "pydantic" in str(e).lower():
            print("\n检测到pydantic兼容性问题...")
            success, stdout, stderr = run_cmd('pip install "pydantic<2.0" --force-reinstall')
            if success:
                print("✓ pydantic降级完成，请重新运行此脚本")
            else:
                print(f"✗ pydantic降级失败: {stderr}")
        
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 服务器环境修复完成！")
    else:
        print("\n❌ 修复失败，请检查错误信息并手动处理")
    
    print("\n--- 使用说明 ---")
    print("1. 将此脚本上传到服务器")
    print("2. 在服务器上运行: python server_fix.py")
    print("3. 根据输出结果进行相应处理")