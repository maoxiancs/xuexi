#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
服务器环境修复脚本
用于检查和修复pydantic兼容性问题
"""

import sys
import subprocess
import importlib
import pkg_resources

def run_command(cmd):
    """运行命令并返回结果"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding='utf-8')
        return result.returncode == 0, result.stdout, result.stderr
    except Exception as e:
        return False, "", str(e)

def check_package_version(package_name):
    """检查包的版本"""
    try:
        version = pkg_resources.get_distribution(package_name).version
        return version
    except:
        return None

def main():
    print("=== 服务器环境诊断和修复脚本 ===")
    print(f"Python版本: {sys.version}")
    print(f"Python路径: {sys.executable}")
    
    # 检查关键包的版本
    packages = ['pydantic', 'langchain', 'langchain-core', 'langgraph', 'langchain-openai']
    print("\n--- 当前包版本 ---")
    for pkg in packages:
        version = check_package_version(pkg)
        print(f"{pkg}: {version if version else '未安装'}")
    
    # 检查pydantic兼容性
    print("\n--- 检查pydantic兼容性 ---")
    try:
        import pydantic
        print(f"pydantic版本: {pydantic.__version__}")
        
        # 检查validator导入
        try:
            from pydantic import validator
            print("✓ 旧版validator可用")
        except ImportError:
            print("✗ 旧版validator不可用")
            
        try:
            from pydantic import model_validator
            print("✓ 新版model_validator可用")
        except ImportError:
            print("✗ 新版model_validator不可用")
            
    except Exception as e:
        print(f"pydantic导入失败: {e}")
    
    # 尝试导入项目模块
    print("\n--- 测试项目模块导入 ---")
    try:
        from graph import app
        print("✓ graph模块导入成功")
    except Exception as e:
        print(f"✗ graph模块导入失败: {e}")
        
        # 如果是pydantic相关错误，尝试修复
        if "root_validator" in str(e) or "model_validator" in str(e):
            print("\n--- 检测到pydantic兼容性问题，开始修复 ---")
            
            # 方案1: 降级pydantic
            print("尝试方案1: 降级pydantic到1.x版本")
            success, stdout, stderr = run_command('pip install "pydantic<2.0" --force-reinstall')
            if success:
                print("✓ pydantic降级成功")
                
                # 重新测试
                try:
                    importlib.reload(sys.modules.get('pydantic', pydantic))
                    from graph import app
                    print("✓ 修复成功！graph模块现在可以导入")
                    return
                except Exception as e2:
                    print(f"✗ 降级后仍然失败: {e2}")
                    
            else:
                print(f"✗ pydantic降级失败: {stderr}")
            
            # 方案2: 升级所有相关包
            print("\n尝试方案2: 升级所有相关包到最新版本")
            upgrade_cmd = 'pip install --upgrade pydantic langchain langchain-core langgraph langchain-openai --force-reinstall'
            success, stdout, stderr = run_command(upgrade_cmd)
            if success:
                print("✓ 包升级成功")
            else:
                print(f"✗ 包升级失败: {stderr}")
    
    print("\n=== 修复完成，请重新运行项目 ===")

if __name__ == "__main__":
    main()