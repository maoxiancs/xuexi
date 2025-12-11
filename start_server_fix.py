# -*- coding: utf-8 -*-
"""
临时服务器启动脚本 - 修复Unicode编码问题
"""

import sys
import os

# 设置环境变量强制使用UTF-8编码
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 重新配置stdout和stderr
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# 启动API服务器
if __name__ == "__main__":
    import api_server