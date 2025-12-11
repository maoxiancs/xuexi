# -*- coding: utf-8 -*-
# main.py - 修复版，避免stdout/stderr冲突
# The main entrypoint for the langgraph-cli is the `app` object in `graph.py`.

import sys
import io
import os
from datetime import datetime
from async_graph import async_app as app
from langchain_core.messages import HumanMessage
import json

# 强制设置Python环境编码为UTF-8，但不修改stdout/stderr
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 注释掉有问题的stdout/stderr重新配置
# sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
# sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 注释掉重定向，避免在API服务器中使用时出现问题
# original_stdout = sys.stdout
# sys.stdout = sys.stderr

def format_final_configuration(state):
    """
    格式化最终配置结果为JSON格式
    """
    try:
        locked_components = state.get("locked_components", {})
        
        if not locked_components:
            return {
                "success": False,
                "error": "No components were selected",
                "total_budget": state.get("total_budget", 0),
                "components": {}
            }
        
        # 计算总价格
        total_price = sum(comp.get("price", 0) for comp in locked_components.values() if comp)
        
        result = {
            "success": True,
            "total_budget": state.get("total_budget", 0),
            "total_price": total_price,
            "remaining_budget": state.get("remaining_budget", 0),
            "components": {},
            "generation_metadata": {
                "timestamp": datetime.now().isoformat(),
                "total_steps": state.get("global_step_count", 0),
                "final_explanation": state.get("final_explanation", "")
            }
        }
        
        # 格式化每个组件的信息
        for component_type, component_data in locked_components.items():
            if component_data:
                result["components"][component_type] = {
                    "name": component_data.get("name", "") or component_data.get("model", ""),
                    "brand": component_data.get("brand", ""),
                    "price": component_data.get("price", 0),
                    "purchase_url": component_data.get("purchase_url", ""),
                    "specifications": {k: v for k, v in component_data.items() 
                                    if k not in ["name", "brand", "price", "purchase_url"]}
                }
        
        return result
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to format configuration: {str(e)}",
            "total_budget": state.get("total_budget", 0),
            "components": {}
        }

def main():
    """主函数 - 仅用于测试，API服务器不会调用此函数"""
    if len(sys.argv) < 3:
        print("Usage: python main.py <budget> <purpose> [detailed_use_case]")
        sys.exit(1)
    
    budget = int(sys.argv[1])
    purpose = sys.argv[2]
    detailed_use_case = sys.argv[3] if len(sys.argv) > 3 else ""
    
    user_request = f"{budget}元{purpose}电脑"
    if detailed_use_case:
        user_request += f" - {detailed_use_case}"
    
    initial_state = {
        "user_request": user_request,
        "budget": budget,
        "purpose": purpose,
        "detailed_use_case": detailed_use_case,
        "messages": [HumanMessage(content=user_request)],
        "total_budget": float(budget),
        "current_spent": 0.0,
        "remaining_budget": float(budget),
        "component_budgets": {},
        "locked_components": {},
        "component_plan": [],
        "current_step_index": 0,
        "error_logs": [],
        "next_step": "continue",
        "retry_attempts": 0,
        "compatibility_failure_count": 0,
        "is_backtracking": False,
        "backtrack_excluded": {},
        "backtrack_depth": 0,
        "crisis_mode": False,
        "gpu_dropped": False,
        "final_explanation": "",
        "global_step_count": 0,
        "personalization_data": {}
    }
    
    try:
        print("开始生成配置...", file=sys.stderr)
        final_state = app.invoke(initial_state)
        result = format_final_configuration(final_state)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as e:
        error_result = {
            "success": False,
            "error": str(e),
            "total_budget": budget,
            "components": {}
        }
        print(json.dumps(error_result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()