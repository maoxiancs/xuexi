# -*- coding: utf-8 -*-
"""
异步版本的主入口文件
基于现有main.py改造，完全异步化的配置生成入口
复用现有的format_final_configuration函数和所有业务逻辑
"""

import sys
import io
import os
import asyncio
import json
from datetime import datetime
from typing import Dict, Any, Optional

# 强制设置Python环境编码为UTF-8
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 设置stdout和stderr编码为UTF-8，避免中文输出错误
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 强制导入异步图应用 - 100%异步模式
from async_graph import async_app

from langchain_core.messages import HumanMessage
from state import GraphState

# 生产环境不需要复杂的日志系统

def format_final_configuration(state):
    """格式化最终配置结果 (V2: 支持展示优化理由) - 异步版本兼容"""
    if not state.get("locked_components"):
        return "❌ 未能生成完整配置"

    config_md = "\n## 🖥️ 最终配置方案\n\n"
    total_cost = state.get("current_spent", 0)
    remaining_budget = state.get("remaining_budget", 0)
    total_budget = state.get("total_budget", 0)

    # --- 新增：优先显示优化专家的最终解释 ---
    if state.get("final_explanation"):
        config_md += "### 💡 AI专家优化建议\n\n"
        config_md += f"> {state['final_explanation']}\n\n---\n\n"
    # --- 新增结束 ---

    # 预算信息
    config_md += f"**💰 预算信息：**\n"
    config_md += f"- 总预算：¥{total_budget:,.0f}\n"
    config_md += f"- 总花费：¥{total_cost:,.0f}\n"
    config_md += f"- 剩余预算：¥{remaining_budget:,.0f}\n"
    if remaining_budget >= 0:
        config_md += f"- ✅ 预算控制：成功控制在预算内\n\n"
    else:
        config_md += f"- ❌ 预算控制：超支¥{abs(remaining_budget):,.0f}\n\n"

    # 组件配置
    config_md += "**🔧 硬件配置：**\n\n"

    component_names = {
        "gpu": "🎮 显卡",
        "cpu": "🧠 处理器",
        "motherboard": "🔌 主板",
        "ram": "💾 内存",
        "storage": "💿 存储",
        "psu": "⚡ 电源",
        "cooler": "❄️ 散热器",
        "case": "📦 机箱"
    }

    for component_type, component_info in state["locked_components"].items():
        if not component_info: # 如果组件信息为空则跳过
            continue
        name = component_names.get(component_type, component_type)
        brand = component_info.get("brand", "") or ""
        price = component_info.get("price", 0)
        full_name = ""

        # 特殊处理内存和存储的显示名称
        if component_type == "ram":
            series = component_info.get("series", "") or ""
            ram_type = component_info.get("ram_type", "") or ""
            kit_type = component_info.get("kit_type", "") or ""
            speed = component_info.get("speed_mhz", "") or ""
            # 构建RAM名称
            parts = [brand, series, ram_type, kit_type]
            parts = [part for part in parts if part and part.strip()]
            full_name = " ".join(parts)
            if speed:
                full_name += f" {speed}MHz"
        elif component_type == "storage":
            model = (component_info.get("name", "") or component_info.get("model", "")) or ""
            capacity_gb = component_info.get("capacity_gb", 0) or 0
            if capacity_gb >= 1000:
                capacity_str = f"{int(capacity_gb/1000)}TB"
            else:
                capacity_str = f"{int(capacity_gb)}GB"
            # 构建Storage名称
            parts = [brand, model, capacity_str]
            full_name = " ".join(part for part in parts if part and part.strip())
        else:
            series = component_info.get("series", "") or ""
            model = (component_info.get("name", "") or component_info.get("model", "")) or ""
            # 构建其他组件的完整名称
            parts = [brand, series, model]
            # 过滤掉空字符串并连接
            full_name = " ".join(part for part in parts if part and part.strip())

        config_md += f"- **{name}：** {full_name} - ¥{price:,.0f}\n"

    return config_md

async def run_service_mode_structured_async(
    budget: int,
    purpose: str, 
    preferences: Optional[list] = None,
    required_components: Optional[list] = None,
    detailed_use_case: Optional[str] = None,
    personalization: Optional[dict] = None,
    user_info: Optional[dict] = None
) -> Dict[str, Any]:
    """
    异步版本的结构化配置生成
    基于现有main.py中的逻辑，完全异步化
    """
    start_time = datetime.now()
    print(f"🚀 [异步模式] 开始配置生成: {budget}元 {purpose}电脑")
    
    # 构建用户请求字符串（复用现有逻辑）
    user_request = f"{budget}元{purpose}电脑"
    if detailed_use_case:
        user_request += f" - {detailed_use_case}"
    
    # 构建初始状态（与现有main.py保持完全兼容）
    initial_state = {
        "user_request": user_request,
        "budget": budget,
        "purpose": purpose,
        "preferences": preferences or [],
        "required_components": required_components or [],
        "detailed_use_case": detailed_use_case or "",
        "messages": [HumanMessage(content=user_request)],
        
        # 预算相关字段初始化
        "total_budget": float(budget),
        "current_spent": 0.0,
        "remaining_budget": float(budget),
        "component_budgets": {},
        "budget_mode": "normal",
        
        # 其他状态字段初始化（与原main.py一致）
        "locked_components": {},
        "component_plan": [],
        "current_step_index": 0,
        "error_logs": [],
        "next_step": "continue",
        "retry_attempts": 0,
        "compatibility_failure_count": 0,
        "candidate_lists": {},
        "is_backtracking": False,
        "backtrack_excluded": {},
        "backtrack_depth": 0,
        "crisis_mode": False,
        "gpu_dropped": False,
        "final_explanation": "",
        "skipped_components": [],
        "budget_adjustments": [],
        "replan_constraints": {},
        "ai_platform_recommendation": None,
        "cumulative_replan_constraints": {},
        "replan_trigger_count": 0,
        "failed_components_log": [],
        "cpu_total_failures": 0,
        "motherboard_total_failures": 0,
        "gpu_total_failures": 0,
        "ram_total_failures": 0,
        "storage_total_failures": 0,
        "psu_total_failures": 0,
        "cooler_total_failures": 0,
        "case_total_failures": 0,
        "global_step_count": 0,
        
        # 个性化数据处理
        "personalization_data": personalization or {},
        "personalization_requirements": personalization or {},
        "color_preferences": (personalization or {}).get("color_preferences", []),
        "brand_preferences": (personalization or {}).get("brand_preferences", {}),
        "style_requirements": (personalization or {}).get("style_requirements", []),
        "special_features": (personalization or {}).get("special_features", {}),
        "aesthetic_priority": (personalization or {}).get("aesthetic_priority", "medium"),
        "personalization_filters": {},
        "constraint_violations": []
    }
    
    try:
        print("📊 初始状态构建完成，开始异步执行LangGraph...")
        
        # 调用异步LangGraph应用
        final_state = await async_app.ainvoke(initial_state)
        
        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()
        
        print(f"✅ [异步模式] 配置生成完成，耗时: {execution_time:.2f}秒")
        
        # 检查是否生成了有效配置
        if not final_state.get("locked_components"):
            print("❌ 未能生成有效的电脑配置")
            return {
                "success": False,
                "error": "未能生成有效的电脑配置，请检查预算和需求是否合理",
                "execution_time": execution_time
            }
        
        # 构建结构化输出（复用现有逻辑）
        configuration_result = {
            "success": True,
            "execution_time": execution_time,
            "total_budget": final_state.get("total_budget", budget),
            "current_spent": final_state.get("current_spent", 0),
            "remaining_budget": final_state.get("remaining_budget", budget),
            "locked_components": final_state.get("locked_components", {}),
            "final_explanation": final_state.get("final_explanation", ""),
            "error_logs": final_state.get("error_logs", []),
            "generation_metadata": {
                "mode": "async",
                "total_steps": final_state.get("global_step_count", 0),
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "user_info": user_info or {}
            }
        }
        
        return configuration_result
        
    except Exception as e:
        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()
        
        error_msg = f"异步配置生成失败: {str(e)}"
        print(f"❌ {error_msg}")
        
        return {
            "success": False,
            "error": error_msg,
            "execution_time": execution_time,
            "error_type": type(e).__name__
        }


async def run_service_mode_async(user_request: str):
    """
    异步版本的向后兼容函数，保持原有接口
    对标同步版本的run_service_mode()函数
    """
    # 简单解析用户请求（作为fallback）
    budget = 10000  # 默认预算
    purpose = "general"  # 默认用途
    preferences = []

    # 简单的正则提取
    import re
    budget_match = re.search(r'预算[^\d]*(\d+)', user_request)
    if budget_match:
        budget = int(budget_match.group(1))

    if 'gaming' in user_request.lower():
        purpose = "gaming"
    elif 'production' in user_request.lower():
        purpose = "production"
    elif 'server' in user_request.lower():
        purpose = "server"

    # 调用异步结构化函数
    result = await run_service_mode_structured_async(budget, purpose, preferences)
    return result

def convert_to_json_serializable(obj):
    """将对象转换为JSON可序列化格式"""
    if hasattr(obj, '__dict__'):
        return obj.__dict__
    elif isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    else:
        return obj

async def async_main():
    """异步版本的主函数 - 生产环境专用"""
    print("🚀 异步配置生成器启动")

    # 解析命令行参数
    if len(sys.argv) < 2:
        print("用法: python async_main.py <用户需求> [JSON配置]")
        print("示例: python async_main.py '14000元游戏电脑'")
        return
    
    user_request = sys.argv[1]
    
    # 解析JSON配置（如果提供）
    config = {}
    if len(sys.argv) > 2:
        try:
            config = json.loads(sys.argv[2])
        except json.JSONDecodeError:
            print("⚠️ JSON配置格式错误，使用默认配置")
    
    # 从用户请求中提取预算和用途（简化版本）
    # TODO: 这里可以集成更复杂的NLP解析逻辑
    budget = config.get("budget", 14000)
    purpose = config.get("purpose", "gaming")
    
    # 调用异步配置生成
    result = await run_service_mode_structured_async(
        budget=budget,
        purpose=purpose,
        preferences=config.get("preferences", []),
        required_components=config.get("required_components", []),
        detailed_use_case=config.get("detailed_use_case", ""),
        personalization=config.get("personalization", {}),
        user_info=config.get("user_info", {})
    )
    
    # 输出结果（保持与原main.py兼容的格式）
    # 将所有print重定向到stderr，只有最终JSON输出到stdout
    original_stdout = sys.stdout
    sys.stdout = sys.stderr
    
    try:
        if result["success"]:
            print("✅ 配置生成成功!")
            # 可选：输出格式化的配置信息
            if result.get("locked_components"):
                print("\n" + "="*50)
                print("生成的配置详情:")
                print("="*50)
                # 这里可以调用format_final_configuration来显示格式化结果
                # formatted = format_final_configuration(result)
                # print(formatted)
        else:
            print(f"❌ 配置生成失败: {result.get('error', '未知错误')}")
    finally:
        # 恢复stdout并输出JSON结果
        sys.stdout = original_stdout
        
        # 确保结果可JSON序列化
        serializable_result = convert_to_json_serializable(result)
        print(json.dumps(serializable_result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    # 运行异步主函数
    asyncio.run(async_main())