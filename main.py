# -*- coding: utf-8 -*-
# main.py is now primarily for local testing if needed.
# The main entrypoint for the langgraph-cli is the `app` object in `graph.py`.

import sys
import io
import os
from datetime import datetime
from graph import app
from langchain_core.messages import HumanMessage
import json
from logger_config import setup_project_logging, log_langgraph_step, log_session_end, get_project_logger

# 强制设置Python环境编码为UTF-8
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 设置stdout和stderr编码为UTF-8，避免中文输出错误
# 防御性编码设置，避免与其他编码设置冲突
try:
    if hasattr(sys.stdout, 'buffer') and hasattr(sys.stdout.buffer, 'detach'):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    else:
        # stdout已经被重新配置过，尝试直接重新配置编码
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8', errors='ignore')
        
    if hasattr(sys.stderr, 'buffer') and hasattr(sys.stderr.buffer, 'detach'):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    else:
        # stderr已经被重新配置过，尝试直接重新配置编码
        if hasattr(sys.stderr, 'reconfigure'):
            sys.stderr.reconfigure(encoding='utf-8', errors='ignore')
except (AttributeError, OSError):
    # 如果重新配置失败，继续执行，使用系统默认设置
    pass

# 将所有print重定向到stderr，以便于Node.js捕获日志
# 只有最终的JSON结果会输出到stdout
original_stdout = sys.stdout
sys.stdout = sys.stderr

def format_final_configuration(state):
    """格式化最终配置结果 (V2: 支持展示优化理由)"""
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


def run_local_test():
    """
    A function to run a local test of the graph.
    """
    user_request = "我想花8000块钱配置一台渲染用的电脑"
    
    # 初始化项目日志系统
    log_file_path = setup_project_logging(user_request, "INFO")
    logger = get_project_logger("MainTest")
    
    logger.info(f"AI装机助手本地测试开始")
    logger.info(f"用户需求: {user_request}")
    logger.info(f"日志保存路径: {log_file_path}")
    
    # 创建传统日志文件名（向后兼容）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"test_log_{timestamp}.md"
    
    inputs = {
        "user_request": user_request,
        "messages": [HumanMessage(content=f"用户请求：{user_request}。请开始规划。")],
        "next_step": ""  # 初始化流程控制字段
    }
    
    final_state = None
    step_count = 0
    
    # 准备简化日志内容（向后兼容）
    log_content = []
    log_content.append(f"# AI装机助手测试日志\n")
    log_content.append(f"**测试时间：** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    log_content.append(f"**用户需求：** {user_request}\n\n")
    log_content.append("---\n\n")
    
    try:
        logger.info("开始执行LangGraph流程")
        
        for output in app.stream(inputs, {"recursion_limit": 100}):
            for key, value in output.items():
                step_count += 1
                final_state = value
                
                # 添加全局步数到状态中，用于deadlock检测
                final_state["global_step_count"] = step_count
                
                # 记录LangGraph流程步骤到专门日志
                log_langgraph_step(f"{step_count}:{key}", value, "INFO")
                
                # 简化的控制台输出
                print(f"Step {step_count}: {key}")
                
                # 详细日志写入简化文件（向后兼容）
                log_content.append(f"## Step {step_count}: {key}\n\n")
                
                # 只记录关键信息，避免日志过长
                if key in ["planner", "results_processor", "should_continue"]:
                    if "locked_components" in value and value["locked_components"]:
                        log_content.append(f"**已选择组件：**\n")
                        for comp_type, comp_info in value["locked_components"].items():
                            name = comp_info.get("name", "未知")
                            brand = comp_info.get("brand", "")
                            price = comp_info.get("price", 0)
                            log_content.append(f"- {comp_type}: {brand} {name} - ¥{price}\n")
                        log_content.append("\n")
                    
                    if "remaining_budget" in value:
                        remaining = value["remaining_budget"]
                        spent = value.get("current_spent", 0)
                        total = value.get("total_budget", 0)
                        log_content.append(f"**预算状况：** 总预算¥{total} | 已花费¥{spent} | 剩余¥{remaining}\n\n")
                
                elif key == "cypher_generator":
                    log_content.append(f"**查询组件：** {value.get('component_plan', [''])[value.get('current_step_index', 0)] if value.get('component_plan') and value.get('current_step_index', 0) < len(value.get('component_plan', [])) else '未知'}\n")
                    log_content.append(f"**预算模式：** {value.get('budget_mode', 'normal')}\n\n")
                
                elif key == "compatibility_failure_handler":
                    if "error_logs" in value and value["error_logs"]:
                        log_content.append(f"**兼容性问题：** {value['error_logs'][-1]}\n\n")
                
                elif key == "backtrack_initiator":
                    log_content.append(f"**回溯深度：** {value.get('backtrack_depth', 0)}\n")
                    log_content.append(f"**回溯原因：** 预算或兼容性问题\n\n")
                
                log_content.append("---\n\n")
        
        # 添加最终配置总结
        if final_state:
            log_content.append(format_final_configuration(final_state))
        
        logger.info(f"LangGraph流程执行完成，共执行 {step_count} 步")
        print(f"\n✅ 测试完成！共执行 {step_count} 步")
        
    except Exception as e:        
        logger.error(f"测试过程中发生异常: {str(e)}", exc_info=True)
        log_content.append(f"\n## ❌ 测试异常\n\n**错误信息：** {str(e)}\n\n")
        print(f"❌ 测试过程中发生异常: {str(e)}")
    
    # 记录会话结束信息
    log_session_end(final_state)
    
    # 写入简化日志文件（向后兼容）
    try:
        with open(log_filename, 'w', encoding='utf-8') as f:
            f.write(''.join(log_content))
        logger.info(f"简化日志已保存到: {log_filename}")
        print(f"📄 简化日志已保存到: {log_filename}")
    except Exception as e:
        logger.error(f"保存简化日志文件失败: {str(e)}")
        print(f"❌ 保存简化日志文件失败: {str(e)}")
    
    # 控制台输出最终结果摘要
    if final_state:
        print("\n" + "="*50)
        print("📋 最终配置摘要:")
        print("="*50)
        if final_state.get("locked_components"):
            total_cost = final_state.get("current_spent", 0)
            remaining = final_state.get("remaining_budget", 0)
            print(f"💰 总花费: ¥{total_cost:,.0f}")
            print(f"💰 剩余预算: ¥{remaining:,.0f}")
            print(f"✅ 预算控制: {'成功' if remaining >= 0 else '超支'}")
            print("\n🔧 主要组件:")
            for comp_type, comp_info in final_state["locked_components"].items():
                name = comp_info.get("name", "未知")
                brand = comp_info.get("brand", "")
                price = comp_info.get("price", 0)
                print(f"  {comp_type}: {brand} {name} - ¥{price}")
        else:
            print("❌ 未能生成完整配置")
    
    print(f"\n📄 简化日志请查看: {log_filename}")

def run_service_mode_structured(budget: int, purpose: str, preferences: list, required_components: list = None, detailed_use_case: str = "", personalization: dict = None):
    """
    专为服务调用设计的结构化函数。
    - 直接接收结构化的用户需求参数。
    - 将所有过程日志打印到 stderr。
    - 将最终的配置JSON打印到 stdout。
    """
    # 构建用户请求描述（仅用于显示）
    user_request = f"预算 {budget}元, 主要用途: {purpose}"
    if preferences:
        user_request += f", 偏好: {', '.join(preferences)}"
    if required_components:
        user_request += f", 必需组件: {', '.join(required_components)}"
    
    inputs = {
        "user_request": user_request,
        "budget": budget,
        "purpose": purpose, 
        "preferences": preferences,
        "required_components": required_components, # 确保将必需组件列表放入初始状态
        "detailed_use_case": detailed_use_case, # 存入初始状态
        "messages": [HumanMessage(content=f"用户请求：{user_request}。请开始规划。")],
        "next_step": "",
        
        # 🔥 关键修改：添加个性化数据到初始状态（支持前端传入和LLM分析）
        "personalization_data": personalization or {},  # 前端分析的个性化需求，将在plan_node中被LLM重新分析
        
        # 保留原有个性化需求字段（向后兼容）- 这些将被新的LLM分析结果替换
        "personalization_requirements": personalization or {},
        "color_preferences": personalization.get('color', []) if personalization and isinstance(personalization.get('color'), list) else [personalization.get('color')] if personalization and personalization.get('color') else [],
        "brand_preferences": personalization.get('brand_requirements', {}) if personalization else {},
        "style_requirements": personalization.get('style', []) if personalization else [],
        "special_features": personalization.get('special_features', {}) if personalization else {},
        "aesthetic_priority": personalization.get('priority', 'medium') if personalization else 'medium',
    }
    
    final_state = None
    step_count = 0
    
    try:
        # 使用 .stream() 来获取最终状态，并记录每个步骤
        for output in app.stream(inputs, {"recursion_limit": 100}):
            for node_name, state in output.items():
                step_count += 1
                final_state = state
                
                # 添加全局步数到状态中，用于deadlock检测
                final_state["global_step_count"] = step_count
                
                
                # 简化的控制台输出
                print(f"Step {step_count}: {node_name}", file=sys.stderr)
            
    except Exception as e:
        # 如果生成过程出错，输出错误信息到 stdout
        error_info = {
            "error": True,
            "message": f"配置生成失败: {str(e)}",
            "budget": budget,
            "purpose": purpose,
            "preferences": preferences
        }
        
        original_stdout.write(json.dumps(error_info, ensure_ascii=False, indent=2) + '\n')
        original_stdout.flush()
        return

    # 输出最终结果到 stdout（给Node.js读取）
    if final_state and final_state.get("locked_components"):
        # 过滤掉不能JSON序列化的对象
        def json_serializable_filter(obj):
            try:
                json.dumps(obj)
                return obj
            except (TypeError, ValueError):
                if hasattr(obj, '__dict__'):
                    return obj.__dict__
                return str(obj)
        
        filtered_components = {}
        for key, value in final_state["locked_components"].items():
            if isinstance(value, dict):
                # 确保 purchase_url 即使为空也存在于字典中
                component_data = {k: json_serializable_filter(v) for k, v in value.items()}
                if 'purchase_url' not in component_data:
                    component_data['purchase_url'] = value.get('purchase_url', None)
                filtered_components[key] = component_data
            else:
                filtered_components[key] = json_serializable_filter(value)
        
        output_data = {
            "locked_components": filtered_components,
            "total_budget": final_state.get("total_budget", budget),
            "current_spent": final_state.get("current_spent", 0),
            "remaining_budget": final_state.get("remaining_budget", budget)
        }
        
        
        original_stdout.write(json.dumps(output_data, ensure_ascii=False, indent=2) + '\n')
        original_stdout.flush()
    else:
        # 如果没有成功生成配置，输出错误信息
        error_info = {
            "error": True,
            "message": "未能生成完整配置",
            "budget": budget,
            "purpose": purpose,
            "preferences": preferences
        }
        
        
        original_stdout.write(json.dumps(error_info, ensure_ascii=False, indent=2) + '\n')
        original_stdout.flush()

def run_service_mode(user_request: str):
    """
    向后兼容的函数，保持原有接口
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
    
    run_service_mode_structured(budget, purpose, preferences)


import argparse

def main():
    parser = argparse.ArgumentParser(description="AI电脑配置生成器")
    parser.add_argument("--budget", type=int, required=True, help="用户的购机预算")
    parser.add_argument("--purpose", type=str, required=True, help="电脑的主要用途 (gaming, production, general, server)")
    parser.add_argument("--preferences", nargs='*', default=[], help="用户的品牌或其他偏好")
    parser.add_argument("--required", nargs='*', default=[], help="必需的组件列表")
    parser.add_argument("--detailed-use-case", type=str, default="", help="用户未经概括的核心具体用途")
    # 新增：个性化参数
    parser.add_argument("--personalization", type=str, default="{}", help="个性化需求的JSON字符串")
    # 新增：用户信息参数
    parser.add_argument("--user-info", type=str, default="{}", help="用户信息的JSON字符串")

    args = parser.parse_args()

    # 新增：解析个性化需求
    personalization = {}
    try:
        personalization = json.loads(args.personalization) if args.personalization != "{}" else {}
    except json.JSONDecodeError:
        print("⚠️ 个性化需求格式无效")
        personalization = {}
    
    # 新增：解析用户信息
    user_info = {}
    try:
        user_info = json.loads(args.user_info) if args.user_info != "{}" else {}
    except json.JSONDecodeError:
        print("⚠️ 用户信息格式无效")
        user_info = {}
    
    print(f"接收到结构化输入: budget={args.budget}, purpose={args.purpose}, preferences={args.preferences}, required={args.required}, detailed_use_case={args.detailed_use_case}, personalization={personalization}")
    if user_info.get('nickName'):
        print(f"用户信息: {user_info.get('nickName')} (ID: {user_info.get('userId', 'N/A')})")
    
    # 直接调用service模式，传递结构化数据而不是描述性字符串
    run_service_mode_structured(args.budget, args.purpose, args.preferences, args.required, args.detailed_use_case, personalization)

if __name__ == "__main__":
    main()

