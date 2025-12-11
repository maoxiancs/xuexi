from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage
from state import GraphState
from nodes import (
    plan_node, cypher_generation_node, results_processing_node, 
    should_continue_node, handle_query_failure_node,
    handle_compatibility_failure_node, initiate_backtracking_node,
    # --- 修改：导入所有优化节点 ---
    optimization_node, optimizer_reasoning_node, optimizer_formatter_node,
    budget_crisis_node, re_plan_node
)
from tools import execute_query, get_component_info, find_all_possible_upgrades
import json

# 主流程的工具节点
main_tools = [execute_query]
main_tool_node = ToolNode(main_tools)

# --- 修改：不再需要专门的优化器工具节点 ---
# optimizer_tools = [get_component_info, find_all_possible_upgrades]
# optimizer_tool_node = ToolNode(optimizer_tools)


workflow = StateGraph(GraphState)

workflow.add_node("planner", plan_node)
workflow.add_node("cypher_generator", cypher_generation_node)
workflow.add_node("tool_executor", main_tool_node)
workflow.add_node("results_processor", results_processing_node)
workflow.add_node("re_planner", re_plan_node)
workflow.add_node("query_failure_handler", handle_query_failure_node)
workflow.add_node("compatibility_failure_handler", handle_compatibility_failure_node)
workflow.add_node("backtrack_initiator", initiate_backtracking_node)
workflow.add_node("should_continue", should_continue_node)
workflow.add_node("budget_crisis_manager", budget_crisis_node)

# --- 修改：注册所有优化流程的节点 ---
workflow.add_node("optimizer", optimization_node)
workflow.add_node("optimizer_reasoner", optimizer_reasoning_node)
workflow.add_node("optimizer_formatter", optimizer_formatter_node)


workflow.set_entry_point("planner")
workflow.add_edge("planner", "cypher_generator")
workflow.add_edge("cypher_generator", "tool_executor")

def check_query_result(state: GraphState):
    last_message = state["messages"][-1]
    try:
        if hasattr(last_message, 'content') and last_message.content:
            if isinstance(last_message.content, str):
                results = json.loads(last_message.content)
            else:
                results = last_message.content
            
            if results and len(results) > 0:
                return "process_results"
        return "query_failure"
    except (json.JSONDecodeError, TypeError, AttributeError):
        return "query_failure"

workflow.add_conditional_edges(
    "tool_executor",
    check_query_result,
    {
        "query_failure": "query_failure_handler",
        "process_results": "results_processor"
    }
)

workflow.add_conditional_edges(
    "results_processor",
    lambda state: state["next_step"],
    {
        "handle_query_failure": "query_failure_handler",
        "handle_compatibility_failure": "compatibility_failure_handler",
        "budget_crisis": "budget_crisis_manager",
        "backtrack": "backtrack_initiator",
        "continue": "should_continue"
    }
)

# 添加战略重规划的路由
workflow.add_conditional_edges(
    "re_planner",
    lambda state: state["next_step"],
    {
        "continue": "cypher_generator",  # 重规划成功后重新开始组件选择
        "backtrack": "backtrack_initiator"  # 重规划失败时回退到回溯
    }
)

workflow.add_conditional_edges(
    "query_failure_handler",
    lambda state: state["next_step"],
    {
        "retry_query": "cypher_generator",
        "backtrack": "backtrack_initiator",
        "re_plan": "re_planner",  # 新增的战略重规划路径
        "continue": "should_continue" # 增加此路径，指向中心决策节点
    }
)

workflow.add_conditional_edges(
    "budget_crisis_manager",
    lambda state: state["next_step"],
    {
        "re-plan_after_drop": "cypher_generator",
        "backtrack": "backtrack_initiator"
    }
)

workflow.add_conditional_edges(
    "compatibility_failure_handler",
    lambda state: state["next_step"],
    {
        "retry_query": "cypher_generator",
        "backtrack": "backtrack_initiator",
        "continue": "should_continue"
    }
)

workflow.add_conditional_edges(
    "backtrack_initiator",
    # The lambda checks the "next_step" attribute in the state
    lambda state: state.get("next_step", "continue"),
    {
        # If "next_step" is "continue", it goes to the cypher generator
        "continue": "cypher_generator",
        # If "next_step" is "finish" (set when max backtrack depth is reached), it ends the graph
        "finish": END
    }
)

def check_optimization_needed(state: GraphState):
    if len(state.get("locked_components", {})) != len(state.get("component_plan", [])):
        print("--- Configuration is incomplete. Skipping optimization. ---")
        return "finish"
        
    remaining_budget = state.get("remaining_budget", 0)
    total_budget = state.get("total_budget", 0)
    if total_budget > 0 and (remaining_budget / total_budget) > 0.05 and remaining_budget > 100:
        print(f"--- Remaining budget is ¥{remaining_budget:.0f}, which is significant. Proceeding to optimization. ---")
        return "optimize"
    else:
        print(f"--- Remaining budget is insignificant. Finishing. ---")
        return "finish"

def should_continue_or_optimize(state: GraphState):
    """
    在主循环的每一步之后做出决策：
    1. 如果计划未完成，则继续选择下一个组件。
    2. 如果计划已完成，检查是否需要优化。
    3. 如果需要优化，则进入优化流程。
    4. 如果不需要优化，则结束。
    """
    if state.get("next_step") == "finish":
        # 检查是否需要优化
        remaining_budget = state.get("remaining_budget", 0)
        total_budget = state.get("total_budget", 0)
        # 当剩余预算占总预算超过5%，且绝对金额大于100元时，启动优化
        if total_budget > 0 and (remaining_budget / total_budget) > 0.05 and remaining_budget > 100:
            print(f"--- 配置完成，剩余预算 ¥{remaining_budget:.0f} 显著，进入专家优化流程 ---")
            return "optimize"
        else:
            print(f"--- 配置完成，剩余预算不足或无，流程结束 ---")
            return "finish"
    else:
        return "continue"

workflow.add_conditional_edges(
    "should_continue",
    should_continue_or_optimize,
    {
        "continue": "cypher_generator",
        "optimize": "optimizer",
        "finish": END
    }
)

# --- 修改：定义全新的、线性的优化流程 ---
workflow.add_edge("optimizer", "optimizer_reasoner")
workflow.add_edge("optimizer_reasoner", "optimizer_formatter")
workflow.add_edge("optimizer_formatter", END)

# 尝试不同的编译方式以解决checkpoint版本兼容性问题
try:
    # 方法1: 最简编译
    app = workflow.compile()
    print("Graph compiled with default settings.")
except Exception as e:
    print(f"默认编译失败: {e}")
    try:
        # 方法2: 明确禁用checkpointer
        app = workflow.compile(checkpointer=None)
        print("Graph compiled with checkpointer=None.")
    except Exception as e2:
        print(f"禁用checkpointer编译失败: {e2}")
        # 方法3: 创建基础StateGraph（不使用额外参数）
        from langgraph.graph import CompiledGraph
        # 如果所有编译方法都失败，我们需要手动处理
        raise Exception(f"所有编译方法都失败: {e}, {e2}")

print("Graph compiled with the final, definitive, and correct architecture.")