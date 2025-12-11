# -*- coding: utf-8 -*-
"""
异步版本的LangGraph工作流
基于现有graph.py改造，使用async_enhanced_nodes.py中的异步节点
保持工作流逻辑不变，仅将同步节点替换为异步版本
"""

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage
from state import GraphState
import json

# 强制使用异步工具 - 移除回退机制
from async_tools import async_execute_query_tool
async_tools = [async_execute_query_tool]
async_tool_node = ToolNode(async_tools)
print("[ASYNC] async tools loaded (100% async mode)")

# 强制使用异步增强节点 - 移除回退机制
from async_enhanced_nodes import AsyncEnhancedNodeProcessor
async_processor = AsyncEnhancedNodeProcessor()
print("[ASYNC] enhanced node processor loaded (100% async mode)")

# 异步节点函数定义
async def async_plan_node(state: GraphState):
    return await async_processor.async_plan_node(state)

async def async_cypher_generation_node(state: GraphState):
    return await async_processor.async_cypher_generation_node(state)

async def async_results_processing_node(state: GraphState):
    return await async_processor.async_results_processing_node(state)

# async def async_replan_node(state: GraphState):
#     return await async_processor.async_replan_node(state)
# 已删除：使用完整版的 async_re_plan_node 替代

async def async_should_continue_node(state: GraphState):
    return await async_processor.async_should_continue_node(state)

async def async_handle_query_failure_node(state: GraphState):
    return await async_processor.async_handle_query_failure_node(state)

async def async_handle_compatibility_failure_node(state: GraphState):
    return await async_processor.async_handle_compatibility_failure_node(state)

async def async_initiate_backtracking_node(state: GraphState):
    return await async_processor.async_initiate_backtracking_node(state)

async def async_optimization_node(state: GraphState):
    return await async_processor.async_optimization_node(state)

async def async_optimizer_reasoning_node(state: GraphState):
    return await async_processor.async_optimizer_reasoning_node(state)

async def async_optimizer_formatter_node(state: GraphState):
    return await async_processor.async_optimizer_formatter_node(state)

async def async_budget_crisis_node(state: GraphState):
    return await async_processor.async_budget_crisis_node(state)

async def async_re_plan_node(state: GraphState):
    return await async_processor.async_re_plan_node(state)

print("[ASYNC] node functions defined (100% async mode)")

# 创建异步工作流（与原graph.py完全相同的结构）
async_workflow = StateGraph(GraphState)

# 添加所有节点（使用异步版本）
async_workflow.add_node("planner", async_plan_node)
async_workflow.add_node("cypher_generator", async_cypher_generation_node)
async_workflow.add_node("tool_executor", async_tool_node)
async_workflow.add_node("results_processor", async_results_processing_node)
# async_workflow.add_node("replan", async_replan_node)  # 已删除：重复节点
async_workflow.add_node("re_planner", async_re_plan_node)
async_workflow.add_node("query_failure_handler", async_handle_query_failure_node)
async_workflow.add_node("compatibility_failure_handler", async_handle_compatibility_failure_node)
async_workflow.add_node("backtrack_initiator", async_initiate_backtracking_node)
async_workflow.add_node("should_continue", async_should_continue_node)
async_workflow.add_node("budget_crisis_manager", async_budget_crisis_node)

# 添加优化流程节点
async_workflow.add_node("optimizer", async_optimization_node)
async_workflow.add_node("optimizer_reasoner", async_optimizer_reasoning_node)
async_workflow.add_node("optimizer_formatter", async_optimizer_formatter_node)

# 设置入口点
async_workflow.set_entry_point("planner")

# 添加边连接（与原graph.py完全相同）
async_workflow.add_edge("planner", "cypher_generator")
async_workflow.add_edge("cypher_generator", "tool_executor")

def check_query_result(state: GraphState):
    """查询结果检查函数（复用原逻辑）"""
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

# 添加条件边（完全复用原graph.py的逻辑）
async_workflow.add_conditional_edges(
    "tool_executor",
    check_query_result,
    {
        "query_failure": "query_failure_handler",
        "process_results": "results_processor"
    }
)

async_workflow.add_conditional_edges(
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

# async_workflow.add_edge("replan", "should_continue")  # 已删除：对应简单replan节点

# 战略重规划的路由
async_workflow.add_conditional_edges(
    "re_planner",
    lambda state: state["next_step"],
    {
        "continue": "cypher_generator",
        "backtrack": "backtrack_initiator"
    }
)

async_workflow.add_conditional_edges(
    "query_failure_handler",
    lambda state: state["next_step"],
    {
        "retry_query": "cypher_generator",
        "backtrack": "backtrack_initiator",
        "re_plan": "re_planner",
        "continue": "should_continue",
        "finish": END
    }
)

async_workflow.add_conditional_edges(
    "compatibility_failure_handler",
    lambda state: state["next_step"],
    {
        "retry_query": "cypher_generator",
        "backtrack": "backtrack_initiator",
        "continue": "should_continue"
    }
)

async_workflow.add_conditional_edges(
    "backtrack_initiator",
    lambda state: state["next_step"],
    {
        "continue": "should_continue",
        "budget_crisis": "budget_crisis_manager",
        "finish": END
    }
)

async_workflow.add_conditional_edges(
    "should_continue",
    lambda state: state["next_step"],
    {
        "continue": "cypher_generator",
        "optimize": "optimizer",
        "finish": END
    }
)

async_workflow.add_conditional_edges(
    "budget_crisis_manager",
    lambda state: state["next_step"],
    {
        "re-plan_after_drop": "cypher_generator",
        "backtrack": "backtrack_initiator"
    }
)

# 优化流程路由 - 修复：改为线性路由，与同步版本一致
async_workflow.add_edge("optimizer", "optimizer_reasoner")
async_workflow.add_edge("optimizer_reasoner", "optimizer_formatter")
async_workflow.add_edge("optimizer_formatter", END)

# 编译异步应用
async_app = async_workflow.compile()

print("[ASYNC] LangGraph app compiled successfully")

# 导出应用供其他模块使用
__all__ = ['async_app']