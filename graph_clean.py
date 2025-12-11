# -*- coding: utf-8 -*-
"""
干净的LangGraph编译版本
专门用于API服务器，避免checkpoint版本兼容性问题
"""

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from state import GraphState
from nodes import (
    plan_node, cypher_generation_node, results_processing_node, 
    should_continue_node, handle_query_failure_node,
    handle_compatibility_failure_node, initiate_backtracking_node,
    optimization_node, optimizer_reasoning_node, optimizer_formatter_node,
    budget_crisis_node, re_plan_node
)
from tools import execute_query
import json

def create_clean_graph():
    """创建一个干净的StateGraph实例，避免版本兼容性问题"""
    
    # 主流程的工具节点
    main_tools = [execute_query]
    main_tool_node = ToolNode(main_tools)
    
    # 创建工作流
    workflow = StateGraph(GraphState)
    
    # 添加所有节点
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
    workflow.add_node("optimizer", optimization_node)
    workflow.add_node("optimizer_reasoner", optimizer_reasoning_node)
    workflow.add_node("optimizer_formatter", optimizer_formatter_node)
    
    # 设置入口点
    workflow.set_entry_point("planner")
    
    # 添加基本边
    workflow.add_edge("planner", "cypher_generator")
    workflow.add_edge("cypher_generator", "tool_executor")
    
    # 查询结果检查函数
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
    
    # 添加条件边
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
    
    workflow.add_conditional_edges(
        "re_planner",
        lambda state: state["next_step"],
        {
            "continue": "cypher_generator",
            "backtrack": "backtrack_initiator"
        }
    )
    
    workflow.add_conditional_edges(
        "query_failure_handler",
        lambda state: state["next_step"],
        {
            "retry_query": "cypher_generator",
            "backtrack": "backtrack_initiator",
            "re_plan": "re_planner",
            "continue": "should_continue"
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
        lambda state: state.get("next_step", "continue"),
        {
            "continue": "cypher_generator",
            "finish": END
        }
    )
    
    def should_continue_or_optimize(state: GraphState):
        """决策函数：继续、优化或结束"""
        if state.get("next_step") == "finish":
            remaining_budget = state.get("remaining_budget", 0)
            total_budget = state.get("total_budget", 0)
            if total_budget > 0 and (remaining_budget / total_budget) > 0.05 and remaining_budget > 100:
                return "optimize"
            else:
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
    
    # 优化流程的线性边
    workflow.add_edge("optimizer", "optimizer_reasoner")
    workflow.add_edge("optimizer_reasoner", "optimizer_formatter")
    workflow.add_edge("optimizer_formatter", END)
    
    # 尝试编译，使用最安全的方式，禁用所有checkpoint功能
    try:
        # 方法1: 尝试最新版本的编译方式，完全禁用checkpointer
        from langgraph.checkpointer.base import BaseCheckpointSaver
        from langgraph.checkpoint.memory import MemorySaver
        
        # 创建一个空的checkpointer来避免版本兼容性问题
        empty_checkpointer = MemorySaver()
        compiled_app = workflow.compile(checkpointer=empty_checkpointer)
        print("✅ Graph compiled with MemorySaver checkpointer")
        return compiled_app
    except Exception as e1:
        print(f"⚠️ MemorySaver编译失败: {e1}")
        try:
            # 方法2: 完全不使用checkpointer
            compiled_app = workflow.compile(checkpointer=None)
            print("✅ Graph compiled with checkpointer=None")
            return compiled_app
        except Exception as e2:
            print(f"⚠️ checkpointer=None编译失败: {e2}")
            try:
                # 方法3: 默认编译但绕过内部checkpoint检查
                compiled_app = workflow.compile()
                print("✅ Graph compiled with default settings")
                return compiled_app
            except Exception as e3:
                print(f"❌ 所有编译方法都失败: {e1}, {e2}, {e3}")
                raise e3

# 创建全局应用实例
app = create_clean_graph()