# -*- coding: utf-8 -*-
"""
直接调用方式，完全绕过LangGraph的checkpoint机制
手动执行节点流程，避免版本兼容性问题
"""

from state import GraphState
from nodes import (
    plan_node, cypher_generation_node, results_processing_node, 
    should_continue_node, handle_query_failure_node,
    handle_compatibility_failure_node, initiate_backtracking_node,
    optimization_node, optimizer_reasoning_node, optimizer_formatter_node,
    budget_crisis_node, re_plan_node
)
from tools import execute_query
from langchain_core.messages import AIMessage
import json
import asyncio
from typing import AsyncGenerator, Dict, Any

class DirectGraphExecutor:
    """直接执行graph流程，避免LangGraph内部checkpoint问题"""
    
    def __init__(self):
        self.nodes = {
            "planner": plan_node,
            "cypher_generator": cypher_generation_node,
            "tool_executor": self._execute_tools,
            "results_processor": results_processing_node,
            "re_planner": re_plan_node,
            "query_failure_handler": handle_query_failure_node,
            "compatibility_failure_handler": handle_compatibility_failure_node,
            "backtrack_initiator": initiate_backtracking_node,
            "should_continue": should_continue_node,
            "budget_crisis_manager": budget_crisis_node,
            "optimizer": optimization_node,
            "optimizer_reasoner": optimizer_reasoning_node,
            "optimizer_formatter": optimizer_formatter_node,
        }
    
    def _execute_tools(self, state: GraphState) -> GraphState:
        """执行工具节点"""
        try:
            # 获取最后的消息
            last_message = state["messages"][-1]
            query_content = None
            
            # 检查是否有tool_calls（LangGraph标准格式）
            if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
                tool_call = last_message.tool_calls[0]  # 取第一个工具调用
                if tool_call.get('name') == 'execute_query':
                    query_content = tool_call['args'].get('query')
                    print(f"[TOOL] 从tool_calls提取查询: {query_content[:100] if query_content else 'None'}...")
            
            # 如果没有tool_calls，尝试从content提取
            elif hasattr(last_message, 'content') and last_message.content:
                content = last_message.content
                if isinstance(content, str) and content.strip().startswith("MATCH"):
                    query_content = content
                    print(f"[TOOL] 从content提取查询: {query_content[:100]}...")
            
            # 执行查询
            if query_content and isinstance(query_content, str) and query_content.strip():
                print(f"[TOOL] 执行Neo4j查询...")
                
                # 调用实际的查询工具
                result = execute_query(query_content)
                
                # 将结果转换为JSON格式的AIMessage
                result_message = AIMessage(content=json.dumps(result, ensure_ascii=False))
                state["messages"].append(result_message)
                print(f"[TOOL] 查询成功，返回 {len(result)} 条结果")
                
            else:
                print(f"[TOOL] 无效的查询内容: query_content={query_content}, type={type(query_content)}")
                error_message = AIMessage(content="[]")
                state["messages"].append(error_message)
                
        except Exception as e:
            print(f"[ERROR] 工具执行失败: {e}")
            # 记录详细错误信息
            state.setdefault("error_logs", []).append(f"工具执行错误: {str(e)}")
            error_message = AIMessage(content="[]")
            state["messages"].append(error_message)
        
        return state
    
    def _check_query_result(self, state: GraphState) -> str:
        """检查查询结果"""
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
    
    def _should_continue_or_optimize(self, state: GraphState) -> str:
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
    
    def invoke(self, initial_state: dict) -> dict:
        """直接调用执行流程，避免checkpoint问题"""
        state = initial_state.copy()
        current_node = "planner"
        max_iterations = 100  # 防止无限循环
        iteration = 0
        
        print("🔧 使用直接执行模式，绕过LangGraph checkpoint")
        
        while current_node != "END" and iteration < max_iterations:
            iteration += 1
            print(f"[迭代 {iteration}] 执行节点: {current_node}")
            
            try:
                # 执行当前节点
                if current_node in self.nodes:
                    state = self.nodes[current_node](state)
                else:
                    print(f"未知节点: {current_node}")
                    break
                
                # 决定下一个节点
                next_node = self._get_next_node(current_node, state)
                print(f"[迭代 {iteration}] 下一个节点: {next_node}")
                
                if next_node == "END":
                    break
                
                current_node = next_node
                
            except Exception as e:
                print(f"节点执行失败 {current_node}: {e}")
                state["error_logs"].append(f"节点 {current_node} 执行失败: {str(e)}")
                # 尝试继续或结束
                if current_node == "planner":
                    break  # 如果规划器失败，直接退出
                current_node = "should_continue"
        
        print(f"🏁 流程完成，总迭代次数: {iteration}")
        return state
    
    async def astream(self, initial_state: dict) -> AsyncGenerator[Dict[str, Any], None]:
        """
        异步流式执行图，在每个节点执行后yield结果
        这样可以实现实时进度反馈，减轻服务器负担
        """
        state = initial_state.copy()
        current_node = "planner"
        max_iterations = 100
        iteration = 0
        
        print("🔧 使用异步流式执行模式，实时反馈进度")
        
        while current_node != "END" and iteration < max_iterations:
            iteration += 1
            print(f"[异步迭代 {iteration}] 开始执行节点: {current_node}")
            
            try:
                # 在执行前yield节点开始事件
                yield {current_node: {"node_started": True, "iteration": iteration}}
                
                # 异步执行当前节点（为避免阻塞，使用asyncio.sleep释放控制权）
                if current_node in self.nodes:
                    # 在执行节点前释放一下控制权，允许其他协程运行
                    await asyncio.sleep(0.001)
                    
                    # 🔥 性能优化：对于可能长时间运行的节点，使用线程池执行
                    if current_node in ['cypher_generator', 'tool_executor', 'results_processor', 'optimizer', 'optimizer_reasoner']:
                        # 使用线程池执行，避免阻塞事件循环
                        try:
                            import concurrent.futures
                            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                                future = executor.submit(self.nodes[current_node], state)
                                # 等待任务完成，但允许其他协程运行
                                timeout_count = 0
                                max_timeout = 3000  # 最大等待30秒 (3000 * 0.01s)
                                while not future.done():
                                    await asyncio.sleep(0.01)  # 10ms检查一次
                                    timeout_count += 1
                                    if timeout_count > max_timeout:
                                        print(f"⚠️ 节点 {current_node} 执行超时，尝试取消")
                                        future.cancel()
                                        break
                                
                                if future.done() and not future.cancelled():
                                    state = future.result()
                                else:
                                    print(f"❌ 节点 {current_node} 执行失败或被取消")
                                    state["error_logs"].append(f"节点 {current_node} 执行超时")
                                    # 跳到下一个节点或错误处理
                                    break
                        except ImportError:
                            print(f"⚠️ concurrent.futures 不可用，使用同步执行节点 {current_node}")
                            state = self.nodes[current_node](state)
                        except Exception as e:
                            print(f"❌ 线程池执行节点 {current_node} 失败: {e}")
                            state = self.nodes[current_node](state)  # 回退到同步执行
                    else:
                        # 对于快速节点，直接执行
                        state = self.nodes[current_node](state)
                    
                    # 执行后再次释放控制权
                    await asyncio.sleep(0.001)
                else:
                    print(f"未知节点: {current_node}")
                    break
                
                # 在执行后yield节点完成事件和状态更新
                yield {current_node: {
                    "node_completed": True,
                    "iteration": iteration,
                    "state_update": {
                        "next_step": state.get("next_step"),
                        "locked_components": list(state.get("locked_components", {}).keys()),
                        "remaining_budget": state.get("remaining_budget"),
                        "current_step_index": state.get("current_step_index"),
                        "error_logs": state.get("error_logs", [])[-3:] if state.get("error_logs") else []  # 只返回最近3条错误
                    }
                }}
                
                # 决定下一个节点
                next_node = self._get_next_node(current_node, state)
                print(f"[异步迭代 {iteration}] 下一个节点: {next_node}")
                
                if next_node == "END":
                    # 最终完成时yield最终状态
                    yield {"final_result": {
                        "completed": True,
                        "total_iterations": iteration,
                        "final_state": {
                            "locked_components": state.get("locked_components", {}),
                            "remaining_budget": state.get("remaining_budget"),
                            "current_spent": state.get("current_spent"),
                            "final_explanation": state.get("final_explanation"),
                            "error_logs": state.get("error_logs", [])
                        }
                    }}
                    break
                
                current_node = next_node
                
            except Exception as e:
                print(f"节点执行失败 {current_node}: {e}")
                state["error_logs"].append(f"节点 {current_node} 执行失败: {str(e)}")
                
                # yield错误事件
                yield {current_node: {
                    "node_error": True,
                    "error": str(e),
                    "iteration": iteration
                }}
                
                # 尝试继续或结束
                if current_node == "planner":
                    break  # 如果规划器失败，直接退出
                current_node = "should_continue"
        
        print(f"🏁 异步流程完成，总迭代次数: {iteration}")
    
    def _get_next_node(self, current_node: str, state: dict) -> str:
        """根据当前节点和状态决定下一个节点"""
        
        if current_node == "planner":
            return "cypher_generator"
        
        elif current_node == "cypher_generator":
            return "tool_executor"
        
        elif current_node == "tool_executor":
            result = self._check_query_result(state)
            if result == "query_failure":
                return "query_failure_handler"
            else:
                return "results_processor"
        
        elif current_node == "results_processor":
            next_step = state.get("next_step", "continue")
            if next_step == "handle_query_failure":
                return "query_failure_handler"
            elif next_step == "handle_compatibility_failure":
                return "compatibility_failure_handler"
            elif next_step == "budget_crisis":
                return "budget_crisis_manager"
            elif next_step == "backtrack":
                return "backtrack_initiator"
            else:
                return "should_continue"
        
        elif current_node == "should_continue":
            decision = self._should_continue_or_optimize(state)
            if decision == "continue":
                return "cypher_generator"
            elif decision == "optimize":
                return "optimizer"
            else:
                return "END"
        
        elif current_node == "query_failure_handler":
            next_step = state.get("next_step", "continue")
            if next_step == "retry_query":
                return "cypher_generator"
            elif next_step == "backtrack":
                return "backtrack_initiator"
            elif next_step == "re_plan":
                return "re_planner"
            else:
                return "should_continue"
        
        elif current_node == "re_planner":
            next_step = state.get("next_step", "continue")
            if next_step == "continue":
                return "cypher_generator"
            else:
                return "backtrack_initiator"
        
        elif current_node == "budget_crisis_manager":
            next_step = state.get("next_step", "backtrack")
            if next_step == "re-plan_after_drop":
                return "cypher_generator"
            else:
                return "backtrack_initiator"
        
        elif current_node == "compatibility_failure_handler":
            next_step = state.get("next_step", "continue")
            if next_step == "retry_query":
                return "cypher_generator"
            elif next_step == "backtrack":
                return "backtrack_initiator"
            else:
                return "should_continue"
        
        elif current_node == "backtrack_initiator":
            next_step = state.get("next_step", "continue")
            if next_step == "continue":
                return "cypher_generator"
            else:
                return "END"
        
        elif current_node == "optimizer":
            return "optimizer_reasoner"
        
        elif current_node == "optimizer_reasoner":
            return "optimizer_formatter"
        
        elif current_node == "optimizer_formatter":
            return "END"
        
        else:
            print(f"未定义的节点路由: {current_node}")
            return "END"

# 创建直接执行器实例
app = DirectGraphExecutor()
print("✅ 直接执行器已创建，绕过LangGraph checkpoint机制")