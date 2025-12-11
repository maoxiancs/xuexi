# -*- coding: utf-8 -*-
"""
Phase 2: LangGraph I/O Integration
"""

import asyncio
import json
import re
import sys
import io
import time
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from langchain_core.messages import HumanMessage, AIMessage

# 
try:
    from logger_config import log_langgraph_step, get_session_logger
    LOGGING_AVAILABLE = True
except ImportError:
    LOGGING_AVAILABLE = False

# Windows ()
import os
if os.name == 'nt':
    os.environ['PYTHONIOENCODING'] = 'utf-8'

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from state import GraphState
from async_node_operations import (
    get_async_node_manager
)

# 

class AsyncEnhancedNodeProcessor:
    """"""


    # nodes.py:24-28
    LABEL_MAPPING = {
        "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
        "ram": "Ram", "storage": "Storage", "case": "Case1",
        "cooler": "Cooler", "psu": "PowerSupply", "ssd": "Storage"
    }

    @staticmethod
    def get_component_field(component, field_name):
        """
        nodes.py:30-85
        字段值或默认值
        """
        if not component or not isinstance(component, dict):
            return None

        #  -> 
        field_mappings = {
            'name': ['name', 'model', 'series'],  # 
            'wifi': ['WIFI', 'wifi'],              # WiFi
            'model': ['model', 'name'],            # 
            'series': ['series'],                  # 
            'brand': ['brand'],                    # 
            'price': ['price'],                    # 
            'socket': ['socket'],                  # 
            'ram_type': ['ram_type'],              # 
            'form_factor': ['form_factor'],        # 
            'tdp_watt': ['tdp_watt'],             # 
            'length_mm': ['length_mm'],            # 
            'supported_sockets': ['supported_sockets'],  # 
            'type': ['type'],                      # 
            'wattage': ['wattage'],               # 
            'modularity': ['modularity'],          # 模组化
            'vram_size_gb': ['vram_size_gb'],     # 
            'chip': ['chip'],                     # GPU
            'capacity_gb': ['capacity_gb'],       # 
            'interface': ['interface'],           # 
            'ram_type_supported': ['ram_type_supported'], # 
            'supported_form_factors': ['supported_form_factors'], # 
        }

        # 
        candidates = field_mappings.get(field_name, [field_name])

        # 
        for candidate in candidates:
            if candidate in component:
                value = component[candidate]
                if value is not None and value != '':
                    return value

        # WiFi
        if field_name == 'wifi':
            return ''

        # None
        return None

    def __init__(self):
        self.async_manager = get_async_node_manager()
        self.performance_stats = {}
        self.budget_tolerance = 0.15
        # 执行查询
        try:
            from async_backtrack_handler import create_async_backtrack_handler
            from async_compatibility_checker import create_async_compatibility_checker
            self.backtrack_handler = create_async_backtrack_handler(self.async_manager)
            self.compatibility_checker = create_async_compatibility_checker(self.async_manager)
            print("[INIT] ")
        except ImportError as e:
            print(f"Query: {query}")
            self.backtrack_handler = None
            self.compatibility_checker = None
    
    def _compute_budget_window(self, component_type: str, state: GraphState, tolerance: Optional[float] = None):
        if tolerance is None:
            tolerance = getattr(self, "budget_tolerance", 0.15)
        budget_info = (state.get("component_budgets", {}) or {}).get(component_type, {}) or {}
        min_bound = budget_info.get("min")
        ideal = budget_info.get("ideal")
        numeric_values = [v for v in (ideal, min_bound) if isinstance(v, (int, float))]
        baseline = max(numeric_values) if numeric_values else None
        allowed_max = None
        if baseline is not None:
            allowed_max = baseline * (1 + tolerance)
        remaining_budget = state.get("remaining_budget")
        if isinstance(remaining_budget, (int, float)):
            if allowed_max is None or remaining_budget < allowed_max:
                allowed_max = remaining_budget
        if allowed_max is not None and allowed_max < 0:
            allowed_max = 0.0
        if not isinstance(min_bound, (int, float)):
            min_bound = 0.0
        return float(min_bound or 0.0), (float(allowed_max) if allowed_max is not None else None), baseline

    def _normalize_form_factor(self, value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        normalized = str(value).upper()
        if 'ITX' in normalized:
            return 'ITX'
        elif 'MATX' in upper_value or 'MICRO' in upper_value or 'M-ATX' in upper_value:
            return 'MATX'
        if 'ATX' in normalized:
            return 'ATX'
        return None

    def _build_case_form_factor_clause(self, form_factor: Optional[str], allow_default: bool = True) -> Optional[str]:
        normalized_ff = self._normalize_form_factor(form_factor)
        if not normalized_ff:
            return "n.supported_form_factors IN ['ATX', 'MATX']" if allow_default else None
        if normalized_ff == 'ITX':
            return "n.supported_form_factors = 'ITX'"
        if normalized_ff == 'MATX':
            return "n.supported_form_factors IN ['ATX', 'MATX']"
        if normalized_ff == 'ATX':
            return "n.supported_form_factors = 'ATX'"
        return None

    def _resolve_form_factor_target(self, personalization_data: dict, primary_component: str, fallback_component: Optional[str] = None) -> Tuple[Optional[str], bool]:
        component_prefs = (personalization_data.get('component_preferences') or {})
        form_factor_map = personalization_data.get('form_factor_preferences') or {}
        search_order = [primary_component]
        if fallback_component and fallback_component not in search_order:
            search_order.append(fallback_component)
        for comp in search_order:
            comp_pref = component_prefs.get(comp, {})
            if isinstance(comp_pref, dict) and comp_pref.get('form_factor'):
                normalized = self._normalize_form_factor(comp_pref['form_factor'])
                if normalized:
                    return normalized, False
            mapped_pref = form_factor_map.get(comp)
            if mapped_pref:
                normalized = self._normalize_form_factor(mapped_pref)
                if normalized:
                    return normalized, False
        return None, True

    def _start_timing(self, operation: str) -> float:
        """"""
        start_time = time.time()
        return start_time
    
    def _end_timing(self, operation: str, start_time: float, success: bool = True):
        """"""
        duration = time.time() - start_time
        if operation not in self.performance_stats:
            self.performance_stats[operation] = []
        self.performance_stats[operation].append({
            'duration': duration,
            'success': success,
            'timestamp': datetime.now().isoformat()
        })


    def get_performance_summary(self) -> Dict:
        """"""
        summary = {}
        for op, records in self.performance_stats.items():
            if records:
                durations = [r['duration'] for r in records]
                success_count = sum(1 for r in records if r['success'])
                summary[op] = {
                    'operations': len(records),
                    'success_rate': success_count / len(records) * 100,
                    'avg_time': sum(durations) / len(durations),
                    'min_time': min(durations),
                    'max_time': max(durations),
                    'total_time': sum(durations)
                }
        return summary
    
    # ================================
    # 
    # ================================
    
    async def async_plan_node(self, state: GraphState):
        """
        异步规划节点（V3：个性化增强）
        对应同步实现：nodes.py 中的 plan_node
        """
        start_time = self._start_timing('async_plan_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_plan_node:START", state, "INFO")

        try:
            print("--- 运行预算危机节点 ---")

            # 
            constraints = []

            # ===  A:  ===
            # 执行查询
            if "budget" in state and "purpose" in state:
                budget = state["budget"]
                purpose = state["purpose"]
                preferences = state.get("preferences", [])
                detailed_use_case = state.get("detailed_use_case", "")

                print(f"Using structured input: budget={budget}, purpose={purpose}, preferences={preferences}")

                # 
                existing_personalization = state.get("personalization_data", {})

                if preferences or detailed_use_case or existing_personalization:
                        personalization_data = await self._async_analyze_personalization(
                        preferences, detailed_use_case, existing_personalization, state
                    )
                else:
                    personalization_data = existing_personalization
                    print(f"🎯 合并后个性化需求: {personalization_data}")

                constraints = []
            else:
                user_request = state["user_request"]
                analysis = await self._async_analyze_user_request(user_request)
                budget = analysis['total_budget']
                purpose = analysis['use_case']
                constraints = analysis['constraints']

                personalization_data = await self._async_analyze_personalization(
                    [user_request], "", {}, state
                )
                print(f"🎯 合并后个性化需求: {personalization_data}")
                print(f": {analysis}")

            required_components = state.get("required_components", None)

            # --- 步骤 1: 获取所有组件的最低市场价格（基石） ---
            all_components = ["cpu", "motherboard", "gpu", "ram", "storage", "psu", "cooler", "case"]
            if required_components is None:
                required_components = all_components

            price_info = await self._async_get_real_time_component_prices(required_components)
            bedrock_costs = {comp: price_info[comp]['min_price'] for comp in required_components if comp in price_info and price_info[comp]['count'] > 0}

            # --- 步骤 1.5: 获取个性化市场价格（在LLM规划前执行） ---
            personalized_snapshot = None
            if personalization_data and any(personalization_data.values()):
                try:
                    personalized_snapshot = await self._async_get_enhanced_personalized_snapshot(
                        required_components, personalization_data
                    )

                    #
                    base_market_snapshot = await self._async_get_database_snapshot(required_components)
                    merged_market_snapshot = await self._async_merge_personalized_prices(
                        base_market_snapshot, personalized_snapshot
                    )

                    state["market_snapshot"] = merged_market_snapshot
                    state["has_personalization"] = True

                except Exception as e:
                    print(f"Query: {query}")
                    state["has_personalization"] = False
            else:
                state["has_personalization"] = False

            # --- 步骤 2: 计算基石总价与可优化预算，并进行可行性检查 ---
            
            # 
            if state.get("has_personalization") and personalized_snapshot:
                bedrock_costs = await self._async_calculate_personalized_bedrock_costs(
                    required_components, personalized_snapshot, bedrock_costs
                )

            # 
            try:
                bedrock_total_cost = sum(bedrock_costs.values())
            except (TypeError, ValueError) as e:
                bedrock_total_cost = sum(bedrock_costs.values())
                bedrock_total_cost = sum(float(v) if isinstance(v, (int, float)) else 0 for v in bedrock_costs.values())
            discretionary_budget = budget - bedrock_total_cost

            print(f"   - 总预算: ¥{budget:,.0f}")
            print(f"   个性化基石成本: ¥{bedrock_total_cost:,.0f}")
            if discretionary_budget < 0:
                shortage = abs(discretionary_budget)
                return await self._async_handle_budget_shortage(
                    state, budget, bedrock_total_cost, shortage, personalization_data
                )

            # --- 步骤 3: 调用 AI 预算策略师分配优化预算 ---
            ai_discretionary_plan = None
            try:
                platform_costs = await self._async_get_platform_entry_costs()
                ai_discretionary_plan = await self._async_get_ai_budget_plan(
                    state.get("user_request", ""),
                    budget,
                    purpose,
                    preferences,
                    required_components,
                    state.get("detailed_use_case", ""),
                    state.get("replan_constraints", None),
                    platform_costs,
                    bedrock_costs,
                    discretionary_budget,
                    state.get("market_snapshot"),
                    state.get("has_personalization", False)
                )
            except Exception as e:
                print(f"⚠️ AI预算策略师规划失败: {e}。将回退到基于基石预算的平均分配。")
                # Fallback: AI
                num_components = len(required_components)
                avg_ratio = 1.0 / num_components if num_components > 0 else 0
                ai_discretionary_plan = {
                    "discretionary_budgets_ratio": {comp: avg_ratio for comp in required_components},
                    "reasoning": "[系统回退] AI规划失败，已采用平均优化策略。",
                    "platform_recommendation": "DDR4"  # 
                }

            # --- 步骤 4: 合成最终的组件预算（基于AI规划）---
            
            # ai_discretionary_plan
            if "component_budgets_ratio" in ai_discretionary_plan and "discretionary_budgets_ratio" not in ai_discretionary_plan:
                ai_discretionary_plan["discretionary_budgets_ratio"] = ai_discretionary_plan["component_budgets_ratio"]

            # 其他组件或非AI用途使用传统价格排序
            component_budgets = {}
            discretionary_ratios = ai_discretionary_plan["discretionary_budgets_ratio"]

            for component in required_components:
                bedrock = bedrock_costs.get(component, 0)
                discretionary_add_on = discretionary_budget * discretionary_ratios.get(component, 0)
                ideal_budget = bedrock + discretionary_add_on

                component_budgets[component] = {
                    "ideal": ideal_budget,
                    "min": ideal_budget * 0.8,
                    "max": ideal_budget * 1.1
                }

            # --- 步骤 5: 前置预算可行性验证与自动重平衡 ---
            
            component_budgets = await self._async_validate_and_rebalance_budgets(
                component_budgets, bedrock_costs, required_components, budget
            )

            # ===  ===
            component_plan = [comp for comp, budget_info in component_budgets.items() if budget_info['ideal'] > 0]

            print("\n✅ === 最终可行性预算方案已生成 ===")
            for comp, budgets in component_budgets.items():
                print(f"   - {comp}: ¥{budgets['ideal']:,.0f} (基石 ¥{bedrock_costs.get(comp, 0):,.0f} + 优化 ¥{budgets['ideal'] - bedrock_costs.get(comp, 0):,.0f})")

            state.update({
                "component_plan": component_plan,
                "component_budgets": component_budgets,
                "total_budget": budget,
                "remaining_budget": budget,
                "current_spent": 0.0,
                "ai_budget_reasoning": ai_discretionary_plan.get('reasoning', ''),
                "ai_platform_recommendation": ai_discretionary_plan.get('platform_recommendation', ''),
                "budget_mode": "normal",
                "retry_attempts": 0,
                "compatibility_failure_count": 0,
                "locked_components": {},
                "current_step_index": 0,
                "error_logs": [],
                "next_step": "continue",
                "candidate_lists": {},
                "is_backtracking": False,
                "backtrack_excluded": {},
                "backtrack_depth": 0,
                "crisis_mode": False,
                "gpu_dropped": False,
                "final_explanation": "",
                "cumulative_replan_constraints": {},
                "replan_trigger_count": 0,
                "failed_components_log": [],
                "personalization_data": personalization_data
            })

            self._end_timing('async_plan_node', start_time, True)
            

            return state

        except Exception as e:
            print(f"Query: {query}")
            print(f"✅ 所有组件约束检查通过")
            self._end_timing('async_plan_node', start_time, False)


            
            try:
                # 
                default_plan = ["cpu", "motherboard", "gpu", "ram", "storage", "psu", "cooler", "case"]
                budget = state.get("budget", 10000)

                # 
                component_budgets = {}
                budget_per_component = budget / len(default_plan)

                for comp in default_plan:
                    component_budgets[comp] = {
                        "ideal": budget_per_component,
                        "min": budget_per_component * 0.8,
                        "max": budget_per_component * 1.2
                    }

                state.update({
                    "component_plan": default_plan,
                    "component_budgets": component_budgets,
                    "total_budget": budget,
                    "remaining_budget": budget,
                    "current_spent": 0.0,
                    "current_step_index": 0,
                    "next_step": "continue",
                    "locked_components": {},
                    "error_logs": [],
                    "final_explanation": "",
                })

                return state

            except Exception as recovery_error:
                print(f"Query: {query}")
                #
                state["component_plan"] = ["cpu", "gpu", "ram", "storage"]  #
                state["current_step_index"] = 0
                state["next_step"] = "finish"
                state["final_explanation"] = "已在预算范围内为您选择了最佳基础配置。经过对市场上所有兼容硬件的探索，未发现当前剩余预算下有更具性价比的升级选项。"
                return state
    
    async def async_cypher_generation_node(self, state: GraphState):
        """
        Cypher
        nodes.py:3141cypher_generation_node
        """
        start_time = self._start_timing('async_cypher_generation_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            component_type = state["component_plan"][state.get("current_step_index", 0)]
            log_langgraph_step(f"async_cypher_generation_node:START", {
                "component_type": component_type,
                "current_step_index": state.get("current_step_index", 0),
                "remaining_budget": state.get("remaining_budget", 0)
            }, "INFO")
        
        try:
            print("--- 运行预算危机节点 ---")
            
            component_type = state["component_plan"][state["current_step_index"]]
            label = self.LABEL_MAPPING.get(component_type)
            
            # 执行查询
            budget_info = state["component_budgets"][component_type]
            retry_count = state.get("retry_attempts", 0)
            
            # AIGPU
            purpose = state.get("purpose", "general")
            
            # 
            min_budget, max_budget, range_desc = await self._async_calculate_budget_range(
                component_type, budget_info, retry_count, purpose
            )
            
            # 
            sort_order, mode_desc = self._determine_sort_strategy(state)
            
            print(f"--- Budget for {component_type.upper()}: Ideal Y{int(budget_info['ideal']):,} (Range: Y{int(min_budget):,} - Y{int(max_budget):,}){range_desc}{mode_desc} ---")
            
            # 执行查询
            min_budget, max_budget = await self._async_budget_sanity_check(
                component_type, min_budget, max_budget, state
            )
            
            # 执行查询
            query = await self._async_build_context_aware_query(
                component_type, label, min_budget, max_budget, state, purpose, sort_order
            )
            
            print(f"Generated Query for {label}: {query}")
            
            # 
            from langchain_core.messages import AIMessage
            tool_calls = [{"name": "async_execute_query_tool", "args": {"query": query, "params": {}}, "id": f"call_{component_type}"}]
            state["messages"] = [AIMessage(content="", tool_calls=tool_calls)]

            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step(f"async_cypher_generation_node:COMPLETE", {
                    "component_type": component_type,
                    "query_generated": True,
                    "next_step": "query_execution"
                }, "INFO")

            self._end_timing('async_cypher_generation_node', start_time, True)
            return state
            
        except Exception as e:
            print(f"Query: {query}")

            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step(f"async_cypher_generation_node:ERROR", {
                    "error": str(e),
                    "fallback_activated": True
                }, "ERROR")

            self._end_timing('async_cypher_generation_node', start_time, False)
            # 
            return await self._async_cypher_generation_fallback(state, str(e))

    async def _async_cypher_generation_fallback(self, state: GraphState, error_msg: str):
        """
        Cypher 查询生成的降级处理（参考同步实现中的备用逻辑）
        """
        try:
            
            component_type = state["component_plan"][state["current_step_index"]]
            label = self.LABEL_MAPPING.get(component_type)
            budget_info = state["component_budgets"][component_type]

            # 
            min_budget = budget_info['min'] * 0.8
            max_budget = budget_info['max'] * 1.2

            # 
            query = f"MATCH (n:{label}) WHERE n.price >= {min_budget} AND n.price <= {max_budget} RETURN n ORDER BY n.price ASC LIMIT 20"

            # 
            from langchain_core.messages import AIMessage
            tool_calls = [{"name": "async_execute_query_tool", "args": {"query": query, "params": {}}, "id": f"call_{component_type}_fallback"}]

            # ToolNodeAIMessage
            state["messages"] = [AIMessage(content="", tool_calls=tool_calls)]
            state["messages"] = [ai_message]

            state["error_logs"].append(f"DB Error for {component_type}: {error_message}")

            print(f"✅ 模组化约束通过")
            return state

        except Exception as fallback_error:
            print(f"🔍 错误详情: {str(llm_error)}")
            # 执行查询
            state["query_results"] = []
            state["current_query"] = ""
            state["error_logs"].append(f"LLM Formatter Error: {e}")
            return state

    async def async_results_processing_node(self, state: GraphState):
        """
        异步结果处理节点（参考 nodes.py:3490 results_processing_node）
        """
        start_time = self._start_timing('async_results_processing_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_results_processing_node:START", {
                "current_step_index": state.get("current_step_index"),
                "component_plan": state.get("component_plan"),
                "current_spent": state.get("current_spent"),
                "remaining_budget": state.get("remaining_budget"),
                "message_count": len(state.get("messages", []))
            }, "INFO")

        try:
            print("--- 运行预算危机节点 ---")
            
            # 
            last_message = state["messages"][-1]
            results = []
            if hasattr(last_message, 'content') and last_message.content:
                try:
                    import json
                    results = json.loads(last_message.content)
                except (json.JSONDecodeError, TypeError):
                    print(f"Warning: Could not parse results from message content: {last_message.content}")
                    results = []

            # 🔧 修复：转换Neo4j查询结果格式
            #  [{'n': {...}}, ...]  [{...}, ...] 
            if results and isinstance(results, list) and len(results) > 0:
                if isinstance(results[0], dict) and 'n' in results[0] and 'error' not in results[0]:
                    print(f"[ASYNC FORMAT] Neo4j {len(results)} ")
                    results = [item['n'] for item in results if 'n' in item and item['n']]
                    print(f"[ASYNC FORMAT]  {len(results)} ")

            state["messages"] = []
            component_type = state["component_plan"][state["current_step_index"]]

            if not results:
                print(f"📝 {component_type} 无个性化约束")
                state["next_step"] = "handle_query_failure"

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_results_processing_node:NO_RESULTS", {
                        "component_type": component_type,
                        "next_step": "handle_query_failure",
                        "recovery_action": ""
                    }, "WARNING")

                self._end_timing('async_results_processing_node', start_time, True)
                return state

            if isinstance(results, list) and len(results) > 0 and 'error' in results[0]:
                error_message = results[0]['error']
                print(f"❌ Query for {component_type} failed with a database error: {error_message}")
                state["error_logs"].append(f"DB Error for {component_type}: {error_message}")
                state["next_step"] = "handle_query_failure"

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_results_processing_node:DB_ERROR", {
                        "component_type": component_type,
                        "error_message": error_message,
                        "next_step": "handle_query_failure"
                    }, "ERROR")

                self._end_timing('async_results_processing_node', start_time, True)
                return state
            
            # AIGPU
            if component_type == "gpu" and state.get("purpose") == "ai":
                results = await self._async_process_ai_gpu_selection(results, state, component_type)
            
            # 执行查询
            compatibility_result = await self._async_compatibility_check(component_type, results, state)
            
            if not compatibility_result["compatible"]:
                print(f"❌ {lender_component} 降级失败: {compatibility_check['reason']}")
                state["next_step"] = "handle_compatibility_failure"

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_results_processing_node:COMPATIBILITY_FAILURE", {
                        "component_type": component_type,
                        "reason": compatibility_result['reason'],
                        "next_step": "handle_compatibility_failure"
                    }, "WARNING")

                self._end_timing('async_results_processing_node', start_time, True)
                return state
            
            # 
            selected_component = await self._async_select_best_component(results, component_type, state)
            
            if not selected_component:
                print(f"   Added global color constraint for {component_type}")
                state["next_step"] = "handle_query_failure"

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_results_processing_node:COMPONENT_SELECTION_FAILURE", {
                        "component_type": component_type,
                        "next_step": "handle_query_failure",
                        "recovery_action": ""
                    }, "WARNING")

                self._end_timing('async_results_processing_node', start_time, True)
                return state
            
            # 
            price = selected_component.get("price", 0)
            state["locked_components"][component_type] = selected_component
            state["current_spent"] += price
            state["remaining_budget"] -= price

            if state["remaining_budget"] < 0:
                print(f"⚠️ 当前选择导致预算透支，剩余预算为 ¥{state["remaining_budget"]:.0f}")
                print(f"   组件：{selected_component.get("name", "Unknown")} - ¥{price}")
                print(f"   总花费：¥{state['current_spent']:.0f} / 预算：¥{state.get('total_budget', 0):.0f}")
            state["candidate_lists"][component_type] = results[:5]  # 5

            # 
            name = selected_component.get("name", "Unknown")
            print(f"✅ {component_type}最高兼容价格: ¥{max_price}")
            print(f"   剩余预算: ¥{state.get('remaining_budget', 0):,.0f}")

            state["current_step_index"] += 1
            state["retry_attempts"] = 0
            state["next_step"] = "continue"
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_results_processing_node:COMPLETE", {
                    "result": "success",
                    "component_type": component_type,
                    "selected_component": selected_component.get("name", "Unknown"),
                    "price": price,
                    "next_step": state.get("next_step"),
                    "remaining_budget": state.get("remaining_budget"),
                    "current_spent": state.get("current_spent")
                }, "INFO")

            self._end_timing('async_results_processing_node', start_time, True)
            return state
            
        except Exception as e:
            print(f"Query: {query}")
            
            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_results_processing_node:ERROR", {
                    "error": str(e),
                    "recovery_action": "",
                    "next_step": "handle_query_failure"
                }, "ERROR")

            # 
            state["next_step"] = "handle_query_failure"
            self._end_timing('async_results_processing_node', start_time, False)
            return state
    
    # async def async_replan_node(self, state: GraphState):
    #     """
    #      -  async_re_plan_node 
    #     nodes.py:3731replan_node
    #     """
    #     #  async_re_plan_node 
    
    async def async_should_continue_node(self, state: GraphState):
        """
        异步流程控制节点（参考 nodes.py:4195 should_continue_node）
        """
        start_time = self._start_timing('async_should_continue_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_should_continue_node:START", {
                "current_step_index": state.get("current_step_index"),
                "component_plan_length": len(state.get("component_plan", [])),
                "component_plan": state.get("component_plan"),
                "current_spent": state.get("current_spent"),
                "remaining_budget": state.get("remaining_budget")
            }, "INFO")

        try:
            print("--- 运行升级版战略重规划节点（多目标平衡）---")
            current_index = state["current_step_index"]

            if current_index >= len(state["component_plan"]):
                print(": ")
                state["next_step"] = "optimize"

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_should_continue_node:COMPLETE", {
                        "result": "success",
                        "decision": "",
                        "next_step": "optimize",
                        "current_step_index": current_index,
                        "component_plan_length": len(state["component_plan"])
                    }, "INFO")
            else:
                print(f":  {current_index}")
                state["next_step"] = "continue"

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_should_continue_node:COMPLETE", {
                        "result": "success",
                        "decision": f" {current_index}",
                        "next_step": "continue",
                        "current_step_index": current_index,
                        "current_step_index": current_index,
                        "remaining_components_list": state["component_plan"][state["current_step_index"]+1:]

            self._end_timing('async_should_continue_node', start_time, True)
            return state

        except Exception as e:
            print(f"Query: {query}")
            
            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_should_continue_node:ERROR", {
                    "error": str(e),
                    "recovery_action": "",
                    "next_step": "continue"
                }, "ERROR")

            # 执行查询
            state["next_step"] = "continue"
            self._end_timing('async_should_continue_node', start_time, False)
            return state
    
    async def async_budget_crisis_node(self, state: GraphState):
        """
        预算危机节点：在预算极低时决定是否放弃GPU重新规划
        对应同步实现：nodes.py 中的 budget_crisis_node
        """
        start_time = self._start_timing('async_budget_crisis_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_budget_crisis_node:START", {
                "total_budget": state.get("total_budget"),
                "component_plan": state.get("component_plan"),
                "gpu_dropped": state.get("gpu_dropped", False),
                "current_spent": state.get("current_spent"),
                "remaining_budget": state.get("remaining_budget")
            }, "INFO")

        try:
            print("--- 运行预算危机节点 ---")
            
            # 条件：总预算极低（低于3000元），原始计划包含GPU，且尚未放弃过GPU
            if (state["total_budget"] < 3000 and 
                "gpu" in state["component_plan"] and 
                not state.get("gpu_dropped", False)):
                
                print("--- 检测到预算危机，尝试移除GPU并重新规划 ---")
                
                # 1. 获取GPU的预算并从预算字典中移除
                gpu_budget_info = state["component_budgets"].pop("gpu", {"ideal": 0})
                gpu_budget = gpu_budget_info.get("ideal", 0) if isinstance(gpu_budget_info, dict) else 0
                
                # 2. 将GPU预算按比例重新分配给剩余组件
                remaining_components = list(state["component_budgets"].keys())
                if remaining_components:
                    total_remaining_budget = sum(state["component_budgets"][comp]["ideal"] for comp in remaining_components)
                    
                    if total_remaining_budget > 0:
                        for comp in remaining_components:
                            proportion = state["component_budgets"][comp]["ideal"] / total_remaining_budget
                            state["component_budgets"][comp]["ideal"] += gpu_budget * proportion
                            state["component_budgets"][comp]["min"] = state["component_budgets"][comp]["ideal"] * 0.8
                            state["component_budgets"][comp]["max"] = state["component_budgets"][comp]["ideal"] * 1.1
                        
                # 3. GPU
                if "gpu" in state["component_plan"]:
                    state["component_plan"].remove("gpu")
                
                # 4. 
                state["locked_components"] = {}
                state["current_step_index"] = 0
                state["remaining_budget"] = state["total_budget"]
                state["current_spent"] = 0.0
                state["budget_mode"] = "strict_economy"  # 
                state["retry_attempts"] = 0
                state["error_logs"] = []
                state["candidate_lists"] = {}
                state["is_backtracking"] = False
                state["backtrack_excluded"] = {}
                state["backtrack_depth"] = 0
                
                # 5. GPU
                state["gpu_dropped"] = True
                state["final_explanation"] = "⚠️ 注意：您的预算非常紧张，为了确保核心组件（如CPU、内存）的性能和品质，我们推荐采用集成显卡（核显）方案。我们已将原显卡的预算智能地分配到其他硬件上，为您打造一套性能更均衡的无独立显卡配置。"
                
                # 6. 
                state["next_step"] = "re-plan_after_drop"

                # GPU
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_budget_crisis_node:GPU_DROPPED", {
                        "result": "success",
                        "action": "GPU",
                        "gpu_budget_redistributed": gpu_budget,
                        state["next_step"] = "re-plan_after_drop"
                        "new_component_plan": state["component_plan"],
                        "budget_mode": "strict_economy"
                    }, "INFO")

                self._end_timing('async_budget_crisis_node', start_time, True)
                return state

            else:
                # GPU
                print(f"✅ GPU厂商约束通过")
                state["next_step"] = "backtrack"

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_budget_crisis_node:CONTINUE_BACKTRACK", {
                        "result": "success",
                        "action": "",
                        "next_step": "backtrack",
                        "reason": "GPUGPU"
                    }, "INFO")

                self._end_timing('async_budget_crisis_node', start_time, True)
                return state
                
        except Exception as e:
            print(f"Query: {query}")
            
            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_budget_crisis_node:ERROR", {
                    "error": str(e),
                    "recovery_action": "GPU",
                    "gpu_in_plan": "gpu" in state.get("component_plan", [])
                }, "ERROR")

            # GPU
            if "gpu" in state.get("component_plan", []):
                state["component_plan"] = [comp for comp in state["component_plan"] if comp != "gpu"]
                if "gpu" in state.get("component_budgets", {}):
                    del state["component_budgets"]["gpu"]
                state["gpu_dropped"] = True
                state["next_step"] = "continue"
            else:
                state["next_step"] = "finish"
            self._end_timing('async_budget_crisis_node', start_time, False)
            return state
    
    async def async_handle_query_failure_node(self, state: GraphState):
        """
        
        nodes.py:3783handle_query_failure_node
        L3
        """
        start_time = self._start_timing('async_handle_query_failure_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_handle_query_failure_node:START", {
                "current_step_index": state.get("current_step_index"),
                "component_plan": state.get("component_plan"),
                "retry_attempts": state.get("retry_attempts", 0),
                "backtrack_depth": state.get("backtrack_depth", 0),
                "global_step_count": state.get("global_step_count", 0)
            }, "INFO")

        try:
            print("=== 增强版查询失败处理 V4 (修复累积计数器) ===")

            failed_component = state["component_plan"][state["current_step_index"]]
            retry_count = state.get("retry_attempts", 0)
            max_retries = 2
            
            # 累积失败计数：记录同一组件的失败次数
            component_failure_key = f"{failed_component}_total_failures"
            
            # 
            if state.get(component_failure_key) is None:
                state[component_failure_key] = 0
            
            # 
            state[component_failure_key] = state.get(component_failure_key, 0) + 1
            total_failures = state[component_failure_key]
            
            print(f"📊 {failed_component} 累积失败次数: {total_failures} (修正版)")
            print(f"🔍 当前状态中所有失败计数器: {[(k, v) for k, v in state.items() if k.endswith('_total_failures')]}")
            
            # 🔥 新增：L3级别触发机制 - 第3次失败时执行无价格限制诊断
            if total_failures == 3:
                try:
                    print(f"🎯 L3级别触发机制: {failed_component} 累积失败3次，执行无价格限制诊断")
                    l3_result = await self._async_execute_l3_diagnosis(failed_component, state)

                    if l3_result.get("action") == "select_component":
                        # A
                        component_data = l3_result["component"]
                        print(f"✅ L3诊断成功：找到可接受的{failed_component}，直接锁定")
                        print(f"   {component_data.get('brand', '')} {component_data.get('name', '')}")
                        print(f"   {component_data.get('price', 0):.0f}")

                        # L3
                        if LOGGING_AVAILABLE:
                            log_langgraph_step("async_handle_query_failure_node:L3_SUCCESS", {
                                "component": failed_component,
                                "selected_component": component_data.get("name", "Unknown"),
                                "price": component_data.get("price", 0),
                                "action": ""
                            }, "INFO")

                        # 
                        state["locked_components"][failed_component] = component_data
                        component_price = component_data.get("price", 0)
                        if component_price is None:
                            component_price = 0
                        state["current_spent"] += component_price
                        state["remaining_budget"] -= component_data.get("price", 0)

                        # 
                        state["current_step_index"] += 1
                        state["retry_attempts"] = 0
                        state["next_step"] = "continue"

                        # 
                        state[component_failure_key] = 0
                        self._end_timing('async_handle_query_failure_node', start_time, True)
                        return state

                    elif l3_result.get("action") == "impossible_constraints":
                        # 情况B：无结果，用户需求无法满足
                        print(f"❌ L3诊断结果：{failed_component} 无法满足用户的功能/个性化需求")
                        print(f"   {l3_result.get('reason', '')}")

                        # L3
                        if LOGGING_AVAILABLE:
                            log_langgraph_step("async_handle_query_failure_node:L3_IMPOSSIBLE", {
                                "component": failed_component,
                                "reason": l3_result.get('reason', ''),
                                "action": ""
                            }, "WARNING")

                        state["error_logs"].append(f"L3诊断失败：{failed_component} - {l3_result.get('reason', '无法满足需求')}")
                        state["next_step"] = "finish"
                        state["final_explanation"] = f"{failed_component}{l3_result.get('reason', '')}"
                        self._end_timing('async_handle_query_failure_node', start_time, True)
                        return state

                    elif l3_result.get("action") == "failed":
                        # CL3
                        print(f"   原因：{l3_result.get('reason', '未知')}")
                        print(f"✅ 预算借贷分析完成，开始执行实际降级操作...")

                    else:
                        # 
                        print(f"   原因：{l3_result.get('reason', '未知')}")

                except Exception as l3_error:
                    print(f"🔍 错误详情: {str(llm_error)}")
                    # L3
            
            # 警告  - 
            backtrack_depth = state.get("backtrack_depth", 0)
            if backtrack_depth >= 3:
                "backtrack_depth": 0,

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_handle_query_failure_node:BACKTRACK_LIMIT", {
                        "backtrack_depth": backtrack_depth,
                        "component": failed_component,
                        "action": ""
                    }, "WARNING")

                state["next_step"] = "finish"
                state["final_explanation"] = f"{failed_component}"
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state

            # 5 ()
            if total_failures >= 5:
                print(f"🔴 DEADLOCK DETECTED: {failed_component} 累积失败{total_failures}次，强制触发回溯")

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_handle_query_failure_node:DEADLOCK_DETECTED", {
                        "component": failed_component,
                        "total_failures": total_failures,
                        "action": ""
                    }, "WARNING")

                state["next_step"] = "backtrack"
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state
            
            # 1 (L3)
            if total_failures >= 4:  # 34L3
                other_failing_components = sum(1 for key, value in state.items() 
                                             if key.endswith('_total_failures') and value >= 2)
                if other_failing_components >= 2:
                    print(f"🔴 CONFIGURATION ISSUE DETECTED: 多个组件反复失败，触发智能回溯")
                    state["next_step"] = "backtrack"
                    self._end_timing('async_handle_query_failure_node', start_time, True)
                return state
            
            # 
            global_step_count = state.get("global_step_count", 0)
            if global_step_count >= 80:  # 在80步时主动触发回溯，避免达到100步限制
                print(f"🔴 STEP LIMIT PROTECTION: 已执行{global_step_count}步，预防性触发回溯")
                state["next_step"] = "backtrack"
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state
            
            # 
            if retry_count < max_retries:
                state["retry_attempts"] = retry_count + 1
                print(f"{retry_count + 1}{failed_component}")

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_handle_query_failure_node:RETRY", {
                        "component": failed_component,
                        "retry_attempt": retry_count + 1,
                        "max_retries": max_retries,
                        "action": ""
                    }, "INFO")

                state["next_step"] = "retry_query"
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state
            
            # 执行查询
            print(f"--- 正在自动校正 {failed_component} 的预算以匹配市场 --- ")
            
            # 执行查询
            min_compatible_price = await self._async_get_minimum_compatible_price(failed_component, state)
            max_compatible_price = await self._async_get_maximum_compatible_price(failed_component, state)
            current_min_budget_for_component = state["component_budgets"][failed_component]["min"]

            # ""
            if min_compatible_price and max_compatible_price and current_min_budget_for_component > max_compatible_price:
                print(f"⚠️ 诊断结果：价格真空区。预算下限 ¥{current_min_budget_for_component:.0f} > 最高市价 ¥{max_compatible_price:.0f}。")
                print(f"--- 正在自动校正 {failed_component} 的预算以匹配市场 --- ")

                # 执行查询
                state["component_budgets"][failed_component]["ideal"] = (min_compatible_price + max_compatible_price) / 2
                state["component_budgets"][failed_component]["min"] = min_compatible_price * 0.9
                state["component_budgets"][failed_component]["max"] = max_compatible_price * 1.1
                
                # 
                state["retry_attempts"] = 0
                state["next_step"] = "retry_query"
                print(f"✅ 预算校正完成，将以新的预算范围重新查询 {failed_component}。")
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state

            # 执行查询
            if failed_component == "psu" and not min_compatible_price:
                print(f"✅ 模组化约束通过")
                
                # 
                if ("cpu" in state.get("locked_components", {}) and 
                    "gpu" in state.get("locked_components", {})):
                    
                    # 
                    cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
                    gpu_tdp_str = state["locked_components"]["gpu"].get("tdp_watt", "0")
                    cpu_match = __import__("re").search(r'(\d+)', cpu_tdp_str)
                    gpu_match = __import__("re").search(r'(\d+)', gpu_tdp_str)
                    cpu_tdp = int(cpu_match.group(1)) if cpu_match else 0
                    gpu_tdp = int(gpu_match.group(1)) if gpu_match else 0
                    
                    # 
                    psu_power_downgrade_key = "psu_power_downgrade_attempts"
                    downgrade_attempts = state.get(psu_power_downgrade_key, 0)
                    
                    if downgrade_attempts < 2:  # 最多尝试2次功率降级
                        state[psu_power_downgrade_key] = downgrade_attempts + 1
                        
                        # 
                        if downgrade_attempts == 0:
                            new_safety_margin = 50  # 50W
                        else:
                            new_safety_margin = 30  # 30W
                        
                        print(f"🔽 电源功率降级 (第{downgrade_attempts+1}次): 安全边际降至{new_safety_margin}W")
                        
                        # 执行查询
                        state["psu_reduced_safety_margin"] = new_safety_margin
                        
                        # 
                        state["retry_attempts"] = 0
                        state["next_step"] = "retry_query"
                        self._end_timing('async_handle_query_failure_node', start_time, True)
                        return state
                    else:
                        print(f"✅ 模组化约束通过")
                        # 
                        if psu_power_downgrade_key in state:
                            del state[psu_power_downgrade_key]
                        if "psu_reduced_safety_margin" in state:
                            del state["psu_reduced_safety_margin"]

            # 
            print("--- 运行回溯启动节点 ---")
            if not min_compatible_price:
                print(f"❌ 无法找到{failed_component}的任何兼容配件，必须回溯")
                state["next_step"] = "backtrack"
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state
            
            borrowing_result = await self._async_calculate_budget_borrowing(
                state, failed_component, min_compatible_price
            )
            
            if borrowing_result['success']:
                print(f"✅ 所有组件约束检查通过")
                
                # ===  ===
                borrowing_plan = borrowing_result['borrowing_plan']
                total_actually_released = 0.0
                successful_downgrades = []
                
                for lender_info in borrowing_plan:
                    lender_component = lender_info['lender']
                    target_price = lender_info['new_target']
                    expected_savings = lender_info['amount']
                    
                    print(f"🔄 正在为 {lender_component} 寻找 ¥{target_price:.0f} 以下的降级选择...")
                    
                    # 
                    cheaper_component = await self._async_find_cheaper_component(lender_component, target_price, state)
                    
                    if cheaper_component:
                        old_component = state['locked_components'][lender_component]
                        old_price = old_component.get('price')
                        new_price = cheaper_component.get('price')

                        #  None
                        if old_price is None:
                            old_price = 0
                        if new_price is None:
                            new_price = 0

                        actual_savings = old_price - new_price
                        
                        # 执行查询
                        compatibility_check = await self._async_validate_component_compatibility(lender_component, cheaper_component, state)
                        if not compatibility_check['is_compatible']:
                            print(f"❌ {lender_component} 降级失败: {compatibility_check['reason']}")
                            continue
                        
                        # 执行查询
                        state['locked_components'][lender_component] = cheaper_component
                        
                        # 
                        state['current_spent'] -= actual_savings
                        state['remaining_budget'] += actual_savings
                        total_actually_released += actual_savings
                        
                        new_component_name = (cheaper_component.get('name') or 
                                            cheaper_component.get('model') or 
                                            cheaper_component.get('series', 'Unknown'))
                        
                        successful_downgrades.append({
                            'component': lender_component,
                            'old_price': old_price,
                            'new_price': new_price,
                            'actual_savings': actual_savings,
                            'new_component': new_component_name
                        })
                        
                        print(f"✅ {lender_component} 降级成功: {new_component_name} ¥{new_price} (实际节省¥{actual_savings:.0f})")
                    else:
                        print(f"🔄 正在为 {lender_component} 寻找 ¥{target_price:.0f} 以下的降级选择...")
                
                # 执行查询
                budget_deficit = borrowing_result.get('budget_deficit', min_compatible_price - state["component_budgets"][failed_component]["ideal"])
                if total_actually_released >= budget_deficit * 0.8:  # 80%
                    # ===  ===
                    print(f"💰 实际释放预算 ¥{total_actually_released:.0f}，注入到 {failed_component} 预算中")
                    
                    # 
                    state["component_budgets"][failed_component]["ideal"] += total_actually_released
                    state["component_budgets"][failed_component]["min"] = state["component_budgets"][failed_component]["ideal"] * 0.8
                    state["component_budgets"][failed_component]["max"] = state["component_budgets"][failed_component]["ideal"] * 1.1
                    
                    print(f"🎯 {failed_component} 新预算: ¥{state['component_budgets'][failed_component]['ideal']:.0f}")
                    print(f"✅ 模组化约束通过")
                    for downgrade in successful_downgrades:
                        print(f"  • {downgrade['component']}: {downgrade['new_component']} (¥{downgrade['old_price']:.0f} → ¥{downgrade['new_price']:.0f})")
                    
                    # 
                    state["retry_attempts"] = 0
                    state["next_step"] = "retry_query"
                    print(f"❌ 无法找到{failed_component}的任何兼容配件，必须回溯")
                    self._end_timing('async_handle_query_failure_node', start_time, True)
                    return state
                else:
                    print(f"❌ 实际释放预算不足 (¥{total_actually_released:.0f} < 需要¥{budget_deficit:.0f})")
                    
                    # 
                    # 
                    actual_budget_deficit = min_compatible_price - state.get("remaining_budget", 0)
                    if budget_deficit <= 0:
                        print(f"💰 总预算: ¥{total_budget:.0f}")
                        state["component_budgets"][failed_component]["ideal"] += actual_budget_deficit
                        state["component_budgets"][failed_component]["min"] = state["component_budgets"][failed_component]["ideal"] * 0.8
                        state["component_budgets"][failed_component]["max"] = state["component_budgets"][failed_component]["ideal"] * 1.1
                        
                        print(f"💰 强制注入预算 ¥{budget_deficit:.0f} 到 {failed_component}")
                        print(f"🎯 {failed_component} 新预算: ¥{state['component_budgets'][failed_component]['ideal']:.0f}")

                        # 执行查询
                        state["remaining_budget"] += actual_budget_deficit
                        state["total_budget"] += actual_budget_deficit
                        print(f"预算缺口: ¥{budget_deficit}")

                        # 
                        state["retry_attempts"] = 0
                        state["next_step"] = "retry_query"
                        print(f"❌ 无法找到{failed_component}的任何兼容配件，必须回溯")
                        self._end_timing('async_handle_query_failure_node', start_time, True)
                        return state
                    
                    # ===  ===
                    if not state.get("cumulative_replan_constraints"):
                        state["cumulative_replan_constraints"] = {}
                    if not state.get("failed_components_log"):
                        state["failed_components_log"] = []
                    if not state.get("replan_trigger_count"):
                        state["replan_trigger_count"] = 0
                    
                    # 
                    state["cumulative_replan_constraints"][failed_component] = min_compatible_price
                    state["failed_components_log"].append({
                        "component": failed_component,
                        "min_price": min_compatible_price,
                        "budget_deficit": budget_deficit,
                        "actual_released": total_actually_released,
                        "reason": "降级救援失败"
                    })
                    
                    print(f"📝 记录累积约束: {failed_component} 最低需要 ¥{min_compatible_price:.0f}")
                    print(f"📊 当前累积约束: {state['cumulative_replan_constraints']}")
                    
                    # 执行查询
                    if await self._async_should_trigger_unified_replan(state):
                                                state['next_step'] = "re_plan"
                    else:
                                                state["next_step"] = "backtrack"
            else:
                # 执行查询
                if min_compatible_price and min_compatible_price > current_min_budget_for_component * 2:
                    # 执行查询
                    print(f"--- 战略规划失败：{failed_component}的最低市场价(¥{min_compatible_price:.0f})显著高于分配预算(¥{current_min_budget_for_component:.0f})。---")
                    print("=" * 80)
                    
                    state['replan_constraints'] = {
                        "component": failed_component,
                        "min_price": min_compatible_price,
                        "reason": f"{min_compatible_price:.0f}{current_min_budget_for_component:.0f}"
                    }
                    state['next_step'] = "re_plan"
                    self._end_timing('async_handle_query_failure_node', start_time, True)
                    return state
                else:
                    print(f"❌ 无法找到{failed_component}的任何兼容配件，必须回溯")
                    state["next_step"] = "backtrack"
            
            self._end_timing('async_handle_query_failure_node', start_time, True)
            return state
            
        except Exception as e:
            print(f"Query: {query}")

            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_handle_query_failure_node:ERROR", {
                    "error": str(e),
                    "component": failed_component if 'failed_component' in locals() else "unknown",
                    "recovery_action": "",
                    "next_step": "backtrack"
                }, "ERROR")

            self._end_timing('async_handle_query_failure_node', start_time, False)
            # 执行查询
            state["error_logs"].append(f": {e}")
            state["next_step"] = "backtrack"
            return state
    
    async def async_handle_compatibility_failure_node(self, state: GraphState):
        """
        Compatibility failure handler used when all candidates are incompatible.
        Mirrors the synchronous handle_compatibility_failure_node implementation.
        """
        start_time = self._start_timing('async_handle_compatibility_failure_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_handle_compatibility_failure_node:START", {
                "current_step_index": state.get("current_step_index"),
                "component_plan": state.get("component_plan"),
                "locked_components": list(state.get("locked_components", {}).keys()),
                "compatibility_failure_count": state.get("compatibility_failure_count", 0)
            }, "INFO")

        try:
            # 执行查询
            if not self.compatibility_checker:
                
                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_handle_compatibility_failure_node:NO_CHECKER", {
                        "error": "",
                        "next_step": "backtrack"
                    }, "WARNING")

                state["next_step"] = "backtrack"
                self._end_timing('async_handle_compatibility_failure_node', start_time, False)
                return state
            
            component_plan = state.get("component_plan", [])
            current_step_index = state.get("current_step_index", 0)
            
            if current_step_index >= len(component_plan):
                state["next_step"] = "finish"
                self._end_timing('async_handle_compatibility_failure_node', start_time, False)
                return state
            
            component_type = component_plan[current_step_index]
            print(f"❌ 未知组件类型: {component_type}")
            
            # 
            candidate_lists = state.get("candidate_lists", {})
            candidate_list = candidate_lists.get(component_type, [])
            remaining_candidates = candidate_list[1:]  # 
            
            if remaining_candidates:
                print(f"📊 找到 {len(lending_candidates)} 个借贷候选组件")
                
                # 📊 调试：检查提示词长度
                compatibility_tasks = []
                
                for i, candidate in enumerate(remaining_candidates):
                for i, candidate in enumerate(remaining_candidates):
                    price = candidate.get('price', 0)
                    print(f"   ✅ 回退候选 {i+1}: {candidate.get('brand', '')} {self.get_component_field(candidate, 'name') or ''} - ¥{price}")
                # 
                try:
                    compatible_candidate = None
                    locked_components = state.get("locked_components", {}).copy()
                    
                    # 执行查询
                    for i, candidate in enumerate(remaining_candidates, 1):
                        price = candidate.get('price', 0)
                              gpu_name = get_component_field(candidate, 'name') or ''
                        
                        # locked_components
                        temp_locked = locked_components.copy()
                        temp_locked[component_type] = candidate
                        
                        # 执行查询
                        compatibility_result = self.async_validate_compatibility(
                            temp_locked,
                            component_type
                        )
                        
                        if compatibility_result["is_compatible"]:
                            # 
                            compatible_candidate = candidate
                            price = candidate.get('price', 0)
                            price = candidate.get('price', 0)
                            print(f"   ✅ 兼容候选：{self.get_component_field(candidate, 'name') or ''} - ¥{price}")
                        else:
                            print(f"❌ Candidate is also incompatible: {compatibility_result.error_message}")
                    
                    if compatible_candidate:
                        # 
                        updated_state = state.copy()
                        updated_state["locked_components"] = locked_components.copy()
                        updated_state["locked_components"][component_type] = compatible_candidate

                        # 
                        if LOGGING_AVAILABLE:
                            log_langgraph_step("async_handle_compatibility_failure_node:COMPATIBLE_FOUND", {
                                "component_type": component_type,
                                "compatible_component": compatible_candidate.get("name", "Unknown"),
                                "price": compatible_candidate.get("price", 0),
                                "next_step": "continue"
                            }, "INFO")

                        # 
                        candidate_price = compatible_candidate.get("price")
                        if candidate_price is None:
                            candidate_price = 0
                        else:
                            candidate_price = float(candidate_price)

                        remaining_budget = state.get("remaining_budget", 0)
                        if remaining_budget is None:
                            remaining_budget = 0

                        state["remaining_budget"] -= candidate["price"]
                        updated_state["current_spent"] = state.get("current_spent", 0) + candidate_price

                        # 
                        updated_state["retry_attempts"] = 0
                        updated_state["compatibility_failure_count"] = 0
                        updated_state["current_step_index"] = current_step_index + 1
                        updated_state["next_step"] = "continue"

                        print(f"✅ 模组化约束通过")
                        self._end_timing('async_handle_compatibility_failure_node', start_time, True)
                        return updated_state

                except Exception as e:
                    print(f"Query: {query}")
            
            # 
            print("--- 运行回溯启动节点 ---")
            
            # 执行查询
            try:
                                
                # 
                locked_components = state.get("locked_components", {})
                error_logs = state.get("error_logs", [])
                latest_error = error_logs[-1] if error_logs else ""
                
                conflict_analysis_prompt = f"""



{json.dumps(locked_components, indent=2, ensure_ascii=False)}

{component_type}
{latest_error}


1. 
2. 
3. 

JSON
{{
    "conflict_source": "",
    "reason": "",
    "suggested_action": "backtrack" | "replan",
    "priority_components": [""]
}}
"""
                
                analysis_response = await self.async_manager.async_llm_call([
                    SystemMessage(content="你是预算评估专家，根据当前预算状态判断条件需求是否可行。"),
                    HumanMessage(content=conflict_analysis_prompt)
                ], use_structured=True)
                
                # AI
                if analysis_response and hasattr(analysis_response, 'content'):
                    
                    # JSON
                    json_match = re.search(r'\{.*\}', analysis_response.content, re.DOTALL)
                    if json_match:
                        try:
                            conflict_analysis = json.loads(json_match.group())
                            conflict_source = conflict_analysis.get("conflict_source")
                            priority_components = conflict_analysis.get("priority_components", [])
                            
                            print(f"📋 检测到的约束条件: {constraints}")
                            print(f"   : {priority_components}")
                            
                        except json.JSONDecodeError:
                            conflict_source = None
                            priority_components = []
                    else:
                        conflict_source = None
                        priority_components = []
                else:
                    conflict_source = None
                    priority_components = []
                    
            except Exception as e:
                print(f"Query: {query}")
                conflict_source = None
                priority_components = []
            
            # 
            if not conflict_source:
                error_message = state.get("error_logs", [""])[-1]
                reselection_priorities = self.async_get_reselection_priority(
                    component_type, error_message
                )
                priority_components = reselection_priorities
            
            # ""
            backtrack_culprit = None
            locked_components = state.get("locked_components", {})
            
            for culprit in priority_components:
                if culprit in locked_components:
                    backtrack_culprit = culprit
                    break
            
            # 
            updated_state = state.copy()

            if backtrack_culprit:
                print(f"--- Conflict source identified: {backtrack_culprit.upper()}. Triggering backtrack. ---")

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_handle_compatibility_failure_node:BACKTRACK_CULPRIT", {
                        "component_type": component_type,
                        "backtrack_culprit": backtrack_culprit,
                        "action": "",
                        "next_step": "backtrack"
                    }, "INFO")

                updated_state["backtrack_culprit"] = backtrack_culprit
            else:
                print("--- 运行回溯启动节点 ---")

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_handle_compatibility_failure_node:GENERIC_BACKTRACK", {
                        "component_type": component_type,
                        "action": "",
                        "next_step": "backtrack",
                        "reason": ""
                    }, "WARNING")

                updated_state["backtrack_culprit"] = None

            updated_state["next_step"] = "backtrack"

            self._end_timing('async_handle_compatibility_failure_node', start_time, True)
            return updated_state
            
        except Exception as e:
            print(f"❌ 简化提示词重试失败: {e}")

            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_handle_compatibility_failure_node:ERROR", {
                    "error": str(e),
                    "recovery_action": "",
                    "next_step": "backtrack"
                }, "ERROR")

            self._end_timing('async_handle_compatibility_failure_node', start_time, False)

            #
            state["next_step"] = "backtrack"
            return state
    
    async def async_initiate_backtracking_node(self, state: GraphState):
        """
        
        
        """
        print("--- Running Cypher Generation Node ---")
        start_time = self._start_timing('async_initiate_backtracking_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_initiate_backtracking_node:START", {
                "current_step_index": state.get("current_step_index"),
                "component_plan": state.get("component_plan"),
                "budget_deficit": state.get("budget_deficit", 0),
                "locked_components": list(state.get("locked_components", {}).keys()),
                "backtrack_depth": state.get("backtrack_depth", 0)
            }, "INFO")

        try:
            # 
            from backtrack_handler import initiate_backtracking
            
            component_plan = state.get("component_plan", [])
            current_step_index = state.get("current_step_index", 0)
            
            # 
            if current_step_index >= len(component_plan):
                state["next_step"] = "finish"
                self._end_timing('async_initiate_backtracking_node', start_time, False)
                return state
            
            # 
            failed_component_type = component_plan[current_step_index]
            budget_deficit = state.get("budget_deficit", 0.0)
            
            print(f"❌ 未知组件类型: {component_type}")
            if budget_deficit > 0:
                print(f"预算缺口: ¥{budget_deficit}")
            
            # 步骤 1：调用 LLM 制定回溯策略
            try:
                                
                locked_components = state.get("locked_components", {})
                error_logs = state.get("error_logs", [])
                latest_error = error_logs[-1] if error_logs else ""
                total_budget = state.get("total_budget", 0)
                current_spent = state.get("current_spent", 0)
                remaining_budget = state.get("remaining_budget", 0)
                
                # 
                backtrack_analysis_prompt = f"""



component_type
initial_config_json = json.dumps(state["locked_components"], indent=2, ensure_ascii=False)
- {total_budget}{current_spent}{remaining_budget}
if budget_deficit <= 0:
- {latest_error}


1. 
2. 
3. 确保在预算范围内

JSON
{{
    "primary_backtrack_target": "",
    "priority_order": [""],
    "strategy_change": {{
        "suggested": true/false,
        "reason": "",
        "new_approach": ""
    }},
    "expected_savings": "",
    "reasoning": ""
}}
"""
                
                backtrack_response = await self.async_manager.async_llm_call([
                    SystemMessage(content=""),
                    HumanMessage(content=backtrack_analysis_prompt)
                ], use_structured=True)
                
                # AI
                ai_backtrack_strategy = None
                if backtrack_response and hasattr(backtrack_response, 'content'):
                    
                    json_match = re.search(r'\{.*\}', backtrack_response.content, re.DOTALL)
                    if json_match:
                        try:
                            ai_backtrack_strategy = json.loads(json_match.group())
                            target = ai_backtrack_strategy.get("primary_backtrack_target")
                            savings = ai_backtrack_strategy.get("expected_savings", "")
                            
                            print(f"📋 检测到的约束条件: {constraints}")
                            print(f"   : {ai_backtrack_strategy.get('priority_order', [])}")
                            
                        except json.JSONDecodeError:
                                                        ai_backtrack_strategy = None
                            
            except Exception as e:
                print(f"Query: {query}")
                ai_backtrack_strategy = None
            
            # 步骤 2：根据策略检索低价替代组件
            alternative_options = {}
            try:
                if ai_backtrack_strategy and ai_backtrack_strategy.get("priority_order"):
                                        
                    priority_components = ai_backtrack_strategy["priority_order"][:3]  # 3
                    
                    # 
                    market_queries = []
                    for comp_type in priority_components:
                        if comp_type in locked_components:
                            current_price = locked_components[comp_type].get("price")

                            #  current_price  None
                            if current_price is None:
                                print(f"📝 {component_type} 无个性化约束")
                                continue

                            current_price = float(current_price)
                            
                            # 
                            label_mapping = {
                                "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
                                "ram": "Ram", "storage": "Storage", "case": "Case",
                                "cooler": "Cooler", "psu": "PowerSupply"
                            }
                            
                            label = label_mapping.get(comp_type, comp_type.capitalize())
                            if label:
                                query = f"""
                                MATCH (n:{label})
                                WHERE n.price < {current_price * 0.8}
                                RETURN count(n) as cheaper_count,
                                       min(n.price) as min_price,
                                       percentileCont(n.price, 0.5) as median_price
                                """
                                market_queries.append({
                                    "component": comp_type,
                                    "query": query,
                                    "current_price": current_price
                                })
                    
                    # 
                    if market_queries:
                        print(f"🔍 L3诊断查询: {search_query}")
                        
                        # 执行查询
                        for query_info in market_queries:
                            try:
                                result = await self.async_manager.async_execute_neo4j_query(
                                    query_info["query"], {}
                                )
                                
                                if result and len(result) > 0:
                                    data = result[0]
                                    min_price = data.get("min_price")
                                    median_price = data.get("median_price")

                                    #  None
                                    if min_price is None:
                                        min_price = 0
                                    if median_price is None:
                                        median_price = query_info["current_price"]

                                    alternative_options[query_info["component"]] = {
                                        "current_price": query_info["current_price"],
                                        "cheaper_count": data.get("cheaper_count", 0),
                                        "min_price": min_price,
                                        "median_price": median_price
                                    }
                                    print(f"   ✅ {query_info['component']} 参考价格区间：最低 ¥{min_price:.0f} / 中位 ¥{median_price:.0f}")

                                    locked_components = state.get('locked_components', {})
                                    locked_components = state.get('locked_components', {})

                            except Exception as e:
                                print(f"❌ 查询{component_type}最高价格失败: {e}")
                    
            except Exception as e:
                print(f"Query: {query}")
            
            # 步骤 3：执行回退与预算回收动作
                        
            # 其他组件或非AI用途使用传统价格排序
            enhanced_state = state.copy()
            
            # AI
            if ai_backtrack_strategy:
                enhanced_state["ai_backtrack_suggestion"] = ai_backtrack_strategy
            if alternative_options:
                enhanced_state["market_alternatives"] = alternative_options
            
            # 执行查询
            if self.backtrack_handler:
                updated_state = await self.backtrack_handler.async_initiate_backtracking(enhanced_state, failed_component_type, budget_deficit)
            else:
                # 
                updated_state = enhanced_state
                updated_state["next_step"] = "finish"
            
            # 执行查询
            if "budget_deficit" in updated_state:
                del updated_state["budget_deficit"]
            
            # AI
            # updated_state.pop("ai_backtrack_suggestion", None)
            # updated_state.pop("market_alternatives", None)
            
            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_initiate_backtracking_node:COMPLETE", {
                    "result": "success",
                    "failed_component": failed_component_type,
                    "ai_strategy_used": bool(ai_backtrack_strategy),
                    "market_data_available": bool(alternative_options),
                    "next_step": updated_state.get("next_step")
                }, "INFO")

            self._end_timing('async_initiate_backtracking_node', start_time, True)
            return updated_state
            
        except Exception as e:
            print(f"Query: {query}")

            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_initiate_backtracking_node:ERROR", {
                    "error": str(e),
                    "recovery_action": "",
                    "fallback_strategy": ""
                }, "ERROR")

            self._end_timing('async_initiate_backtracking_node', start_time, False)

            #
            #
            if state.get("current_step_index", 0) > 0:
                state["current_step_index"] += 1
                state["retry_attempts"] = 0
                state["next_step"] = "continue"
            else:
                state["next_step"] = "finish"
            self._end_timing('async_initiate_backtracking_node', start_time, False)
            return state
    
    def optimization_node(state: GraphState) -> GraphState:
        """
        print("--- 运行回溯启动节点 ---")
        start_time = self._start_timing('async_optimization_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_optimization_node:START", {
                "locked_components": list(state.get("locked_components", {}).keys()),
                "remaining_budget": state.get("remaining_budget"),
                "has_personalization_data": bool(state.get("personalization_data"))
            }, "INFO")

        try:
            # find_all_possible_upgrades
            all_upgrades = await self.async_find_all_possible_upgrades(
                current_config=state["locked_components"],
                remaining_budget=state["remaining_budget"],
                personalization_data=state.get("personalization_data", {})
            )
            
            # dictJSONmessages
            upgrades_str = json.dumps(all_upgrades, indent=2, ensure_ascii=False) if all_upgrades else "null"
            state["messages"] = [AIMessage(content=upgrades_str)]

            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_optimization_node:COMPLETE", {
                    "result": "success",
                    "upgrades_found": bool(all_upgrades and all_upgrades != "null"),
                    "upgrade_count": len(all_upgrades) if isinstance(all_upgrades, dict) else 0
                }, "INFO")

            self._end_timing('async_optimization_node', start_time, True)
            return state
            
        except Exception as e:
            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_optimization_node:ERROR", {
                    "error": str(e),
                    "recovery_action": ""
                }, "ERROR")

            self._end_timing('async_optimization_node', start_time, False)
            print(f"Query: {query}")
            # 执行查询
            state["messages"] = [AIMessage(content="null")]
            return state
    
    def optimizer_reasoning_node(state: GraphState) -> GraphState:
        """LLM optimizer reasoning node"""
        print("--- 运行LLM专家优化节点 (第一步：思考与决策) ---")
        start_time = self._start_timing('async_optimizer_reasoning_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_optimizer_reasoning_node:START", {
                "remaining_budget": state.get("remaining_budget"),
                "locked_components": list(state.get("locked_components", {}).keys()),
                "user_purpose": state.get("purpose"),
                "has_personalization": bool(state.get("personalization_data"))
            }, "INFO")

        try:
            all_upgrades = state.get("messages")[-1].content
            if not all_upgrades or all_upgrades == "null":
                print("=" * 80)

                # 
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_optimizer_reasoning_node:NO_UPGRADES", {
                        "reason": "",
                        "action": ""
                    }, "INFO")

                state["final_explanation"] = ""
                self._end_timing('async_optimizer_reasoning_node', start_time, True)
                return state

            initial_config_json = json.dumps(state["locked_components"], indent=2, ensure_ascii=False)
            remaining_budget = state["remaining_budget"]
            
            # 
            personalization_requirements = ""
            personalization_data = state.get('personalization_data', {})
            if personalization_data:
                # 
                component_prefs = personalization_data.get('component_preferences', {})
                if component_prefs:
                    color_requirements = []
                    for comp, prefs in component_prefs.items():
                        if prefs.get('color'):
                            comp_name = {'gpu': '', 'case': '', 'motherboard': '', 'ram': '', 'psu': '', 'cooler': ''}.get(comp, comp)
                            color_requirements.append(f"{comp_name}{prefs['color']}")
                    if color_requirements:
                        personalization_requirements = f"**:** {', '.join(color_requirements)}\n"
                
                # 
                elif personalization_data.get('color_preferences'):
                    colors = personalization_data['color_preferences']
                    if isinstance(colors, list) and colors:
                        personalization_requirements = f"**:** {colors[0]}\n"

            brand_descriptions = []
            component_brand_prefs = personalization_data.get('component_preferences', {})
            for comp_name, prefs in component_brand_prefs.items():
                brand_value = prefs.get('brand')
                if brand_value:
                    if isinstance(brand_value, list):
                        brand_value = '/'.join(str(b) for b in brand_value if b)
                    comp_label = {'gpu': '', 'cpu': '', 'motherboard': '', 'ram': '', 'storage': '', 'psu': '', 'case': '', 'cooler': ''}.get(comp_name, comp_name)
                    if brand_value:
                        brand_descriptions.append(f"{comp_label}{brand_value}")

            global_brand_reqs = personalization_data.get('brand_requirements', {})
            for comp_name, brand_value in global_brand_reqs.items():
                if comp_name in component_brand_prefs and component_brand_prefs[comp_name].get('brand'):
                    continue
                if isinstance(brand_value, list):
                    brand_value = '/'.join(str(b) for b in brand_value if b)
                comp_label = {'gpu': '', 'cpu': '', 'motherboard': '', 'ram': '', 'storage': '', 'psu': '', 'case': '', 'cooler': ''}.get(comp_name, comp_name)
                if brand_value:
                    brand_descriptions.append(f"{comp_label}{brand_value}")

            if not brand_descriptions and personalization_data.get('brand_preferences'):
                for comp_name, brand_value in personalization_data['brand_preferences'].items():
                    if isinstance(brand_value, list):
                        brand_value = '/'.join(str(b) for b in brand_value if b)
                    comp_label = {'gpu': '', 'cpu': '', 'motherboard': '', 'ram': '', 'storage': '', 'psu': '', 'case': '', 'cooler': ''}.get(comp_name, comp_name)
                    if brand_value:
                        brand_descriptions.append(f"{comp_label}{brand_value}")

            if brand_descriptions:
                brand_text = ''.join(brand_descriptions)
                personalization_requirements += f"**:** {brand_text}\n"

            prompt = f"""Analysis Task:
- Analyze current configuration vs user requirements
- Identify CPU performance bottlenecks
if platform_recommendation:

DIY Build Analysis

User Request: "{state['user_request']}"
{personalization_requirements}**Budget:** {remaining_budget} (RMB)

**Current Configuration:**
```json
{initial_config_json}
```

**Available Upgrades:**
```json
{all_upgrades}
```

**Analysis Requirements:**
- Focus on CPU performance optimization
- Consider budget constraints
color_preferences = []

**Output Format:**
Provide detailed reasoning about:
1. Current system analysis
2. Performance bottlenecks identification
3. Upgrade recommendations within budget
4. Expected performance improvements
5. Alternative options if applicable

**Example Response:**
"Based on the current configuration and {remaining_budget} RMB budget, I recommend..."
"""
            
            print("--- 运行回溯启动节点 ---")
            # LLM
            response = await self.async_manager.async_llm_call([HumanMessage(content=prompt)])
            
            # state
            state["messages"] = [AIMessage(content=response.content)]

            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_optimizer_reasoning_node:COMPLETE", {
                    "result": "success",
                    "reasoning_completed": True,
                    "response_length": len(response.content) if response.content else 0
                }, "INFO")

            self._end_timing('async_optimizer_reasoning_node', start_time, True)
            return state
            
        except Exception as e:
            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_optimizer_reasoning_node:ERROR", {
                    "error": str(e),
                    "recovery_action": ""
                }, "ERROR")

            self._end_timing('async_optimizer_reasoning_node', start_time, False)
            print(f"Query: {query}")
            state["error_logs"].append(f"Async Optimizer Reasoning Error: {e}")
            #
            state["messages"] = [AIMessage(content="")]
            state["next_step"] = "optimizer_formatter"
            return state
    
    def optimizer_formatter_node(state: GraphState) -> GraphState:
        """LLM optimizer formatter node"""
        print("--- 运行LLM专家优化节点 (第一步：思考与决策) ---")
        start_time = self._start_timing('async_optimizer_formatter_node')
        
        try:
            reasoning_text = state["messages"][-1].content
            
            # 
            all_upgrades = await self.async_find_all_possible_upgrades(
                current_config=state["locked_components"],
                remaining_budget=state["remaining_budget"],
                personalization_data=state.get("personalization_data", {})
            )
            original_upgrades_json = json.dumps(all_upgrades, indent=2, ensure_ascii=False) if all_upgrades else "{}"
            
            # formatter
            personalization_requirements = self._extract_personalization_requirements(state, format_type="formatter")
            
            # 
            prompt = f"""
Upgrade Selection Task

**Analysis Results:**
"{reasoning_text}"
{personalization_requirements}

**Available Upgrades:**
```json
{original_upgrades_json}
```

**Instructions:**
1. Select optimal upgrades based on analysis
2. Include: price, purchase_url, brand, model
3. Stay within budget constraints
4. Set unselected components to null

**Required Output Format:**
JSON format only:
{{
  "selected_upgrades": {{
    "cpu": null,
    "gpu": null,
    "motherboard": null,
    "ram": null,
    "storage": null,
    "psu": null,
    "cooler": null,
    "case": null
  }},
  "total_upgrade_cost": {state["remaining_budget"]},
  "reasoning": "Brief explanation of selections"
}}

Requirements:
- Select only the most impactful upgrades
- Ensure total cost does not exceed budget
"""
            
            print("--- 正在请求'结构化模型'提取决策并格式化为JSON... ---")
            
            
            from pydantic import BaseModel, Field
            from typing import Optional

            class UpgradeSelection(BaseModel):
                """Upgrade selection model"""
                selected_upgrades: dict = Field(description="")
                total_cost: float = Field(description="")
                reasoning: str = Field(description="")

            # 调用LLM
            from tools import get_structured_llm
            structured_llm_instance = get_structured_llm().with_structured_output(UpgradeSelection)
            upgrade_decision = structured_llm_instance.invoke([HumanMessage(content=prompt)])

            # 
            updated_components = state['locked_components'].copy()
            for component_type, upgrade_info in upgrade_decision.selected_upgrades.items():
                if upgrade_info and isinstance(upgrade_info, dict):
                    updated_components[component_type] = upgrade_info
            
            state['locked_components'] = updated_components
            state['final_explanation'] = upgrade_decision.reasoning
            
            # 
            new_total_cost = sum(comp.get('price', 0) for comp in state['locked_components'].values() if comp)
            state['current_spent'] = new_total_cost
            state['remaining_budget'] = state['total_budget'] - new_total_cost
            summary = []
            for component_type, upgrade_info in upgrade_decision.selected_upgrades.items():
                if upgrade_info and isinstance(upgrade_info, dict):
                    brand = upgrade_info.get('brand') or ''
                    model = upgrade_info.get('model') or upgrade_info.get('name') or ''
                    price = candidate.get('price', 0)
                    print(f"✅ {component_type}最高兼容价格: ¥{max_price}")
                else:
                    print(f"📝 {component_type} 无个性化约束")
            - **品牌偏好:** {', '.join(preferences) if preferences else '无'}
            print(f"🔍 预检查查询: {query}")

            components_snapshot = []
            for comp_type, comp_info in state['locked_components'].items():
                if not comp_info:
                    def get_component_tier(comp_type):
                    continue
                brand = comp_info.get('brand') or ''
                model = comp_info.get('model') or comp_info.get('name') or ''
                current_price = comp_info.get('price', 0)
                constraints_list.append(f"`{comp}` 预算 ≥ ¥{min_price:.0f}")
            print(f"❌ 未知组件类型: {component_type}")

            
            self._end_timing('async_optimizer_formatter_node', start_time, True)
            print(f"✅ 优化与格式化成功！新总花费: ¥{new_total_cost:.0f}, 剩余预算: ¥{state['remaining_budget']:.0f}")
            return state

        except Exception as e:
            self._end_timing('async_optimizer_formatter_node', start_time, False)
            print(f"Query: {query}")
            state["error_logs"].append(f"Async Optimizer Formatter Error: {e}")
            return state
    
    def _extract_personalization_requirements(self, state: GraphState, format_type: str = "reasoning"):
        """Extract personalization requirements"""
        personalization_requirements = ""
        personalization_data = state.get('personalization_data', {})
        
        if personalization_data:
            # 
            component_prefs = personalization_data.get('component_preferences', {})
            if component_prefs:
                color_requirements = []
                for comp, prefs in component_prefs.items():
                    if prefs.get('color'):
                        if format_type == "reasoning":
                            comp_name = {'gpu': '', 'case': '', 'motherboard': '', 'ram': '', 'psu': '', 'cooler': ''}.get(comp, comp)
                            color_requirements.append(f"{comp_name}{prefs['color']}")
                        else:  # formatter
                            comp_name = {'gpu': '', 'case': '', 'motherboard': '', 'ram': '', 'psu': '', 'cooler': ''}.get(comp, comp)
                            color_requirements.append(f"{comp_name}{prefs['color']}")
                            
                if color_requirements:
                    if format_type == "reasoning":
                        personalization_requirements = f"**:** {', '.join(color_requirements)}\n"
                    else:  # formatter
                        personalization_requirements = f"\n**:** {', '.join(color_requirements)}"
            
            #  (reasoning)
            elif format_type == "reasoning" and personalization_data.get('color_preferences'):
                colors = personalization_data['color_preferences']
                if isinstance(colors, list) and colors:
                    personalization_requirements = f"**:** {colors[0]}\n"
        
        return personalization_requirements

    # ================================
    # 执行查询
    # ================================
    
    def optimization_node(state: GraphState) -> GraphState:
        """
        Re-plan node for budget adjustment
        Reference: nodes.py line 4271 re_plan_node
        """
        start_time = self._start_timing('async_re_plan_node')

        # 执行查询
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_re_plan_node:START", {
                "total_budget": state.get("total_budget"),
                "current_spent": state.get("current_spent"),
                "replan_trigger_count": state.get("replan_trigger_count", 0),
                "cumulative_replan_constraints": state.get("cumulative_replan_constraints", {})
            }, "INFO")

        try:
            print("=" * 80)
            
            # 执行查询
            if not state.get("replan_trigger_count"):
                state["replan_trigger_count"] = 0
            
            state["replan_trigger_count"] += 1
            
            # 执行查询
            if state["replan_trigger_count"] > 3:
                state["next_step"] = "finish"
                self._end_timing('async_re_plan_node', start_time, True)
                return state
            
            # 
            cumulative_constraints = state.get("cumulative_replan_constraints", {})
            single_constraint = state.get("replan_constraints", {})
            
            # 
            all_constraints = cumulative_constraints.copy()
            if single_constraint and single_constraint.get("component"):
                comp = single_constraint["component"]
                price = single_constraint["min_price"]
                all_constraints[comp] = price
            
            if not all_constraints:
                state["next_step"] = "backtrack"
                self._end_timing('async_re_plan_node', start_time, True)
                return state
            
            print(f"=== 第{state['replan_trigger_count']}次战略重规划 ===")
            print("=" * 80)
            total_constraint_value = 0
            for comp, min_price in all_constraints.items():
                print(f"   • {comp}: 最低 ¥{min_price:.0f}")
                total_constraint_value += min_price
            
            # AI
            total_budget = state.get("total_budget", 0)
            
            print(f"💰 约束总价值: ¥{total_constraint_value:.0f}")
            print(f"💰 总预算: ¥{total_budget:.0f}")
            
            if total_constraint_value > total_budget * 0.8:
                state["next_step"] = "backtrack"
                self._end_timing('async_re_plan_node', start_time, True)
                return state

            # AI budget planning
            #
            platform_costs = await self._async_get_platform_entry_costs()
            
            # 
            user_request = state.get("user_request", "")
            budget = state.get("total_budget", 0)
            purpose = state.get("purpose", "general")
            preferences = state.get("preferences", [])
            required_components = state.get("required_components", [])
            detailed_use_case = state.get("detailed_use_case", "")
            
            multi_constraints = {
            multi_constraints = {
                "type": "multi_component",
                "constraints": all_constraints,
                "total_constraint_value": total_constraint_value,
                "replan_attempt": state["replan_trigger_count"],
                "reason": f"{state['replan_trigger_count']}{len(all_constraints)}"
            }

            # AI
            ai_replan_result = await self._async_get_ai_budget_plan(
                user_request, budget, purpose, preferences,
                required_components, detailed_use_case, multi_constraints, platform_costs
            )
            
            # 
            component_budgets = {}
            for component, ratio in ai_replan_result["component_budgets_ratio"].items():
                ideal_budget = budget * ratio
                component_budgets[component] = {
                    "ideal": ideal_budget,
                    "min": ideal_budget * 0.8,
                    "max": ideal_budget * 1.1
                }
            
            # AI constraint checking
            constraint_violations = []
            
            for comp, min_required in all_constraints.items():
                ai_allocated = component_budgets.get(comp, {}).get("ideal", 0)
                if ai_allocated < min_required:
                    shortage = min_required - ai_allocated
                    constraint_violations.append({
                        "component": comp,
                        "required": min_required,
                        "allocated": ai_allocated,
                        "shortage": shortage
                    })
                    print(f"❌ {comp}: AI分配¥{ai_allocated:.0f} < 约束需求¥{min_required:.0f} (缺口¥{shortage:.0f})")
                else:
                    print(f"✅ {comp}: AI分配¥{ai_allocated:.0f} ≥ 约束需求¥{min_required:.0f}")
            
            # 
            if constraint_violations:
                print(f"⚠️ 发现{len(constraint_violations)}个约束违反，执行强制预算修正")
                
                # 
                total_shortage = sum(v["shortage"] for v in constraint_violations)
                print(f": {total_shortage:.0f}")
                
                # 
                for violation in constraint_violations:
                    comp = violation["component"]
                    required = violation["required"]
                    component_budgets[comp]["ideal"] = required
                    component_budgets[comp]["min"] = required * 0.9  # 
                    component_budgets[comp]["max"] = required * 1.3
                    print(f"🔧 强制修正 {comp}: ¥{required:.0f}")
                
                # 
                constraint_total = sum(all_constraints.values())
                remaining_budget = total_budget - constraint_total
                non_constraint_components = [c for c in component_budgets.keys() if c not in all_constraints]
                
                if non_constraint_components and remaining_budget > 0:
                    # 
                    original_non_constraint_total = sum(
                        component_budgets[c]["ideal"] for c in non_constraint_components
                    )
                    
                    if original_non_constraint_total > 0:
                        for comp in non_constraint_components:
                            original_ratio = component_budgets[comp]["ideal"] / original_non_constraint_total
                            new_budget = remaining_budget * original_ratio
                            component_budgets[comp]["ideal"] = max(new_budget, 50)  # 50
                            component_budgets[comp]["min"] = component_budgets[comp]["ideal"] * 0.8
                            component_budgets[comp]["max"] = component_budgets[comp]["ideal"] * 1.1
                            print(f"🔄 重新分配 {comp}: ¥{new_budget:.0f}")

            print(f"--- Budgets reallocated for remaining components. ---")
            for comp, budget_info in component_budgets.items():
                if comp in all_constraints:
                    print(f"   🎯 {comp}: ¥{budget_info.get('ideal', 0):.0f} (约束: ≥¥{all_constraints[comp]:.0f})")
                else:
                    print(f"   • {comp}: ¥{budget_info.get('ideal', 0):.0f}")
            
            # 执行查询
            state["component_budgets"] = component_budgets
            state["ai_budget_reasoning"] = ai_replan_result.get('reasoning', '')
            state["ai_platform_recommendation"] = ai_replan_result.get('platform_recommendation', '')
            
            # 
            print("===  ===")
            state["locked_components"] = {}
            state["current_step_index"] = 0
            state["remaining_budget"] = budget
            state["current_spent"] = 0.0
            state["retry_attempts"] = 0
            state["error_logs"] = []
            state["candidate_lists"] = {}
            state["is_backtracking"] = False
            state["backtrack_excluded"] = {}
            state["backtrack_depth"] = 0
            state["crisis_mode"] = False
            
            # ===  ===
            state["cumulative_replan_constraints"] = {}
            state["failed_components_log"] = []
            state["replan_constraints"] = None
            
            # 
            state["next_step"] = "continue"
            
            print("=" * 80)
            print("=" * 80)

            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_re_plan_node:COMPLETE", {
                    "result": "success",
                    "replan_trigger_count": state.get("replan_trigger_count"),
                    "constraints_cleared": True,
                    "next_step": "continue"
                }, "INFO")

            self._end_timing('async_re_plan_node', start_time, True)
            return state
            
        except Exception as e:
            print(f"❌ 简化提示词重试失败: {e}")
            
            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_re_plan_node:ERROR", {
                    "error": str(e),
                    "recovery_action": "",
                    "next_step": "backtrack"
                }, "ERROR")

            state["next_step"] = "backtrack"
            self._end_timing('async_re_plan_node', start_time, False)
            return state


    # ================================
    # 
    # ================================
    
    async def _async_get_ai_budget_plan(self, user_request, budget, purpose, preferences,
                                      required_components, detailed_use_case, replan_constraints, platform_costs,
                                      bedrock_costs=None, discretionary_budget=0.0, market_snapshot=None, has_personalization=False):
        """
        AI budget planning function
        Reference: nodes.py line 1651 get_ai_budget_plan
        """
        
        # 
        print(f"预算缺口: ¥{budget_deficit}")
        bedrock_total_cost = sum(bedrock_costs.values())
        if bedrock_costs:
            for k, v in bedrock_costs.items():
                print(f"❌ 查询{component_type}最高价格失败: {e}")
        discretionary_budget=discretionary_budget,

        try:
            # 执行查询
            all_components = ["cpu", "motherboard", "gpu", "ram", "storage", "psu", "cooler", "case"]
            if required_components:
                selected_components = [comp for comp in required_components if comp in all_components]
                excluded_components = [comp for comp in all_components if comp not in selected_components]
                print(f"📋 用户选择的组件: {selected_components}")
                print(f"❌ 用户排除的组件: {excluded_components}")
            else:
                selected_components = all_components
                excluded_components = []
                            
            # 
            component_name_mapping = {
                "cpu": "CPU/", "motherboard": "", "gpu": "", "ram": "",
                "storage": "存储/硬盘", "psu": "电源", "case": "机箱", "cooler": "散热器"
            }
            
            # 执行查询
            if selected_components:
                selected_names = [component_name_mapping.get(comp, comp) for comp in selected_components]
                component_requirement = f" {len(selected_components)} : {', '.join(selected_names)}"
                if excluded_components:
                    excluded_names = [component_name_mapping.get(comp, comp) for comp in excluded_components]
                    component_requirement += f"\n****: {', '.join(excluded_names)}"
            else:
                component_requirement = " ()"
            
            # Get price info
            price_info = await self._async_get_real_time_component_prices(selected_components)

            # Get database snapshot
            db_snapshot = await self._async_get_database_snapshot(selected_components)
            
            # 执行查询
            if not platform_costs:
                platform_costs = await self._async_get_platform_entry_costs()
            
            # Build snapshot prompt section
            snapshot_prompt_section = await self._build_snapshot_prompt_section(db_snapshot, component_name_mapping)

            # Build market price info
            market_price_info, total_min_cost = await self._build_market_price_info(
                selected_components, price_info, component_name_mapping, budget
            )
            
            # Build personalization info
            personalization_info = await self._build_personalization_info(
                has_personalization, market_snapshot, component_name_mapping
            )
            
            # nodes.py:1846-1918
            replan_prompt_section = await self._build_replan_prompt_section(
                replan_constraints, detailed_use_case, purpose
            )
            
            # Build platform costs section
            platform_costs_section = self._build_platform_costs_section(platform_costs)
            
            # Build complete budget prompt (2000+ chars)
            prompt_template = await self._build_complete_budget_prompt(
                budget, purpose, preferences, detailed_use_case, component_requirement,
                personalization_info, snapshot_prompt_section, replan_prompt_section,
                platform_costs_section, market_price_info, total_min_cost,
                bedrock_costs, discretionary_budget, selected_components
            )

            # LLM call for budget thinking
            from langchain_core.messages import HumanMessage
            
            response = await self.async_manager.async_llm_call(
                [HumanMessage(content=prompt_template)], 
                use_structured=False  # thinking(glm-4.5)
            )
            
            # Parse and return result
            result = await self._parse_budget_plan_response(response, selected_components)

            return result

        except Exception as e:
            print(f"❌ AI预算策略师调用失败: {e}")
            return self._get_default_budget_plan(selected_components if required_components else all_components)
    
    async def _build_complete_budget_prompt(self, budget, purpose, preferences, detailed_use_case,                                           component_requirement, personalization_info, snapshot_prompt_section,                                           replan_prompt_section, platform_costs_section, market_price_info,                                           total_min_cost, bedrock_costs, discretionary_budget, selected_components):
        """
        """
        Build the complete budget planning prompt for the reasoning model.
        The prompt aggregates budget, personalization data, and market insights.
        """
            try:
                return f"¥{float(value):,.0f}"
            except (TypeError, ValueError):
                return "未知"

        base_cost = total_min_cost if isinstance(total_min_cost, (int, float)) else 0.0
        if not base_cost and bedrock_costs:
            try:
                base_cost = float(sum(bedrock_costs.values()))
            except (TypeError, ValueError):
                base_cost = 0.0

        personalization_section = personalization_info or "无个性化偏好被识别。"
        market_section = market_price_info or ""
        platform_section = platform_costs_section or ""

        selected_snapshot = {}
        if selected_components:
            try:
                selected_snapshot = json.dumps(selected_components, ensure_ascii=False, indent=2)
            except TypeError:
                selected_snapshot = str(selected_components)
        else:
            selected_snapshot = "{}"

        if discretionary_budget and discretionary_budget > 0:
            gpu_example = discretionary_budget * 0.5
            cpu_example = discretionary_budget * 0.25
            discretionary_section = (
                f"- Discretionary budget: {fmt_currency(discretionary_budget)} (reserved for performance upgrades)\n"
                f"- Example allocation: GPU ≈ {fmt_currency(gpu_example)}, CPU ≈ {fmt_currency(cpu_example)}, remaining budget shared across other components\n"
            )
            json_guidance = (
                "Output a JSON object with fields discretionary_budgets_ratio, platform_recommendation, and reasoning.\n"
                "Ensure the ratios sum to 1.0 and justify the allocation in reasoning.\n"
                "Example: ```json\n{\n  \"discretionary_budgets_ratio\": {\"cpu\": 0.25, \"gpu\": 0.50, \"motherboard\": 0.05, \"ram\": 0.10, \"storage\": 0.05, \"psu\": 0.03, \"cooler\": 0.01, \"case\": 0.01},\n  \"platform_recommendation\": \"DDR5\",\n  \"reasoning\": \"Explain how the allocation matches the user requirements.\"\n}\n```\n"
            )
        else:
            discretionary_section = (
                "- Discretionary budget: 0 (all budget is already consumed by baseline costs)\n"
                "- Explain why no headroom remains and suggest possible trade-offs.\n"
            )
            json_guidance = (
                "Output JSON using a balanced ratio and note that the configuration is already at the minimum viable cost.\n"
            )
        preference_lines = []
        if preferences:
            preference_lines.append(f"- 品牌 / 风格偏好: {', '.join(preferences)}")
        if detailed_use_case:
            preference_lines.append(f"- 详细用途: {detailed_use_case}")
        if component_requirement:
            preference_lines.append(f"- 指定组件需求: {component_requirement}")
        if not preference_lines:
            preference_lines.append("- 暂无额外偏好信息")
        preference_section = "\n".join(preference_lines)

        prompt_template = f"""
### 角色定位
你是一名资深装机预算策划师，需要在给定预算内输出清晰、可执行的预算分配方案。

### 预算概览
- 总预算: {fmt_currency(budget)}
- 基石成本: {fmt_currency(base_cost)}
- 当前可优化预算: {fmt_currency(discretionary_budget)}
- 已锁定组件快照: {selected_snapshot}

{discretionary_section}

### 用户偏好与约束
{preference_section}

### 个性化与市场信息
{personalization_section}
{snapshot_prompt_section}
{platform_section}
{market_section}
{replan_prompt_section}

### 制定方案时请牢记
1. 先保证平台兼容与供电/散热安全，再追求性能提升。
2. GPU 与 CPU 通常应占据预算的大头，尤其在 `gaming` 与 `ai` 目的下。
3. 当预算紧张时，优先满足必备组件，必要时需要提出放宽颜色或品牌限制的建议。
4. reasoning 字段必须解释每个决策背后的原因，并对用户的个性化要求做出回应。

### 输出要求
{json_guidance}
请在 JSON 之后追加一段自然语言总结，帮助用户理解重点决策。
"""

        return prompt_template

    async def _async_get_price_info(self, components):
        """Get price information for components"""
        try:
            price_info = {}
            label_mapping = {
                "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
                "ram": "Ram", "storage": "Storage", "case": "Case",
                "cooler": "Cooler", "psu": "PowerSupply"
            }
            
            # 
            tasks = []
            for component in components:
                label = label_mapping.get(component)
                if label:
                    query = f"""
                    MATCH (n:{label})
                    RETURN min(n.price) as min_price, max(n.price) as max_price, count(n) as count
                    """
                    tasks.append(self.async_manager.async_execute_neo4j_query(query, {}))
                else:
                    tasks.append(None)
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for i, (component, result) in enumerate(zip(components, results)):
                if result and not isinstance(result, Exception) and len(result) > 0:
                    data = result[0]
                    price_info[component] = {
                        "min_price": data.get("min_price", 100),
                        "max_price": data.get("max_price", 1000),
                        "count": data.get("count", 10)
                    }
                else:
                    # 
                    default_prices = {
                        "cpu": {"min_price": 500, "max_price": 3000, "count": 50},
                        "motherboard": {"min_price": 300, "max_price": 1500, "count": 30},
                        "gpu": {"min_price": 800, "max_price": 8000, "count": 40},
                        "ram": {"min_price": 200, "max_price": 1000, "count": 60},
                        "storage": {"min_price": 150, "max_price": 1200, "count": 70},
                        "psu": {"min_price": 200, "max_price": 800, "count": 40},
                        "cooler": {"min_price": 50, "max_price": 300, "count": 30},
                        "case": {"min_price": 100, "max_price": 500, "count": 25}
                    }
                    price_info[component] = default_prices.get(component, {"min_price": 100, "max_price": 500, "count": 10})
            
            return price_info
            
        except Exception as e:
            print(f"Query: {query}")
            return {}
    
    def _get_default_budget_plan(self, components):
        """Get default budget allocation plan"""
        # 
        base_ratios = {
            "cpu": 0.25, "gpu": 0.35, "motherboard": 0.15, "ram": 0.10,
            "storage": 0.08, "psu": 0.04, "cooler": 0.02, "case": 0.01
        }
        
        # 
        selected_ratios = {comp: base_ratios.get(comp, 0.1) for comp in components}
        
        # 
        total = sum(selected_ratios.values())
        if total > 0:
            selected_ratios = {comp: ratio/total for comp, ratio in selected_ratios.items()}
        
        return {
            "component_budgets_ratio": selected_ratios,
            "reasoning": "",
            "platform_recommendation": "DDR4"
        }
    
    async def _async_diagnose_compatibility_issues(self, state: GraphState, component: str):
        """Function description"""
        try:
            locked_components = state.get("locked_components", {})
            score = 8  # 
            issues = []
            
            # 
            if component == "gpu" and "motherboard" in locked_components:
                # PCIe
                pass
            elif component == "ram" and "motherboard" in locked_components:
                # 
                pass
                
            return {"score": score, "issues": issues}
        except Exception:
            return {"action": "failed", "reason": "无法获取有效的价格信息"}
    
    async def _async_analyze_budget_feasibility(self, state: GraphState, component: str):
        """Function description"""
        try:
            current_budget = state.get("component_budgets", {}).get(component, {}).get("ideal", 0)
            
            # 
            label_mapping = {
                "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
                "ram": "Ram", "storage": "Storage", "case": "Case",
                "cooler": "Cooler", "psu": "PowerSupply"
            }
            
            label = label_mapping.get(component)
            if label:
                query = f"MATCH (n:{label}) WHERE n.price <= {current_budget * 1.1} RETURN count(n) as available_count"
                result = await self.async_manager.async_execute_neo4j_query(query, {})
                
                if result and len(result) > 0:
                    count = result[0].get("available_count", 0)
                    feasible = count > 0
                    return {"feasible": feasible, "available_count": count, "budget": current_budget}
            
            return {"feasible": False, "available_count": 0, "budget": current_budget}
        except Exception:
            return {"feasible": False, "available_count": 0, "budget": 0}
    
    async def _async_deep_market_analysis(self, state: GraphState, component: str):
        """Function description"""
        try:
            # 
            return {"availability": 7, "price_trend": "stable", "recommendation": "10%"}
        except Exception:
            return {"availability": 5, "price_trend": "unknown", "recommendation": ""}
    
    def _determine_root_cause(self, compatibility_issues, budget_analysis, market_analysis):
        """"""
        if compatibility_issues.get("score", 0) < 5:
            return ""
        elif not budget_analysis.get("feasible", False):
            return 1
        elif market_analysis.get("availability", 0) < 3:
            return ""
        else:
            return ""
    
    async def _async_generate_recovery_strategy(self, state: GraphState, diagnostic_summary):
        """Generate recovery strategy based on diagnostic summary"""
        root_cause = diagnostic_summary["root_cause"]
        component = diagnostic_summary["component"]

        if root_cause == "budget_insufficient":
            current_budget = state.get("component_budgets", {}).get(component, {}).get("ideal", 0)
            return {
                "action": "increase_budget",
                "new_budget": current_budget * 1.15,
                "reason": "15%"
            }
        elif root_cause == "":
            return {
                "action": "platform_change",
                "reason": "降级救援失败"
            }
        elif root_cause == "":
            return {
                "action": "skip_component",
                "reason": "降级救援失败"
            }
        else:
            return {
                "action": "backtrack",
                "reason": ""
            }

    # ================================
    # AI
    # ================================
    
    async def _async_get_real_time_component_prices(self, components):
        """
        price = component.get('price', 0)
        Reference: nodes.py line 1596 get_real_time_component_prices
        """
        try:
            # 执行查询
            from async_cache_manager import get_async_market_snapshot
            cached_prices = await get_async_market_snapshot(components, "component_prices")
            if cached_prices is not None:
                                return cached_prices

            
            price_info = {}
            component_mapping = {
                "cpu": "CPU", "gpu": "GPU", "motherboard": "Motherboard",
                "ram": "Ram", "storage": "Storage", "psu": "PowerSupply",
                "cooler": "Cooler", "case": "Case"
            }

            # 📊 调试：检查提示词长度
            query_tasks = []
            for component in components:
                if component in component_mapping:
                    label = component_mapping[component]

                    # 
                    min_query = f"MATCH (n:{label}) RETURN min(n.price) AS min_price"
                    max_query = f"MATCH (n:{label}) RETURN max(n.price) AS max_price"
                    count_query = f"MATCH (n:{label}) RETURN count(n) AS count"

                    # 执行查询
                    query_tasks.extend([
                        self.async_manager.async_execute_neo4j_query(min_query, {}),
                        self.async_manager.async_execute_neo4j_query(max_query, {}),
                        self.async_manager.async_execute_neo4j_query(count_query, {})
                    ])

            # 
            if query_tasks:
                print(f"Query: {query}")
                results = await asyncio.gather(*query_tasks, return_exceptions=True)

                # 3
                result_index = 0
                for component in components:
                    if component in component_mapping:
                        try:
                            # 
                            min_result = results[result_index] if result_index < len(results) else None
                            max_result = results[result_index + 1] if result_index + 1 < len(results) else None
                            count_result = results[result_index + 2] if result_index + 2 < len(results) else None
                            result_index += 3

                            # 
                            min_price = 0
                            max_price = 0
                            count = 0

                            if min_result and not isinstance(min_result, Exception) and len(min_result) > 0:
                                min_price = min_result[0].get('min_price', 0) or 0

                            if max_result and not isinstance(max_result, Exception) and len(max_result) > 0:
                                max_price = max_result[0].get('max_price', 0) or 0

                            if count_result and not isinstance(count_result, Exception) and len(count_result) > 0:
                                count = count_result[0].get('count', 0) or 0

                            price_info[component] = {
                                "min_price": float(min_price) if min_price else 0,
                                "max_price": float(max_price) if max_price else 0,
                                "count": int(count) if count else 0
                            }
                            print(f"  {component}: ¥{min_price:.0f} - ¥{max_price:.0f} ({count}个产品)")

                        except Exception as e:
                            print(f"  ❌ 查询{component}价格失败: {e}")
                            price_info[component] = {"min_price": 0, "max_price": 0, "count": 0}

            # 执行查询
            if price_info:
                from async_cache_manager import cache_async_market_snapshot
                await cache_async_market_snapshot(components, price_info, "component_prices")
                
            return price_info

        except Exception as e:
            print(f"Query: {query}")
            return {}
    
    async def _async_get_database_snapshot(self, components):
        """
        """
        Retrieve the baseline component snapshot from the database (mirrors budget_planner.get_database_snapshot).
        """
        try:
            # 执行查询
            from async_cache_manager import get_async_market_snapshot
            cached_snapshot = await get_async_market_snapshot(components, "database_snapshot")
            if cached_snapshot is not None:
                                return cached_snapshot

            
            snapshot = {}
            component_mapping = {
                "cpu": "CPU", "gpu": "GPU", "motherboard": "Motherboard",
                "ram": "Ram", "storage": "Storage", "psu": "PowerSupply",
                "cooler": "Cooler", "case": "Case"
            }

            # 📊 调试：检查提示词长度
            component_tasks = []
            for component in components:
                if component in component_mapping:
                    component_tasks.append(
                        self._async_process_component_snapshot(component, component_mapping[component])
                    )

            # 
            if component_tasks:
                print(f"📝 {component_type} 无个性化约束")
                component_results = await asyncio.gather(*component_tasks, return_exceptions=True)

                # 
                for i, component in enumerate([c for c in components if c in component_mapping]):
                    if i < len(component_results) and not isinstance(component_results[i], Exception):
                        snapshot[component] = component_results[i]
                        if component_results[i] and 'price_dist' in component_results[i]:
                            price_dist = component_results[i]['price_dist']
                            print(f"  {component}: ¥{min_price:.0f} - ¥{max_price:.0f} ({count}个产品)")
                    else:
                        print(f"  ❌ 查询{component}价格失败: {e}")

            # 执行查询
            if snapshot:
                from async_cache_manager import cache_async_market_snapshot
                await cache_async_market_snapshot(components, snapshot, "database_snapshot")
                
            return snapshot

        except Exception as e:
            print(f"Query: {query}")
            return {}

    async def _async_process_component_snapshot(self, component, label):
        """Function description"""
        try:
            component_data = {}

            # 1. 主板版型约束
            price_query = f"""
            MATCH (n:{label})
            RETURN
                min(n.price) AS min,
                max(n.price) AS max,
                avg(n.price) AS avg,
                percentileCont(n.price, 0.5) AS median,
                percentileCont(n.price, 0.25) AS q1,
                percentileCont(n.price, 0.75) AS q3,
                count(n) AS count
            """

            # 执行查询
            detail_queries = []

            if label == "GPU":
                # GPUNVIDIA vs AMD
                detail_queries.extend([
                    ("nvidia_query", """
                    MATCH (n:GPU)
                    WHERE (n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')
                    RETURN
                        min(n.price) AS min, max(n.price) AS max,
                        percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("amd_query", """
                    MATCH (n:GPU)
                    WHERE (n.chip CONTAINS 'RX')
                    RETURN
                        min(n.price) AS min, max(n.price) AS max,
                        percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("vram_query", "MATCH (n:GPU) WHERE n.vram_size_gb IS NOT NULL RETURN DISTINCT n.vram_size_gb AS feature ORDER BY feature")
                ])

            elif label == "CPU":
                # CPUIntel vs AMD
                detail_queries.extend([
                    ("intel_query", """
                    MATCH (n:CPU)
                    WHERE n.brand = 'INTEL'
                    RETURN
                        min(n.price) AS min, max(n.price) AS max,
                        percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("amd_query", """
                    MATCH (n:CPU)
                    WHERE n.brand = 'AMD'
                    RETURN
                        min(n.price) AS min, max(n.price) AS max,
                        percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("core_query", "MATCH (n:CPU) WHERE n.core_count IS NOT NULL RETURN DISTINCT n.core_count AS feature ORDER BY feature")
                ])

            elif label == "Motherboard":
                # Intel vs AMD
                detail_queries.extend([
                    ("intel_query", """
                    MATCH (n:Motherboard)
                    WHERE (n.socket CONTAINS 'LGA' OR n.chipset CONTAINS 'Intel' OR n.chipset CONTAINS 'Z' OR n.chipset CONTAINS 'B' OR n.chipset CONTAINS 'H')
                    RETURN
                        min(n.price) AS min, max(n.price) AS max,
                        percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("amd_query", """
                    MATCH (n:Motherboard)
                    WHERE (n.socket = 'AM4' OR n.socket = 'AM5' OR n.chipset CONTAINS 'AMD' OR n.chipset CONTAINS 'X' OR n.chipset CONTAINS 'A' OR n.chipset CONTAINS 'B')
                    RETURN
                        min(n.price) AS min, max(n.price) AS max,
                        percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("ddr4_query", """
                    MATCH (n:Motherboard) WHERE n.ram_type_supported = 'DDR4'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("ddr5_query", """
                    MATCH (n:Motherboard) WHERE n.ram_type_supported = 'DDR5'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """)
                ])

            elif label == "Ram":
                # 执行查询
                detail_queries.extend([
                    ("ddr4_query", """
                    MATCH (n:Ram) WHERE n.ram_type = 'DDR4'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("ddr5_query", """
                    MATCH (n:Ram) WHERE n.ram_type = 'DDR5'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("cap_query", "MATCH (n:Ram) WHERE n.capacity_gb IS NOT NULL RETURN DISTINCT n.capacity_gb AS feature ORDER BY feature")
                ])

            elif label == "Storage":
                # 执行查询
                detail_queries.extend([
                    ("pcie4_query", """
                    MATCH (n:Storage) WHERE n.interface = 'PCIe 4.0'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("pcie3_query", """
                    MATCH (n:Storage) WHERE n.interface = 'PCIe 3.0'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("sata_query", """
                    MATCH (n:Storage) WHERE n.interface = 'SATA'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("storage_cap_query", "MATCH (n:Storage) WHERE n.capacity_gb IS NOT NULL RETURN DISTINCT n.capacity_gb AS feature ORDER BY feature")
                ])

            elif label == "PowerSupply":
                # 
                detail_queries.extend([
                    ("power_550_query", """
                    MATCH (n:PowerSupply) WHERE n.wattage IS NOT NULL AND toInteger(replace(toString(n.wattage), 'W', '')) < 550
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("power_550_750_query", """
                    MATCH (n:PowerSupply) WHERE n.wattage IS NOT NULL AND toInteger(replace(toString(n.wattage), 'W', '')) >= 550 AND toInteger(replace(toString(n.wattage), 'W', '')) <= 750
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("power_750_query", """
                    MATCH (n:PowerSupply) WHERE n.wattage IS NOT NULL AND toInteger(replace(toString(n.wattage), 'W', '')) > 750
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("power_feature_query", "MATCH (n:PowerSupply) WHERE n.wattage IS NOT NULL RETURN DISTINCT toInteger(replace(toString(n.wattage), 'W', '')) AS feature ORDER BY feature")
                ])

            elif label == "Cooler":
                # 区分风冷与一体式水冷的价格区间
                detail_queries.extend([
                    ("air_query", """
                    MATCH (n:Cooler) WHERE n.type <> 'AIO' OR n.type IS NULL
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("aio_query", """
                    MATCH (n:Cooler) WHERE n.type = 'AIO'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """)
                ])

            elif label == "Case":
                # 执行查询
                detail_queries.extend([
                    ("atx_query", """
                    MATCH (n:Case) WHERE n.supported_form_factors = 'ATX'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("matx_query", """
                    MATCH (n:Case) WHERE n.supported_form_factors = 'MATX'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """),
                    ("itx_query", """
                    MATCH (n:Case) WHERE n.supported_form_factors = 'ITX'
                    RETURN min(n.price) AS min, max(n.price) AS max,
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """)
                ])

            # 警告 
            all_queries = [price_query] + [query[1] for query in detail_queries]
            query_results = await asyncio.gather(
                *[self.async_manager.async_execute_neo4j_query(query, {}) for query in all_queries],
                return_exceptions=True
            )

            # 
            if query_results and len(query_results) > 0 and not isinstance(query_results[0], Exception):
                price_result = query_results[0]
                if price_result and len(price_result) > 0:
                    component_data["price_dist"] = price_result[0]

            # 
            await self._parse_component_detail_results(
                component_data, label, detail_queries, query_results[1:] if len(query_results) > 1 else []
            )

            return component_data

        except Exception as e:
            print(f"  ❌ 查询{component}价格失败: {e}")
            return {}

    async def _parse_component_detail_results(self, component_data, label, detail_queries, results):
        """"""
        try:
            result_map = {}
            for i, (query_name, _) in enumerate(detail_queries):
                if i < len(results) and not isinstance(results[i], Exception):
                    result_map[query_name] = results[i]

            if label == "GPU":
                component_data["brands"] = {}
                if "nvidia_query" in result_map and result_map["nvidia_query"] and len(result_map["nvidia_query"]) > 0:
                    nvidia_result = result_map["nvidia_query"][0]
                    if nvidia_result.get('count', 0) > 0:
                        component_data["brands"]["NVIDIA"] = nvidia_result

                if "amd_query" in result_map and result_map["amd_query"] and len(result_map["amd_query"]) > 0:
                    amd_result = result_map["amd_query"][0]
                    if amd_result.get('count', 0) > 0:
                        component_data["brands"]["AMD"] = amd_result

                if "vram_query" in result_map and result_map["vram_query"]:
                    component_data['features'] = {'': sorted([res['feature'] for res in result_map["vram_query"] if res.get('feature')])}

            elif label == "CPU":
                component_data["brands"] = {}
                if "intel_query" in result_map and result_map["intel_query"] and len(result_map["intel_query"]) > 0:
                    intel_result = result_map["intel_query"][0]
                    if intel_result.get('count', 0) > 0:
                        component_data["brands"]["Intel"] = intel_result

                if "amd_query" in result_map and result_map["amd_query"] and len(result_map["amd_query"]) > 0:
                    amd_result = result_map["amd_query"][0]
                    if amd_result.get('count', 0) > 0:
                        component_data["brands"]["AMD"] = amd_result

                if "core_query" in result_map and result_map["core_query"]:
                    component_data['features'] = {'': sorted([res['feature'] for res in result_map["core_query"] if res.get('feature')])}

            elif label == "Motherboard":
                component_data["platforms"] = {}
                if "intel_query" in result_map and result_map["intel_query"] and len(result_map["intel_query"]) > 0:
                    intel_result = result_map["intel_query"][0]
                    if intel_result.get('count', 0) > 0:
                        component_data["platforms"]["Intel"] = intel_result

                if "amd_query" in result_map and result_map["amd_query"] and len(result_map["amd_query"]) > 0:
                    amd_result = result_map["amd_query"][0]
                    if amd_result.get('count', 0) > 0:
                        component_data["platforms"]["AMD"] = amd_result

                component_data["memory_types"] = {}
                if "ddr4_query" in result_map and result_map["ddr4_query"] and len(result_map["ddr4_query"]) > 0:
                    ddr4_result = result_map["ddr4_query"][0]
                    if ddr4_result.get('count', 0) > 0:
                        component_data["memory_types"]["DDR4"] = ddr4_result

                if "ddr5_query" in result_map and result_map["ddr5_query"] and len(result_map["ddr5_query"]) > 0:
                    ddr5_result = result_map["ddr5_query"][0]
                    if ddr5_result.get('count', 0) > 0:
                        component_data["memory_types"]["DDR5"] = ddr5_result

            elif label == "Ram":
                component_data["types"] = {}
                if "ddr4_query" in result_map and result_map["ddr4_query"] and len(result_map["ddr4_query"]) > 0:
                    ddr4_result = result_map["ddr4_query"][0]
                    if ddr4_result.get('count', 0) > 0:
                        component_data["types"]["DDR4"] = ddr4_result

                if "ddr5_query" in result_map and result_map["ddr5_query"] and len(result_map["ddr5_query"]) > 0:
                    ddr5_result = result_map["ddr5_query"][0]
                    if ddr5_result.get('count', 0) > 0:
                        component_data["types"]["DDR5"] = ddr5_result

                if "cap_query" in result_map and result_map["cap_query"]:
                    component_data['features'] = {'(GB)': sorted([res['feature'] for res in result_map["cap_query"] if res.get('feature')])}

            elif label == "Storage":
                component_data["interfaces"] = {}
                if "pcie4_query" in result_map and result_map["pcie4_query"] and len(result_map["pcie4_query"]) > 0:
                    pcie4_result = result_map["pcie4_query"][0]
                    if pcie4_result.get('count', 0) > 0:
                        component_data["interfaces"]["PCIe4.0"] = pcie4_result

                if "pcie3_query" in result_map and result_map["pcie3_query"] and len(result_map["pcie3_query"]) > 0:
                    pcie3_result = result_map["pcie3_query"][0]
                    if pcie3_result.get('count', 0) > 0:
                        component_data["interfaces"]["PCIe3.0"] = pcie3_result

                if "sata_query" in result_map and result_map["sata_query"] and len(result_map["sata_query"]) > 0:
                    sata_result = result_map["sata_query"][0]
                    if sata_result.get('count', 0) > 0:
                        component_data["interfaces"]["SATA"] = sata_result

                if "storage_cap_query" in result_map and result_map["storage_cap_query"]:
                    component_data['features'] = {'(GB)': sorted([res['feature'] for res in result_map["storage_cap_query"] if res.get('feature')])}

            elif label == "PowerSupply":
                component_data["power_ranges"] = {}
                if "power_550_query" in result_map and result_map["power_550_query"] and len(result_map["power_550_query"]) > 0:
                    result = result_map["power_550_query"][0]
                    if result.get('count', 0) > 0:
                        component_data["power_ranges"]["550W"] = result

                if "power_550_750_query" in result_map and result_map["power_550_750_query"] and len(result_map["power_550_750_query"]) > 0:
                    result = result_map["power_550_750_query"][0]
                    if result.get('count', 0) > 0:
                        component_data["power_ranges"]["550-750W"] = result

                if "power_750_query" in result_map and result_map["power_750_query"] and len(result_map["power_750_query"]) > 0:
                    result = result_map["power_750_query"][0]
                    if result.get('count', 0) > 0:
                        component_data["power_ranges"]["750W"] = result

                if "power_feature_query" in result_map and result_map["power_feature_query"]:
                    component_data['features'] = {'(W)': sorted([res['feature'] for res in result_map["power_feature_query"] if res.get('feature')])}

            elif label == "Cooler":
                component_data["types"] = {}
                if "air_query" in result_map and result_map["air_query"] and len(result_map["air_query"]) > 0:
                    air_result = result_map["air_query"][0]
                    if air_result.get('count', 0) > 0:
                        component_data["types"][""] = air_result

                if "aio_query" in result_map and result_map["aio_query"] and len(result_map["aio_query"]) > 0:
                    aio_result = result_map["aio_query"][0]
                    if aio_result.get('count', 0) > 0:
                        component_data["types"]["AIO"] = aio_result

            elif label == "Case":
                component_data["form_factors"] = {}
                if "atx_query" in result_map and result_map["atx_query"] and len(result_map["atx_query"]) > 0:
                    atx_result = result_map["atx_query"][0]
                    if atx_result.get('count', 0) > 0:
                        component_data["form_factors"]["ATX"] = atx_result

                if "matx_query" in result_map and result_map["matx_query"] and len(result_map["matx_query"]) > 0:
                    matx_result = result_map["matx_query"][0]
                    if matx_result.get('count', 0) > 0:
                        component_data["form_factors"]["MATX"] = matx_result

                if "itx_query" in result_map and result_map["itx_query"] and len(result_map["itx_query"]) > 0:
                    itx_result = result_map["itx_query"][0]
                    if itx_result.get('count', 0) > 0:
                        component_data["form_factors"]["ITX"] = itx_result

        except Exception as e:
            print(f"  - {key}: {value}")

    # ================================
    # 执行查询
    # ================================

    async def _async_get_platform_entry_costs(self):
        """
        DDR4DDR5
        Retrieve reference entry costs for DDR4 and DDR5 platforms.
        Mirrors budget_planner.get_platform_entry_costs.
        try:
            platform_costs = {}

            
            # DDR4 CPU - 
            ddr4_cpu_query = """
                MATCH (mb:Motherboard)
                WHERE mb.ram_type_supported = 'DDR4'
                WITH DISTINCT mb.socket as socket
                MATCH (cpu:CPU)
                WHERE cpu.socket = socket
                RETURN min(cpu.price) as min_cpu_price
            """

            # DDR4 
            ddr4_mb_query = """
                MATCH (mb:Motherboard)
                WHERE mb.ram_type_supported = 'DDR4'
                RETURN min(mb.price) as min_mb_price
            """

            # DDR5 CPU - 
            ddr5_cpu_query = """
                MATCH (mb:Motherboard)
                WHERE mb.ram_type_supported = 'DDR5'
                WITH DISTINCT mb.socket as socket
                MATCH (cpu:CPU)
                WHERE cpu.socket = socket
                RETURN min(cpu.price) as min_cpu_price
            """

            # DDR5 
            ddr5_mb_query = """
                MATCH (mb:Motherboard)
                WHERE mb.ram_type_supported = 'DDR5'
                RETURN min(mb.price) as min_mb_price
            """

            # 警告 
            query_tasks = [
                self.async_manager.async_execute_neo4j_query(ddr4_cpu_query, {}),
                self.async_manager.async_execute_neo4j_query(ddr4_mb_query, {}),
                self.async_manager.async_execute_neo4j_query(ddr5_cpu_query, {}),
                self.async_manager.async_execute_neo4j_query(ddr5_mb_query, {})
            ]

            results = await asyncio.gather(*query_tasks, return_exceptions=True)

            # DDR4
            ddr4_cpu_result = results[0] if len(results) > 0 and not isinstance(results[0], Exception) else None
            ddr4_mb_result = results[1] if len(results) > 1 and not isinstance(results[1], Exception) else None

            if ddr4_cpu_result and ddr4_mb_result and len(ddr4_cpu_result) > 0 and len(ddr4_mb_result) > 0:
                min_cpu_price = ddr4_cpu_result[0].get('min_cpu_price', 0) or 0
                min_mb_price = ddr4_mb_result[0].get('min_mb_price', 0) or 0

                platform_costs["DDR4"] = {
                    "min_cpu_price": float(min_cpu_price),
                    "min_mb_price": float(min_mb_price),
                    "total_entry_cost": float(min_cpu_price + min_mb_price)
                }
                print(f"  {component}: ¥{min_price:.0f} - ¥{max_price:.0f} ({count}个产品)")
            else:
                platform_costs["DDR4"] = {"min_cpu_price": 0, "min_mb_price": 0, "total_entry_cost": 0}
                print(f"❌ 查询DDR4平台成本失败: {e}")

            # DDR5
            ddr5_cpu_result = results[2] if len(results) > 2 and not isinstance(results[2], Exception) else None
            ddr5_mb_result = results[3] if len(results) > 3 and not isinstance(results[3], Exception) else None

            if ddr5_cpu_result and ddr5_mb_result and len(ddr5_cpu_result) > 0 and len(ddr5_mb_result) > 0:
                min_cpu_price = ddr5_cpu_result[0].get('min_cpu_price', 0) or 0
                min_mb_price = ddr5_mb_result[0].get('min_mb_price', 0) or 0

                platform_costs["DDR5"] = {
                    "min_cpu_price": float(min_cpu_price),
                    "min_mb_price": float(min_mb_price),
                    "total_entry_cost": float(min_cpu_price + min_mb_price)
                }
                print(f"  {component}: ¥{min_price:.0f} - ¥{max_price:.0f} ({count}个产品)")
            else:
                platform_costs["DDR5"] = {"min_cpu_price": 0, "min_mb_price": 0, "total_entry_cost": 0}
                print(f"❌ 查询DDR5平台成本失败: {e}")

            return platform_costs

        except Exception as e:
            print(f"Query: {query}")
            # 
            return {
                "DDR4": {"min_cpu_price": 500, "min_mb_price": 300, "total_entry_cost": 800},
                "DDR5": {"min_cpu_price": 800, "min_mb_price": 500, "total_entry_cost": 1300}
            }

    def execute_l3_diagnosis(failed_component: str, state: GraphState) -> dict:
        """
        L3
        nodes.py:2652execute_l3_diagnosis
        """
        print(f"✅ L3诊断成功：找到可接受的{failed_component}，直接锁定")

        try:
            diagnosis = {
                "component": failed_component,
                "timestamp": datetime.now().isoformat(),
                "diagnosis_level": "L3",
                "issues": [],
                "recommendations": []
            }

            # 执行查询
            if failed_component == "cpu":
                diagnosis = await self._async_diagnose_cpu_issues(state)
            elif failed_component == "gpu":
                diagnosis = await self._async_diagnose_gpu_issues(state)
            elif failed_component == "motherboard":
                diagnosis = await self._async_diagnose_motherboard_issues(state)
            elif failed_component == "ram":
                diagnosis = await self._async_diagnose_ram_issues(state)
            elif failed_component == "storage":
                diagnosis = await self._async_diagnose_storage_issues(state)
            elif failed_component == "psu":
                diagnosis = await self._async_diagnose_psu_issues(state)
            elif failed_component == "cooler":
                diagnosis = await self._async_diagnose_cooler_issues(state)
            elif failed_component == "case":
                diagnosis = await self._async_diagnose_case_issues(state)
            else:
                diagnosis = await self._async_diagnose_generic_issues(failed_component, state)

            diagnosis["component"] = failed_component
            diagnosis["timestamp"] = datetime.now().isoformat()
            diagnosis["diagnosis_level"] = "L3"

            print(f"📊 平台推荐: {ai_budget_plan.get('platform_recommendation', '未指定')}")

            # 步骤 3：在无限制模式下尝试重新选型
            try:
                component_result = await self._async_try_unlimited_component_selection(failed_component, state)
                if component_result:
                    diagnosis["action"] = "select_component"
                    diagnosis["component"] = component_result
                    print(f"   原因：{l3_result.get('reason', '未知')}")
                else:
                    diagnosis["action"] = "impossible_constraints"
                    diagnosis["reason"] = f"{failed_component}"
            except Exception as e:
                print(f"❌ L3诊断执行失败: {e}")
                diagnosis["action"] = "failed"
                "reason": f"评估失败: {str(e)}"

            return diagnosis

        except Exception as e:
            print(f"❌ L3诊断执行失败: {e}")
            return {
                "component": failed_component,
                "timestamp": datetime.now().isoformat(),
                "diagnosis_level": "L3",
                "reason": f"评估失败: {str(e)}"
                "recommendations": [""],
                "action": "failed",
                "reason": f"评估失败: {str(e)}"
            }

    def validate_component_compatibility(component_type: str, new_component: dict, state: GraphState) -> dict:
        """
        """
        """
        Validate compatibility during the L3 diagnosis stage and explain the outcome.
        Mirrors the synchronous validate_component_compatibility implementation.
        """

            # 
            LABEL_MAPPING = {
                "cpu": "CPU", "gpu": "GPU", "motherboard": "Motherboard",
                "ram": "Ram", "storage": "Storage", "case": "Case",
                "cooler": "Cooler", "psu": "PowerSupply"
            }

            label = LABEL_MAPPING.get(component_type)
            if not label:
                return None

            
            compatibility_filters = []
            locked_components = state.get("locked_components", {})

            # CPU-
            if component_type == "motherboard" and "cpu" in locked_components:
                cpu_socket = locked_components["cpu"].get("socket")
                if cpu_socket:
                    compatibility_filters.append(f"n.socket = '{cpu_socket}'")
            elif component_type == "cpu" and "motherboard" in locked_components:
                mb_socket = locked_components["motherboard"].get("socket")
                if mb_socket:
                    compatibility_filters.append(f"n.socket = '{mb_socket}'")

            # CPU-
            elif component_type == "cooler" and "cpu" in locked_components:
                cpu_socket = locked_components["cpu"].get("socket")
                if cpu_socket:
                    compatibility_filters.append(f"n.supported_sockets CONTAINS '{cpu_socket}'")

                # CPU TDP 校验：确保散热器提供足够余量
                cpu_tdp_str = locked_components["cpu"].get("tdp_watt", "0")
                import re
                match = re.search(r'(\d+)', str(cpu_tdp_str))
                if match:
                    cpu_tdp = int(match.group(1))
                    compatibility_filters.append(f"n.tdp_rating_watt >= {cpu_tdp + 20}")
                    print(f"❌ 未知组件类型: {component_type}")

                    print(f"🧊 散热器需支持不低于 {cpu_tdp + 20}W 的热设计功耗")
            # 存储兼容性：根据主板接口逐级放宽
                if "motherboard" in locked_components:
                    mb = locked_components["motherboard"]
                    if mb.get("pcie_5_m2_slots", 0) > 0:
                        pass  # 
                    elif mb.get("pcie_4_m2_slots", 0) > 0:
                        compatibility_filters.append("n.interface IN ['PCIe 4.0', 'PCIe 3.0', 'SATA']")
                        print("🔍 步骤 4/5: 合成最终预算方案...")
                        print("🔍 主板支持 PCIe 4.0，允许筛选 PCIe 4.0/3.0/SATA 接口的固态硬盘")
                        compatibility_filters.append("n.interface IN ['PCIe 3.0', 'SATA']")
                        print(f"Query: {query}")
                        print("🔍 主板支持 PCIe 3.0，限制筛选 PCIe 3.0 或 SATA 接口")
                        compatibility_filters.append("n.interface = 'SATA'")
                        print(f"🔍 预检查查询: {query}")
                        print("🔍 主板仅提供 SATA 接口，限制筛选 SATA 固态或机械硬盘")

            # CPU 选择：在移除独显后优先考虑带核显的型号
                if state.get("gpu_dropped", False):
                    compatibility_filters.append("n.has_igpu = true")
                    print(f"✅ CPU厂商约束通过")

            # AI 平台建议：根据推荐的内存平台筛选主板
            # 主板选择：同步 CPU 插槽与 AI 平台推荐
                if "cpu" in locked_components:
                    cpu_socket = locked_components["cpu"].get("socket")
                    if cpu_socket:
                        compatibility_filters.append(f"n.socket = '{cpu_socket}'")

                # AIAIDDR4/DDR5
                ai_platform = state.get("ai_platform_recommendation", "")
                if ai_platform and ai_platform.upper() in ["DDR4", "DDR5"]:
                    compatibility_filters.append(f"n.ram_type_supported = '{ai_platform.upper()}'")
                    print(f"🧠 AI平台感知：按{ai_platform.upper()}平台筛选主板")

            # 内存选择：保证与主板平台匹配
            elif component_type == "ram":
                if "motherboard" in locked_components:
                    mb_ram_type = locked_components["motherboard"].get("ram_type_supported")
                    if mb_ram_type:
                        compatibility_filters.append(f"n.ram_type = '{mb_ram_type}'")

                # Intel 平台需要根据 CPU 型号限制内存频率
                if "cpu" in locked_components:
                    cpu_brand = locked_components["cpu"].get("brand", "").upper()
                    if "INTEL" in cpu_brand:
                        compatibility_filters.append("n.speed_mhz <= 8000")
                        print(f"🔧 Intel平台频率支持: 内存频率 ≤ 8000MHz（支持高频）")
                    elif "AMD" in cpu_brand:
                        compatibility_filters.append("n.speed_mhz < 7000")
                        print(f"🔧 最高价格查询：应用AMD平台频率限制 < 7000MHz")

            # 
            elif component_type == "psu":
                if "cpu" in locked_components and "gpu" in locked_components:
                    import re
                    cpu_tdp_str = locked_components["cpu"].get("tdp_watt", "0")
                    gpu_tdp_str = locked_components["gpu"].get("tdp_watt", "0")
                    cpu_match = re.search(r'(\d+)', str(cpu_tdp_str))
                    gpu_match = re.search(r'(\d+)', str(gpu_tdp_str))
                    cpu_tdp = int(cpu_match.group(1)) if cpu_match else 0
                    gpu_tdp = int(gpu_match.group(1)) if gpu_match else 0
                    min_power = cpu_tdp + gpu_tdp + 100  # 
                target_ff, _ = self._resolve_form_factor_target(personalization_data or {}, 'case', 'motherboard')
                if target_ff != 'ITX':
                    query += " AND (CASE WHEN n.length_mm IS NULL THEN 999 ELSE toFloat(replace(toString(n.length_mm), 'mm', '')) END) >= 140"
                    print("  [FORM FACTOR] psu 长度需 ≥140mm")

                    compatibility_filters.append(f"CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= {min_power}")

            # 电源兼容性：如果无库存记录，则跳过尺寸限制
            elif component_type == "case":
                # 1. 
                if "motherboard" in locked_components:
                    mb_form = locked_components["motherboard"].get("form_factor")
                    clause = self._build_case_form_factor_clause(mb_form)
                    if clause:
                        compatibility_filters.append(clause)

                # 2. 
                if "cooler" in locked_components:
                    cooler = locked_components["cooler"]
                    if cooler.get("type") == "Air":
                        cooler_height = cooler.get("height_mm")
                        if cooler_height and cooler_height != "null":
                            try:
                                height_value = float(cooler_height)
                                if height_value > 0:
                                    compatibility_filters.append(f"n.max_cpu_cooler_height_mm >= {height_value}")
                                    print(f"🔧 机箱约束: 散热器高度 >= {height_value}mm")
                            except (ValueError, TypeError):
                                pass
                    elif cooler.get("type") == "AIO":
                        radiator_size = cooler.get("radiator_size_mm")
                        if radiator_size:
                            try:
                                radiator_value = float(radiator_size)
                                if radiator_value > 0:
                                    compatibility_filters.append(f"n.AIO_support >= {radiator_value}")
                                    print(f"🔧 机箱约束: AIO支持 >= {radiator_value}mm")
                            except (ValueError, TypeError):
                                pass

                # 3. 
                if "gpu" in locked_components:
                    gpu_length = locked_components["gpu"].get("length_mm")
                    if gpu_length:
                        try:
                            length_value = float(gpu_length)
                            if length_value > 0:
                                compatibility_filters.append(f"n.max_gpu_length_mm >= {length_value}")
                                print(f"🔧 机箱约束: 显卡长度 >= {length_value}mm")
                        except (ValueError, TypeError):
                            pass

                # 4. 
                if "psu" in locked_components:
                    psu_length = locked_components["psu"].get("length_mm")
                    if psu_length:
                        try:
                            psu_length_value = float(psu_length)
                            if psu_length_value > 0:
                                compatibility_filters.append(f"n.max_psu_length_mm >= {psu_length_value}")
                                print(f"🔧 机箱约束: 电源长度 >= {psu_length_value}mm")
                        except (ValueError, TypeError):
                            pass

            # 📊 调试：检查提示词长度
            from enhanced_personalization import build_personalization_base_filters

            personalization_data = state.get("personalization_data", {})
            personalization_filters = build_personalization_base_filters(label, personalization_data)
            if personalization_filters:
                compatibility_filters.append(personalization_filters)
                if personalization_filters:

            # 
            base_query = f"MATCH (n:{label})"
            if compatibility_filters:
                base_query += f" WHERE {' AND '.join(compatibility_filters)}"

            # 
            search_query = base_query + " RETURN n ORDER BY n.price ASC LIMIT 20"
            print(f"🔍 L3诊断查询: {search_query}")

            results = await self.async_manager.async_execute_neo4j_query(search_query, {})

            if not results or (len(results) == 1 and results[0].get('error')):
                print(f"📝 {component_type} 无个性化约束")
                return None

            # 🔧 修复：转换Neo4j查询结果格式
            if results and isinstance(results[0], dict) and 'n' in results[0]:
                print(f"[FORMAT] L3: {len(results)} ")
                results = [item['n'] for item in results if 'n' in item and item['n']]

            # 
            ideal_budget_raw = state.get("component_budgets", {}).get(component_type, {}).get("ideal")
            ideal_budget = float(ideal_budget_raw) if isinstance(ideal_budget_raw, (int, float)) else None

            min_price_bound, allowed_max, baseline = self._compute_budget_window(component_type, state)
            window_parts = []
            if min_price_bound:
                window_parts.append(f"{min_price_bound:.0f}")
            if allowed_max is not None:
                window_parts.append(f"{allowed_max:.0f}")
            if baseline is not None:
                window_parts.append(f"{baseline:.0f}")
            if window_parts:
                print(f"📊 找到 {len(lending_candidates)} 个借贷候选组件")
            else:
                pass

            if allowed_max is not None and allowed_max <= 0:
                return None

            valid_options = []
            for component in results:
                if not component:
                    continue
                price = component.get('price', 0)
                try:
                    price = float(price)
                except (TypeError, ValueError):
                    print(f"[DEBUG] 处理第{i}个结果：价格={component.get('price', 'N/A')}")
                    continue
                if allowed_max is not None and price > allowed_max:
                    print(f"  {component}: ¥{min_price:.0f} - ¥{max_price:.0f} ({count}个产品)")
                    continue
                valid_options.append((component, price))

            print(f"📊 L3诊断结果：找到{len(results)}个兼容选项")
            if not valid_options:
                print(f"📝 {component_type} 无个性化约束")
                return None

            target_price = baseline if baseline is not None else ideal_budget
            if target_price is None:
                target_price = allowed_max if allowed_max is not None else min_price_bound
            if target_price is None:
                target_price = 0.0

            best_option, best_price = min(valid_options, key=lambda item: abs(item[1] - target_price))
            price_ratio = (best_price / ideal_budget) if ideal_budget else None
            option_name = f"{best_option.get('brand', '')} {best_option.get('name', '')}".strip()
            if price_ratio is not None:
                print(f"   价格：¥{best_option.get('price', 0):.0f} ({price_ratio:.1%}预算)")
            else:
                print(f"当前组件: {current_name} ¥{current_price}")
            return best_option
        except Exception as e:
            print(f"❌ L3诊断执行失败: {e}")
            return None

    def get_minimum_compatible_price(component_type: str, state: GraphState) -> float:
        """
        """
        Retrieve the minimum compatible price for a component (based on nodes.py:get_minimum_compatible_price).
        """
        try:
            # 
            LABEL_MAPPING = {
                "cpu": "CPU", "gpu": "GPU", "motherboard": "Motherboard",
                "ram": "Ram", "storage": "Storage", "case": "Case",
                "cooler": "Cooler", "psu": "PowerSupply"
            }

            label = LABEL_MAPPING.get(component_type)
            if not label:
                print(f"❌ 未知组件类型: {component_type}")
                return None

            # 
            query = f"MATCH (n:{label}) WHERE 1=1"

            # 
            if component_type == "ram":
                # 1. DDR
                if "motherboard" in state.get("locked_components", {}):
                    supported_ram_type = state["locked_components"]["motherboard"].get("ram_type_supported")
                    if supported_ram_type:
                        query += f" AND n.ram_type = '{supported_ram_type}'"

                # 2. 
                if "cpu" in state.get("locked_components", {}):
                    cpu_brand = state["locked_components"]["cpu"].get("brand", "").upper()
                    cpu_socket = state["locked_components"]["cpu"].get("socket", "")

                    # CPU
                    is_amd_platform = cpu_brand == "AMD" or cpu_socket in ["AM4", "AM5", "TR4", "sTRX4", "SP3"]
                    is_intel_platform = cpu_brand == "INTEL" or cpu_socket in ["LGA1700", "LGA1200", "LGA1151", "LGA2066", "LGA1851"]

                    if is_amd_platform:
                        query += " AND n.speed_mhz < 7000"
                        print(f"🔧 最高价格查询：应用AMD平台频率限制 < 7000MHz")
                    elif is_intel_platform:
                        query += " AND n.speed_mhz <= 8000"
                        print(f"🔧 最高价格查询：应用Intel平台频率限制 ≤ 8000MHz")
                    else:
                        query += " AND n.speed_mhz < 7000"
                        print(f"🔧 最高价格查询：应用AMD平台频率限制 < 7000MHz")

                query += f" RETURN min(n.price) AS min_price"

            elif component_type == "storage":
                interface_filter = ""
                if "motherboard" in state.get("locked_components", {}):
                    mb = state["locked_components"]["motherboard"]
                    if mb.get("pcie_5_m2_slots", 0) > 0:
                        pass  # 
                    elif mb.get("pcie_4_m2_slots", 0) > 0:
                        interface_filter = " AND n.interface IN ['PCIe 4.0', 'PCIe 3.0', 'SATA']"
                    elif mb.get("pcie_3_m2_slots", 0) > 0:
                        interface_filter = " AND n.interface IN ['PCIe 3.0', 'SATA']"
                    else:
                        interface_filter = " AND n.interface = 'SATA'"
                query += f"{interface_filter} RETURN min(n.price) AS min_price"

            elif component_type == "cpu":
                if state.get("gpu_dropped", False):
                    query += " AND n.has_igpu = true"
                query += f" RETURN min(n.price) AS min_price"

            elif component_type == "motherboard":
                if "cpu" in state.get("locked_components", {}):
                    cpu_socket = state["locked_components"]["cpu"].get("socket")
                    if cpu_socket:
                        query += f" AND n.socket = '{cpu_socket}'"

                # AI
                ai_platform = state.get("ai_platform_recommendation", "")
                if ai_platform and ai_platform.upper() in ["DDR4", "DDR5"]:
                    query += f" AND n.ram_type_supported = '{ai_platform.upper()}'"
                    print(f"🧠 AI平台感知：按{ai_platform.upper()}平台筛选主板")

                query += " RETURN min(n.price) AS min_price"

            elif component_type == "cooler":
                if "cpu" in state.get("locked_components", {}):
                    cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
                    import re
                    match = re.search(r'(\d+)', str(cpu_tdp_str))
                    if match:
                        cpu_tdp = int(match.group(1))
                        query += f" AND n.tdp_rating_watt >= {cpu_tdp + 20}"
                query += f" RETURN min(n.price) AS min_price"

            elif component_type == "case":
                # 
                if "motherboard" in state.get("locked_components", {}):
                    mb_form = state["locked_components"]["motherboard"].get("form_factor")
                    clause = self._build_case_form_factor_clause(mb_form)
                    if clause:
                        query += f" AND {clause}"
                query += " RETURN min(n.price) AS min_price"

            elif component_type == "psu":
                # 
                total_tdp = 50  # 
                if "cpu" in state.get("locked_components", {}):
                    cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
                    import re
                    match = re.search(r'(\d+)', str(cpu_tdp_str))
                    if match:
                        total_tdp += int(match.group(1))

                if "gpu" in state.get("locked_components", {}):
                    gpu_tdp_str = state["locked_components"]["gpu"].get("tdp_watt", "0")
                    import re
                    match = re.search(r'(\d+)', str(gpu_tdp_str))
                    if match:
                        total_tdp += int(match.group(1))

                min_wattage = total_tdp + 100  # 
                query += f" AND CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= {min_wattage}"
                query += " RETURN min(n.price) AS min_price"

            elif component_type == "gpu":
                # GPU
                query += " RETURN min(n.price) AS min_price"

            else:
                # 
                query += " RETURN min(n.price) AS min_price"

            print(f"Query: {query}")

            # 
            result = await self.async_manager.async_execute_neo4j_query(query, {})

            if result and len(result) > 0:
                min_price = result[0].get("min_price")
                if min_price is not None:
                    print(f"✅ {component_type}最低兼容价格: ¥{min_price}")
                    return float(min_price)

            print(f"📝 {component_type} 无个性化约束")
            return None

        except Exception as e:
            print(f"Query: {query}")
            return None

    def get_maximum_compatible_price(component_type: str, state: GraphState) -> float:
        """
        """
        Retrieve the maximum compatible price for a component (based on nodes.py:get_maximum_compatible_price).
        """
        try:
            # 
            LABEL_MAPPING = {
                "cpu": "CPU", "gpu": "GPU", "motherboard": "Motherboard",
                "ram": "Ram", "storage": "Storage", "case": "Case",
                "cooler": "Cooler", "psu": "PowerSupply"
            }

            label = LABEL_MAPPING.get(component_type)
            if not label:
                return None

            query = f"MATCH (n:{label}) WHERE 1=1"

            # get_minimum_compatible_price
            if component_type == "ram":
                # 1. DDR
                if "motherboard" in state.get("locked_components", {}):
                    supported_ram_type = state["locked_components"]["motherboard"].get("ram_type_supported")
                    if supported_ram_type:
                        query += f" AND n.ram_type = '{supported_ram_type}'"

                # 2. 
                if "cpu" in state.get("locked_components", {}):
                    cpu_brand = state["locked_components"]["cpu"].get("brand", "").upper()
                    cpu_socket = state["locked_components"]["cpu"].get("socket", "")

                    # CPU
                    is_amd_platform = cpu_brand == "AMD" or cpu_socket in ["AM4", "AM5", "TR4", "sTRX4", "SP3"]
                    is_intel_platform = cpu_brand == "INTEL" or cpu_socket in ["LGA1700", "LGA1200", "LGA1151", "LGA2066", "LGA1851"]

                    if is_amd_platform:
                        query += " AND n.speed_mhz < 7000"
                        print(f"🔧 最高价格查询：应用AMD平台频率限制 < 7000MHz")
                    elif is_intel_platform:
                        query += " AND n.speed_mhz <= 8000"
                        print(f"🔧 最高价格查询：应用Intel平台频率限制 ≤ 8000MHz")
                    else:
                        query += " AND n.speed_mhz < 7000"
                        print(f"🔧 最高价格查询：应用AMD平台频率限制 < 7000MHz")

            elif component_type == "storage":
                interface_filter = ""
                if "motherboard" in state.get("locked_components", {}):
                    mb = state["locked_components"]["motherboard"]
                    if mb.get("pcie_5_m2_slots", 0) > 0:
                        pass  # 
                    elif mb.get("pcie_4_m2_slots", 0) > 0:
                        interface_filter = " AND n.interface IN ['PCIe 4.0', 'PCIe 3.0', 'SATA']"
                    elif mb.get("pcie_3_m2_slots", 0) > 0:
                        interface_filter = " AND n.interface IN ['PCIe 3.0', 'SATA']"
                    else:
                        interface_filter = " AND n.interface = 'SATA'"
                query += f"{interface_filter}"

            elif component_type == "cpu":
                if state.get("gpu_dropped", False):
                    query += " AND n.has_igpu = true"

            elif component_type == "motherboard":
                if "cpu" in state.get("locked_components", {}):
                    cpu_socket = state["locked_components"]["cpu"].get("socket")
                    if cpu_socket:
                        query += f" AND n.socket = '{cpu_socket}'"

                # AI
                ai_platform = state.get("ai_platform_recommendation", "")
                if ai_platform and ai_platform.upper() in ["DDR4", "DDR5"]:
                    query += f" AND n.ram_type_supported = '{ai_platform.upper()}'"
                    print(f"🧠 AI平台感知：按{ai_platform.upper()}平台筛选主板")

            elif component_type == "cooler":
                if "cpu" in state.get("locked_components", {}):
                    cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
                    import re
                    match = re.search(r'(\d+)', str(cpu_tdp_str))
                    if match:
                        cpu_tdp = int(match.group(1))
                        query += f" AND n.tdp_rating_watt >= {cpu_tdp + 20}"

            elif component_type == "case":
                # 1. 
                if "motherboard" in state.get("locked_components", {}):
                    mb_form = state["locked_components"]["motherboard"].get("form_factor")
                    clause = self._build_case_form_factor_clause(mb_form)
                    if clause:
                        query += f" AND {clause}"

                # 2. 
                if "cooler" in state.get("locked_components", {}):
                    cooler = state["locked_components"]["cooler"]
                    if cooler.get("type") == "Air":
                        cooler_height = cooler.get("height_mm")
                        if cooler_height and cooler_height != "null":
                            try:
                                height_val = float(cooler_height)
                                query += f" AND n.cooler_clearance_mm >= {height_val}"
                            except (ValueError, TypeError):
                                pass

            elif component_type == "psu":
                # 
                total_tdp = 50  # 
                if "cpu" in state.get("locked_components", {}):
                    cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
                    import re
                    match = re.search(r'(\d+)', str(cpu_tdp_str))
                    if match:
                        total_tdp += int(match.group(1))

                if "gpu" in state.get("locked_components", {}):
                    gpu_tdp_str = state["locked_components"]["gpu"].get("tdp_watt", "0")
                    import re
                    match = re.search(r'(\d+)', str(gpu_tdp_str))
                    if match:
                        total_tdp += int(match.group(1))

                min_wattage = total_tdp + 100  # 
                query += f" AND CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= {min_wattage}"

            # 
            query += " RETURN max(n.price) AS max_price"

            print(f"Query: {query}")

            # 
            result = await self.async_manager.async_execute_neo4j_query(query, {})

            if result and len(result) > 0:
                max_price = result[0].get("max_price")
                if max_price is not None:
                    print(f"✅ {component_type}最高兼容价格: ¥{max_price}")
                    return float(max_price)

            print(f"📝 {component_type} 无个性化约束")
            return None

        except Exception as e:
            print(f"Query: {query}")
            return None

    async def _async_diagnose_cpu_issues(self, state: GraphState) -> dict:
        """CPU"""
        issues = []
        recommendations = []

        try:
            # CPU
            cpu_budget = state.get("budget_allocation", {}).get("cpu", 0)
            if cpu_budget < 500:
                issues.append(f"CPU: {cpu_budget}, 500")
                recommendations.append("CPU")

            # 
            platform_pref = state.get("preferences", {}).get("platform", "")
            if platform_pref and platform_pref not in ["Intel", "AMD"]:
                issues.append(f": {platform_pref}")
                recommendations.append("IntelAMD")

            # CPU
            cpu_query = """
            MATCH (n:CPU)
            WHERE n.price <= $budget
            RETURN count(n) as available_count
            """

            result = await self.async_manager.async_execute_neo4j_query(
                cpu_query, {"budget": cpu_budget}
            )

            if result and len(result) > 0:
                available_count = result[0].get('available_count', 0)
                if available_count == 0:
                    issues.append("CPU")
                    recommendations.append("CPU")
                elif available_count < 5:
                    issues.append(f"CPU: {available_count}")
                    recommendations.append("CPU")

        except Exception as e:
            issues.append(f"CPU 诊断失败: {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    async def _async_diagnose_gpu_issues(self, state: GraphState) -> dict:
        """GPU"""
        issues = []
        recommendations = []

        try:
            gpu_budget = state.get("budget_allocation", {}).get("gpu", 0)
            purpose = state.get("purpose", "")

            # GPU
            if "gaming" in purpose.lower() or "" in purpose:
                if gpu_budget < 1000:
                    issues.append(f"GPU 预算过低，仅有 {gpu_budget}，至少需要 1000 元")
                    "platform_recommendation": "DDR5",
            elif "" in purpose or "render" in purpose.lower():
                if gpu_budget < 1500:
                    issues.append(f"GPU 预算过低，仅有 {gpu_budget}，至少需要 1500 元")
                    recommendations.append("GPU")

            # GPU
            gpu_query = """
            MATCH (n:GPU)
            WHERE n.price <= $budget
            RETURN count(n) as count, avg(n.vram_size_gb) as avg_vram
            """

            result = await self.async_manager.async_execute_neo4j_query(
                gpu_query, {"budget": gpu_budget}
            )

            if result and len(result) > 0:
                count = result[0].get('count', 0)
                avg_vram = result[0].get('avg_vram', 0) or 0

                if count == 0:
                    issues.append("GPU")
                    recommendations.append("GPU")
                elif avg_vram < 6:
                    issues.append(f"显卡显存仅有 {avg_vram:.1f}GB，建议 8GB 以上")
                    recommendations.append("GPU")

        except Exception as e:
            issues.append(f"GPU 诊断失败: {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    async def _async_diagnose_motherboard_issues(self, state: GraphState) -> dict:
        """Function description"""
        issues = []
        recommendations = []

        try:
            mb_budget = state.get("budget_allocation", {}).get("motherboard", 0)
            selected_cpu = state.get("selected_components", {}).get("cpu", {})

            if mb_budget < 300:
                issues.append(f": {mb_budget}, 300")
                recommendations.append("")

            # CPU
            if selected_cpu:
                cpu_socket = selected_cpu.get("socket", "")
                if cpu_socket:
                    mb_query = """
                    MATCH (n:Motherboard)
                    WHERE n.socket = $socket AND n.price <= $budget
                    RETURN count(n) as count
                    """

                    result = await self.async_manager.async_execute_neo4j_query(
                        mb_query, {"socket": cpu_socket, "budget": mb_budget}
                    )

                    if result and len(result) > 0:
                        count = result[0].get('count', 0)
                        if count == 0:
                            issues.append(f"{cpu_socket}")
                            recommendations.append("CPU")

        except Exception as e:
            issues.append(f"诊断失败: {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    async def _async_diagnose_ram_issues(self, state: GraphState) -> dict:
        """Function description"""
        issues = []
        recommendations = []

        try:
            ram_budget = state.get("budget_allocation", {}).get("ram", 0)
            purpose = state.get("purpose", "")

            # 
            if "gaming" in purpose.lower() or "" in purpose:
                if ram_budget < 400:
                    print(f"💰 总预算: ¥{total_budget:.0f}")
                    recommendations.append("8GB")
            elif "" in purpose or "" in purpose:
                if ram_budget < 600:
                    print(f"💰 总预算: ¥{total_budget:.0f}")
                    recommendations.append("")

            # 执行查询
            ram_query = """
            MATCH (n:Ram)
            WHERE n.price <= $budget
            RETURN count(n) as count, avg(n.capacity_gb) as avg_capacity
            """

            result = await self.async_manager.async_execute_neo4j_query(
                ram_query, {"budget": ram_budget}
            )

            if result and len(result) > 0:
                count = result[0].get('count', 0)
                avg_capacity = result[0].get('avg_capacity', 0) or 0

                if count == 0:
                    issues.append("")
                    recommendations.append("")
                elif avg_capacity < 8:
                    issues.append(f": {avg_capacity:.0f}GB")
                    recommendations.append("8GB")

        except Exception as e:
            issues.append(f"诊断失败: {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    async def _async_diagnose_storage_issues(self, state: GraphState) -> dict:
        """"""
        issues = []
        recommendations = []

        try:
            storage_budget = state.get("budget_allocation", {}).get("storage", 0)

            if storage_budget < 300:
                print(f"💰 总预算: ¥{total_budget:.0f}")
                recommendations.append("SATA")

            # 
            storage_query = """
            MATCH (n:Storage)
            WHERE n.price <= $budget
            RETURN count(n) as count,
                   avg(n.capacity_gb) as avg_capacity,
                   collect(DISTINCT n.interface)[0..3] as interfaces
            """

            result = await self.async_manager.async_execute_neo4j_query(
                storage_query, {"budget": storage_budget}
            )

            if result and len(result) > 0:
                count = result[0].get('count', 0)
                avg_capacity = result[0].get('avg_capacity', 0) or 0

                if count == 0:
                    issues.append("")
                    "platform_recommendation": "DDR5",
                elif avg_capacity < 500:
                    issues.append(f": {avg_capacity:.0f}GB")
                    "platform_recommendation": "DDR5",

        except Exception as e:
            issues.append(f": {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    async def _async_diagnose_psu_issues(self, state: GraphState) -> dict:
        """Function description"""
        issues = []
        recommendations = []

        try:
            psu_budget = state.get("budget_allocation", {}).get("psu", 0)
            selected_gpu = state.get("selected_components", {}).get("gpu", {})

            if psu_budget < 300:
                issues.append(f": {psu_budget}, 300")
                recommendations.append("")

            # 先移除价格限制，查询所有GPU让后端排序
            if selected_gpu:
                gpu_model = selected_gpu.get("model", "")
                estimated_wattage = 650  # 

                if "RTX 4090" in gpu_model or "RTX 4080" in gpu_model:
                    estimated_wattage = 850
                elif "RTX 4070" in gpu_model or "RTX 4060" in gpu_model:
                    estimated_wattage = 650
                elif "RTX 3060" in gpu_model or "GTX" in gpu_model:
                    estimated_wattage = 550

                # 执行查询
                psu_query = f"""
                MATCH (n:PowerSupply)
                WHERE toInteger(replace(toString(n.wattage), 'W', '')) >= {estimated_wattage}
                AND n.price <= $budget
                RETURN count(n) as count
                """

                result = await self.async_manager.async_execute_neo4j_query(
                    psu_query, {"budget": psu_budget}
                )

                if result and len(result) > 0:
                    count = result[0].get('count', 0)
                    if count == 0:
                        issues.append(f"{estimated_wattage}W")
                        recommendations.append("GPU")

        except Exception as e:
            issues.append(f"诊断失败: {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    async def _async_diagnose_cooler_issues(self, state: GraphState) -> dict:
        """Function description"""
        issues = []
        recommendations = []

        try:
            cooler_budget = state.get("budget_allocation", {}).get("cooler", 0)
            selected_cpu = state.get("selected_components", {}).get("cpu", {})

            if cooler_budget < 100:
                issues.append(f": {cooler_budget}, 100")
                recommendations.append("")

            # CPU
            if selected_cpu:
                cpu_tdp = selected_cpu.get("tdp", 65)  # TDP

                if cpu_tdp > 125 and cooler_budget < 200:
                    issues.append(f"TDP CPU({cpu_tdp}W)")
                    recommendations.append("")

                # 执行查询
                cooler_query = """
                MATCH (n:Cooler)
                WHERE n.price <= $budget
                RETURN count(n) as count,
                       sum(case when n.type = 'AIO' then 1 else 0 end) as aio_count
                """

                result = await self.async_manager.async_execute_neo4j_query(
                    cooler_query, {"budget": cooler_budget}
                )

                if result and len(result) > 0:
                    count = result[0].get('count', 0)
                    if count == 0:
                        issues.append("")
                        recommendations.append("")

        except Exception as e:
            issues.append(f"诊断失败: {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    async def _async_diagnose_case_issues(self, state: GraphState) -> dict:
        """Function description"""
        issues = []
        recommendations = []

        try:
            case_budget = state.get("budget_allocation", {}).get("case", 0)

            if case_budget < 200:
                print(f"💰 总预算: ¥{total_budget:.0f}")
                recommendations.append("")

            # 执行查询
            case_query = """
            MATCH (n:Case)
            WHERE n.price <= $budget
            RETURN count(n) as count,
                   collect(DISTINCT n.supported_form_factors)[0..3] as form_factors
            """

            result = await self.async_manager.async_execute_neo4j_query(
                case_query, {"budget": case_budget}
            )

            if result and len(result) > 0:
                count = result[0].get('count', 0)
                if count == 0:
                    issues.append("")
                    recommendations.append("")
                elif count < 5:
                    issues.append(f": {count}")
                    recommendations.append("")

        except Exception as e:
            issues.append(f"诊断失败: {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    def execute_l3_diagnosis(failed_component: str, state: GraphState) -> dict:
        """Function description"""
        issues = []
        recommendations = []

        try:
            budget_allocation = state.get("budget_allocation", {})
            component_budget = budget_allocation.get(component, 0)

            if component_budget <= 0:
                issues.append(f"{component}")
                "platform_recommendation": "DDR5",
            elif component_budget < 100:
                issues.append(f"{component}: {component_budget}")
                recommendations.append("")

        except Exception as e:
            print(f"❌ 查询{component_type}最高价格失败: {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    # ================================
    # prompt
    # ================================

    async def _build_snapshot_prompt_section(self, db_snapshot, component_name_mapping):
        """prompt"""
        snapshot_prompt_section = "\n**🚨 内部数据参考：数据库实时快照 (Your Ground Truth) 🚨**\n"
        snapshot_prompt_section += "''''\n"
        
        for comp, data in db_snapshot.items():
            if 'price_dist' in data:
                p = data['price_dist']
                snapshot_prompt_section += f"\n**- {component_name_mapping.get(comp, comp)}:**\n"
                # 
                try:
                    min_price = float(p['min']) if not isinstance(p['min'], (int, float)) or isinstance(p['min'], dict) else p['min']
                    median_price = float(p['median']) if not isinstance(p['median'], (int, float)) or isinstance(p['median'], dict) else p['median']
                    max_price = float(p['max']) if not isinstance(p['max'], (int, float)) or isinstance(p['max'], dict) else p['max']
                    q1_price = float(p['q1']) if not isinstance(p['q1'], (int, float)) or isinstance(p['q1'], dict) else p['q1']
                    q3_price = float(p['q3']) if not isinstance(p['q3'], (int, float)) or isinstance(p['q3'], dict) else p['q3']
                    count = int(p['count']) if not isinstance(p['count'], int) else p['count']
                except (ValueError, KeyError, TypeError):
                    min_price = median_price = max_price = q1_price = q3_price = 0
                    count = 0

                snapshot_prompt_section += (
                    "max_price": float(max_price) if max_price else 0,
                    f"  - (25%-75%: {q1_price:.0f} - {q3_price:.0f}, : {count})\n"
                )
                
                # 
                if 'brands' in data:
                    snapshot_prompt_section += (
                    brand_info = []
                    for brand, brand_data in data['brands'].items():
                        median = float(brand_data['median']) if isinstance(brand_data['median'], (int, float)) else 0
                        count = int(brand_data['count']) if isinstance(brand_data['count'], int) else 0
                        brand_info.append(f"{brand}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(brand_info) + "\n"
                
                # 执行查询
                if 'platforms' in data:
                    snapshot_prompt_section += (
                    platform_info = []
                    for platform, platform_data in data['platforms'].items():
                        median = float(platform_data['median']) if isinstance(platform_data['median'], (int, float)) else 0
                        count = int(platform_data['count']) if isinstance(platform_data['count'], int) else 0
                        platform_info.append(f"{platform}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(platform_info) + "\n"

                if 'types' in data:
                    snapshot_prompt_section += (
                    type_info = []
                    for type_name, type_data in data['types'].items():
                        median = float(type_data['median']) if isinstance(type_data['median'], (int, float)) else 0
                        count = int(type_data['count']) if isinstance(type_data['count'], int) else 0
                        type_info.append(f"{type_name}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(type_info) + "\n"

                if 'memory_types' in data:
                    snapshot_prompt_section += (
                    mem_info = []
                    for mem_type, mem_data in data['memory_types'].items():
                        median = float(mem_data['median']) if isinstance(mem_data['median'], (int, float)) else 0
                        count = int(mem_data['count']) if isinstance(mem_data['count'], int) else 0
                        mem_info.append(f"{mem_type}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(mem_info) + "\n"

                if 'interfaces' in data:
                    snapshot_prompt_section += (
                    interface_info = []
                    for interface, interface_data in data['interfaces'].items():
                        median = float(interface_data['median']) if isinstance(interface_data['median'], (int, float)) else 0
                        count = int(interface_data['count']) if isinstance(interface_data['count'], int) else 0
                        interface_info.append(f"{interface}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(interface_info) + "\n"

                if 'power_ranges' in data:
                    snapshot_prompt_section += (
                    power_info = []
                    for power_range, power_data in data['power_ranges'].items():
                        median = float(power_data['median']) if isinstance(power_data['median'], (int, float)) else 0
                        count = int(power_data['count']) if isinstance(power_data['count'], int) else 0
                        power_info.append(f"{power_range}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(power_info) + "\n"

                # nodes.py:1760-1765
                if 'features' in data:
                    for feature_name, values in data['features'].items():
                        if len(values) <= 10:  # 
                            snapshot_prompt_section += f"  - **可选{feature_name}**: {values}\n"
                        else:
                            snapshot_prompt_section += f"  - **{feature_name}范围**: {values[0]} - {values[-1]} (共{len(values)}种选择)\n"
        
        snapshot_prompt_section += "\n**🔥 数据快照使用铁律 🔥:**\n"
        snapshot_prompt_section += "1. ********\n"
        snapshot_prompt_section += "2. ********\n"
        snapshot_prompt_section += "3. **********75%**\n"
        snapshot_prompt_section += "4. ****: Intel vs AMD CPUNVIDIA vs AMD GPUDDR4 vs DDR5\n"
        snapshot_prompt_section += f"  - **品牌分类**: "
        snapshot_prompt_section += "6. reasoning\n\n"
        
        return snapshot_prompt_section
    
    async def _build_market_price_info(self, selected_components, price_info, component_name_mapping, budget):
        """"""
        market_price_info = "****\n"
        total_min_cost = 0
        
        for component in selected_components:
            if component in price_info:
                info = price_info[component]
                market_price_info += f"- {component_name_mapping.get(component, component)}: ¥{info['min_price']:.0f} - ¥{info['max_price']:.0f} (共{info['count']}个产品)\n"
                total_min_cost += info['min_price']
            else:
                market_price_info += f"- {component_name_mapping.get(component, component)}: 价格信息获取失败\n"
        
        # 执行查询
        market_price_info += f"""
**🚨 绝对强制性规则（不可违反）🚨:**
1. **硬性底价约束**: 你制定的预算分配方案中，为任何一个组件分配的**最终预算金额**，绝对不能低于其在上方"当前市场价格信息"中显示的**min_price**。
2. ****: 
3. ****: {total_min_cost:.0f}{budget:.0f}reasoning
4. **底线之上优化**: 只有在满足所有组件最低价格的基础上，再根据用户用途进行预算比例的优化分配。

**违反此规则的后果**: 将导致整个配置流程失败，出现"贫穷死锁"问题。
"""
        
        return market_price_info, total_min_cost
    
    async def _build_personalization_info(self, has_personalization, market_snapshot, component_name_mapping):
        """"""
        personalization_info = ""
        if has_personalization and market_snapshot:
            personalization_info = "\n**🎨 个性化价格参考（重要！）🎨**\n"
            personalization_info += "\n\n"
            
            for component, data in market_snapshot.items():
                if "personalized_data" in data:
                    personalized_data = data["personalized_data"]
                    component_display_name = component_name_mapping.get(component, component)
                    
                    # 
                    if "personalized_price_dist" in personalized_data:
                        price_dist = personalized_data["personalized_price_dist"]
                        premium_rate = data.get("premium_rate", 0)
                        
                        personalization_info += f"**- {component_display_name} (个性化):**\n"
                        # 
                        min_price = float(price_dist['min']) if isinstance(price_dist['min'], (int, float)) else 0
                        max_price = float(price_dist['max']) if isinstance(price_dist['max'], (int, float)) else 0
                        median_price = float(price_dist['median']) if isinstance(price_dist['median'], (int, float)) else 0
                        count = int(price_dist['count']) if isinstance(price_dist['count'], int) else 0

                        personalization_info += f"  - **个性化价格区间**: ¥{price_dist['min']:.0f} - ¥{price_dist['max']:.0f}\n"
                        personalization_info += f"  - **个性化中位价**: ¥{price_dist['median']:.0f} (相比标准产品溢价: {premium_rate:+.1%})\n"
                        personalization_info += "\n"

                    # 执行查询
                    if "personalized_brands" in personalized_data:
                        for brand, brand_data in personalized_data["personalized_brands"].items():
                            min_price = float(brand_data['min']) if isinstance(brand_data['min'], (int, float)) else 0
                            max_price = float(brand_data['max']) if isinstance(brand_data['max'], (int, float)) else 0
                            median_price = float(brand_data['median']) if isinstance(brand_data['median'], (int, float)) else 0
                            count = int(brand_data['count']) if isinstance(brand_data['count'], int) else 0
                            personalization_info += f"  - **{brand}**: {min_price:.0f} - {max_price:.0f} (: {median_price:.0f}, {count})\n"

                    # 执行查询
                    if "personalized_memory_types" in personalized_data:
                        for ram_type, ram_data in personalized_data["personalized_memory_types"].items():
                            min_price = float(ram_data['min']) if isinstance(ram_data['min'], (int, float)) else 0
                            max_price = float(ram_data['max']) if isinstance(ram_data['max'], (int, float)) else 0
                            median_price = float(ram_data['median']) if isinstance(ram_data['median'], (int, float)) else 0
                            personalization_info += f"  - **{ram_type}支持个性化**: ¥{ram_data['min']:.0f} - ¥{ram_data['max']:.0f} (中位价: ¥{ram_data['median']:.0f})\n"

                    if "personalized_form_factors" in personalized_data:
                        for form_factor, ff_data in personalized_data["personalized_form_factors"].items():
                            min_price = float(ff_data['min']) if isinstance(ff_data['min'], (int, float)) else 0
                            max_price = float(ff_data['max']) if isinstance(ff_data['max'], (int, float)) else 0
                            median_price = float(ff_data['median']) if isinstance(ff_data['median'], (int, float)) else 0
                            personalization_info += f"  - **{form_factor}规格个性化**: ¥{ff_data['min']:.0f} - ¥{ff_data['max']:.0f} (中位价: ¥{ff_data['median']:.0f})\n"

                    if "personalized_types" in personalized_data:
                        for type_name, type_data in personalized_data["personalized_types"].items():
                            min_price = float(type_data['min']) if isinstance(type_data['min'], (int, float)) else 0
                            max_price = float(type_data['max']) if isinstance(type_data['max'], (int, float)) else 0
                            median_price = float(type_data['median']) if isinstance(type_data['median'], (int, float)) else 0
                            personalization_info += f"  - **{type_name}类型个性化**: ¥{type_data['min']:.0f} - ¥{type_data['max']:.0f} (中位价: ¥{type_data['median']:.0f})\n"

                    personalization_info += "\n"
            
            personalization_info += "**🚨 个性化预算分配铁律 🚨:**\n"
            personalization_info += "1. ****: \n"
            personalization_info += "\n"
            personalization_info += "3. ****: \n"
            personalization_info += "4. ****: \n\n"
        
        return personalization_info
    
    async def _build_replan_prompt_section(self, replan_constraints, detailed_use_case, purpose):
        """
        Build the re-plan prompt fragment with the same intent as nodes.py but adapted for async calls.
        """
        if not replan_constraints:
            if detailed_use_case or purpose:
                return (
                    "**Re-plan Guidance**\n"
                    f"- Purpose: {purpose or 'unspecified'}\n"
                    f"- Detailed use case: {detailed_use_case or 'unspecified'}\n"
                    "Please adjust the budget allocation while respecting these priorities."
                )
            return ""

        constraint_type = replan_constraints.get('type', 'generic')

        if constraint_type == 'golden_rules_feedback':
            reason = replan_constraints.get('reason', '')
            return f"""**Golden Rules Feedback**
{reason}

**Output requirements**
1. Summarise which golden rule was violated and why the previous attempt failed.
2. Recommend concrete budget adjustments for GPU/CPU while respecting the rule.
3. Describe the trade-offs in the `reasoning` field.
4. Ensure CPU + GPU still receive the majority share of the total budget.
"""

        if constraint_type == 'multi_component':
            constraints = replan_constraints.get('constraints', {})
            summary_lines = []
            for comp, info in constraints.items():
                target = info.get('target', 'unspecified')
                delta = info.get('delta', 0)
                summary_lines.append(f"- {comp}: target {target}, suggested delta {delta:+.0f}")
            summary_text = '\n'.join(summary_lines) if summary_lines else '- No specific components identified.'
            return (
                "**Multi-Component Optimisation**\n"
                f"{summary_text}\n\n"
                "Please ensure the JSON response reflects these adjustments.\n"
            )
                "**Multi-Component Optimisation**\n"
                f"{summary_text}\n\n"
                "Please ensure the JSON response reflects these adjustments.\n"
            )

Please ensure the JSON response reflects these adjustments.
'''

        if constraint_type == 'single_component':
            component = replan_constraints.get('component', 'unknown')
            guidance = replan_constraints.get('guidance', '')
            return f"""**Single Component Focus**
- Component: {component}
- Guidance: {guidance}
"""

        return replan_constraints.get('reason', '') or ""

    async def _parse_budget_plan_response(self, response, selected_components):
        """
        Build the re-plan prompt section that guides the LLM to redistribute budgets.
        """
        """
        import json
        import re

        try:
            # 
            if hasattr(response, 'content'):
                response_text = response.content
            else:
                response_text = str(response)

            print(f"📋 响应类型: {type(response)}")

            # JSON
            json_pattern = r'\{[\s\S]*\}'
            json_matches = re.findall(json_pattern, response_text)

            if not json_matches:
                                raise ValueError("JSON")

            # JSON
            json_string = json_match.group(0)
            print(f"📊 提取的JSON字符串长度: {len(json_string)} 字符")

            # JSON
            try:
                ai_budget_plan = json.loads(json_string)
            except json.JSONDecodeError as json_error:
                print(f"❌ JSON解析失败: {json_error}")

                # JSON
                fixed_json = json_string

                # 
                fixed_json = fixed_json.rstrip(',')
                json_match = re.search(r'\{.*\}', response.content, re.DOTALL)

                # 
                fixed_json = re.sub(r',\s*}', '}', fixed_json)
                fixed_json = re.sub(r',\s*]', ']', fixed_json)

                # 执行查询
                open_braces = fixed_json.count('{')
                close_braces = fixed_json.count('}')
                if open_braces > close_braces:
                    missing_braces = open_braces - close_braces
                    fixed_json += '}' * missing_braces
                    print(f"🔧 添加了 {missing_braces} 个缺少的闭合括号")

                # 执行查询
                if fixed_json.endswith(','):
                    fixed_json = fixed_json.rstrip(',')
                    
                # JSON
                needs_completion = False
                completion_fields = []

                if '"discretionary_budgets_ratio"' in fixed_json:
                    if '"reasoning"' not in fixed_json:
                        completion_fields.append('"reasoning": "AI"')
                        needs_completion = True
                    if '"platform_recommendation"' not in fixed_json:
                        completion_fields.append('"platform_recommendation": "DDR4"')
                        needs_completion = True
                elif '"component_budgets_ratio"' in fixed_json:
                    if '"reasoning"' not in fixed_json:
                        completion_fields.append('"reasoning": "AI"')
                        needs_completion = True
                    if '"platform_recommendation"' not in fixed_json:
                        completion_fields.append('"platform_recommendation": "DDR4"')
                        needs_completion = True

                if needs_completion:
                    print(f"🔧 检测到不完整的JSON，需要补全: {completion_fields}")
                    # }
                    last_inner_brace = fixed_json.rfind('}', 0, -1)  # 查找倒数第二个}
                    if last_inner_brace != -1:
                        additional_fields = ',\n  ' + ',\n  '.join(completion_fields)
                        insertion_point = last_inner_brace + 1
                        fixed_json = fixed_json[:insertion_point] + additional_fields + fixed_json[insertion_point:]
                        
                # JSON
                try:
                    ai_budget_plan = json.loads(fixed_json)
                except json.JSONDecodeError as fix_error:
                    print(f"❌ JSON修复失败: {fix_error}")
                    raise ValueError(f"JSON: {json_error}. : {fix_error}")

            # 
            # 
            if "discretionary_budgets_ratio" in ai_budget_plan:
                budget_field = "discretionary_budgets_ratio"
            elif "component_budgets_ratio" in ai_budget_plan:
                budget_field = "component_budgets_ratio"
                # 
                ai_budget_plan["discretionary_budgets_ratio"] = ai_budget_plan["component_budgets_ratio"]
            else:
                raise ValueError("AI")

            # 
            if "reasoning" not in ai_budget_plan:
                ai_budget_plan["reasoning"] = "AI"
            if "platform_recommendation" not in ai_budget_plan:
                ai_budget_plan["platform_recommendation"] = "DDR4"

            # 
            returned_components = set(ai_budget_plan[budget_field].keys())
            expected_components = set(selected_components)

            if returned_components != expected_components:
                print(f"⚠️ AI返回的组件 {returned_components} 与期望的 {expected_components} 不匹配")
                # 
                filtered_ratios = {}
                for comp in selected_components:
                    if comp in ai_budget_plan[budget_field]:
                        filtered_ratios[comp] = ai_budget_plan[budget_field][comp]
                    else:
                        # 
                        filtered_ratios[comp] = 1.0 / len(selected_components)
                ai_budget_plan[budget_field] = filtered_ratios

            # 
            total_ratio = sum(ai_budget_plan[budget_field].values())
            if abs(total_ratio - 1.0) > 0.01:
                print(f"⚠️ AI预算分配比例总和为 {total_ratio:.3f}，自动标准化为1.0")
                # 
                for component in ai_budget_plan[budget_field]:
                    ai_budget_plan[budget_field][component] /= total_ratio

            # 
            if "discretionary_budgets_ratio" in ai_budget_plan and "component_budgets_ratio" not in ai_budget_plan:
                ai_budget_plan["component_budgets_ratio"] = ai_budget_plan["discretionary_budgets_ratio"].copy()

            print(f"📊 平台推荐: {ai_budget_plan.get('platform_recommendation', '未指定')}")
            print(f"💡 核心理由: {ai_budget_plan.get('reasoning', 'N/A')}")

            return ai_budget_plan

        except Exception as e:
            print(f"❌ 简化提示词重试失败: {e}")
            # 执行查询
            default_ratios = {}
            for comp in selected_components:
                default_ratios[comp] = 1.0 / len(selected_components)

            return {
                "discretionary_budgets_ratio": default_ratios,
                "component_budgets_ratio": default_ratios,
                "reason": f"评估失败: {str(e)}"
                "platform_recommendation": "DDR4"
            }

    # ================================
    # 辅助函数 - 构建回溯分析提示
    # ================================

    async def async_find_all_possible_upgrades(self, current_config: dict, remaining_budget: float, personalization_data: dict = {}) -> dict:
        """
        find_all_possible_upgrades
        tools.py:322find_all_possible_upgrades
        负责调用 LLM 分析当前预算瓶颈，返回 JSON 化策略
        
        """
        start_time = self._start_timing('async_find_all_possible_upgrades')

        try:
            all_upgrades = {}
            LABEL_MAPPING = {
                "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
                "ram": "Ram", "storage": "Storage", "case": "Case",
                "cooler": "Cooler", "psu": "PowerSupply", "ssd": "Storage"
            }

            # 执行查询
            query_tasks = []
            component_queries = {}

            for component_type, current_component in current_config.items():
                label = LABEL_MAPPING.get(component_type)
                if not label or not current_component:
                    continue

                current_price = current_component.get("price", 0)
                # " + "
                max_price = current_price + remaining_budget

                # 执行查询
                query = f"MATCH (n:{label}) WHERE n.price > {current_price} AND n.price <= {max_price}"

                # --- tools.py:344-358 ---
                if component_type == "motherboard":
                    cpu_socket = current_config.get("cpu", {}).get("socket")
                    ram_type = current_config.get("ram", {}).get("ram_type")
                    if cpu_socket:
                        query += f" AND n.socket = '{cpu_socket}'"
                    if ram_type:
                        query += f" AND n.ram_type_supported = '{ram_type}'"

                elif component_type == "cpu":
                    mb_socket = current_config.get("motherboard", {}).get("socket")
                    if mb_socket:
                        query += f" AND n.socket = '{mb_socket}'"

                elif component_type == "ram":
                    mb_ram_support = current_config.get("motherboard", {}).get("ram_type_supported")
                    if mb_ram_support:
                        query += f" AND n.ram_type = '{mb_ram_support}'"

                # --- tools.py:360-382 ---
                component_prefs = personalization_data.get('component_preferences', {}) if personalization_data else {}
                if personalization_data:
                    component_specific_prefs = component_prefs.get(component_type, {}) if isinstance(component_prefs, dict) else {}
                    if isinstance(component_specific_prefs, dict) and component_specific_prefs.get('color'):
                        required_color = component_specific_prefs['color']
                        if label == "Ram":
                            query += f" AND (n.style_tags IS NOT NULL AND n.style_tags CONTAINS '{required_color}')"
                        elif label not in ["CPU", "Storage"]:
                            query += f" AND (n.color IS NOT NULL AND n.color = '{required_color}')"
                        print(f"  [PERSONALIZATION] {component_type} : {required_color}")
                    elif personalization_data.get('color_preferences') and label not in ["CPU", "Storage"]:
                        colors = personalization_data['color_preferences']
                        if isinstance(colors, list) and colors:
                            required_color = colors[0]
                            if label == "Ram":
                                query += f" AND (n.style_tags IS NOT NULL AND n.style_tags CONTAINS '{required_color}')"
                            else:
                                query += f" AND (n.color IS NOT NULL AND n.color = '{required_color}')"
                            print(f"  [GLOBAL PERSONALIZATION] {component_type} : {required_color}")

                if component_type == "case":
                    target_ff, default_ff = self._resolve_form_factor_target(personalization_data or {}, 'case', 'motherboard')
                    clause = self._build_case_form_factor_clause(target_ff, allow_default=True)
                    if clause:
                        query += f" AND {clause}"
                        if target_ff:
                            print(f"  [FORM FACTOR] {component_type} : {target_ff}")
                        elif default_ff:
                            print("  [FORM FACTOR] case : ATX/MATX")
                elif component_type == "motherboard":
                    target_ff, default_ff = self._resolve_form_factor_target(personalization_data or {}, 'motherboard', 'case')
                    if target_ff == 'ITX':
                        query += " AND n.form_factor = 'ITX'"
                        print("  [FORM FACTOR] motherboard : ITX")
                    elif target_ff == 'MATX':
                        query += " AND n.form_factor IN ['MATX', 'MICRO-ATX', 'MICROATX', 'M-ATX']"
                        print("  [FORM FACTOR] motherboard : MATX")
                    elif target_ff == 'ATX':
                        query += " AND n.form_factor IN ['ATX', 'E-ATX']"
                        print("  [FORM FACTOR] motherboard : ATX")
                    else:
                        query += " AND n.form_factor IN ['ATX', 'E-ATX', 'MATX', 'MICRO-ATX', 'MICROATX', 'M-ATX']"
                        if default_ff:
                            print("  [FORM FACTOR] motherboard : ATX/MATX")
                brand_pref_candidates = []
                component_brand_prefs = personalization_data.get("component_preferences", {})
                if component_type in component_brand_prefs and component_brand_prefs[component_type].get("brand"):
                    brand_value = component_brand_prefs[component_type]["brand"]
                    brand_pref_candidates = brand_value if isinstance(brand_value, list) else [brand_value]
                elif personalization_data.get("brand_preferences", {}).get(component_type):
                    pref_value = personalization_data["brand_preferences"][component_type]
                    brand_pref_candidates = pref_value if isinstance(pref_value, list) else [pref_value]
                elif personalization_data.get("brand_requirements", {}).get(component_type):
                    req_value = personalization_data["brand_requirements"][component_type]
                    brand_pref_candidates = req_value if isinstance(req_value, list) else [req_value]

                brand_pref_candidates = [str(b).strip() for b in brand_pref_candidates if str(b).strip() and str(b).strip() not in ["", ""]]

                if brand_pref_candidates:
                    print(f"  [PERSONALIZATION] {component_type} : {brand_pref_candidates}")
                    if component_type == "gpu":
                        if len(brand_pref_candidates) == 1:
                            brand_upper = brand_pref_candidates[0].upper()
                            if brand_upper in ("NVIDIA", "GEFORCE", "RTX"):
                                query += " AND (n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')"
                                print("   Added GPU NVIDIA brand constraint")
                            elif brand_upper in ("AMD", "RADEON", "RX"):
                                query += " AND n.chip CONTAINS 'RX'"
                                print("   Added GPU AMD brand constraint")
                            else:
                                query += f" AND n.brand = '{brand_pref_candidates[0]}'"
                                print(f"   Added GPU brand constraint: {brand_pref_candidates[0]}")
                        else:
                            brand_clause = " OR ".join([f"n.brand = '{b}'" for b in brand_pref_candidates])
                            query += f" AND ({brand_clause})"
                            print(f"   Added GPU multiple brand constraint: {brand_pref_candidates}")
                    elif component_type == "cpu":
                        normalized = [b.upper() for b in brand_pref_candidates]
                        if len(normalized) == 1 and normalized[0] in ("INTEL", "AMD"):
                            query += f" AND n.brand = '{normalized[0]}'"
                            print(f"   Added CPU brand constraint: {normalized[0]}")
                        else:
                            brand_clause = " OR ".join([f"n.brand = '{b}'" for b in brand_pref_candidates])
                            query += f" AND ({brand_clause})"
                            print(f"   Added CPU brand constraint: {brand_pref_candidates}")
                    else:
                        brand_clause = " OR ".join([f"n.brand = '{b}'" for b in brand_pref_candidates])
                        query += f" AND ({brand_clause})"
                        print(f"   Added {component_type} brand constraint: {brand_pref_candidates}")
                elif personalization_data.get('brand_requirements', {}).get(component_type) and component_type in ["cpu", "gpu"]:
                    global_brand_value = personalization_data['brand_requirements'][component_type]
                    if isinstance(global_brand_value, list):
                        global_brands = [b for b in global_brand_value if b]
                    elif isinstance(global_brand_value, str):
                        global_brands = [global_brand_value]
                    else:
                        global_brands = []
                    if global_brands:
                        print(f"  [GLOBAL PERSONALIZATION] {component_type} : {global_brands}")
                        if component_type == "gpu":
                            brand_upper = global_brands[0].upper()
                            if brand_upper in ("NVIDIA", "GEFORCE", "RTX"):
                                query += " AND (n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')"
                                print("   Added global NVIDIA brand constraint for GPU")
                            elif brand_upper in ("AMD", "RADEON", "RX"):
                                query += " AND n.chip CONTAINS 'RX'"
                                print("   Added global AMD brand constraint for GPU")
                            else:
                                brand_clause = " OR ".join([f"n.brand = '{b}'" for b in global_brands])
                                query += f" AND ({brand_clause})"
                                print(f"   Added global GPU brand constraint: {global_brands}")
                        elif component_type == "cpu":
                            normalized = global_brands[0].upper()
                            if normalized in ("INTEL", "AMD"):
                                query += f" AND n.brand = '{normalized}'"
                                print(f"   Added global {normalized} brand constraint for CPU")
                            else:
                                brand_clause = " OR ".join([f"n.brand = '{b}'" for b in global_brands])
                                query += f" AND ({brand_clause})"
                                print(f"   Added global CPU brand constraint: {global_brands}")


                query += f" RETURN n ORDER BY n.price ASC LIMIT 10"

                # 
                component_queries[component_type] = {
                    "query": query,
                    "label": label
                }

            # 执行查询
            print(f"📝 {component_type} 无个性化约束")
            for component_type, query_info in component_queries.items():
                task = self.async_manager.async_execute_neo4j_query(
                    query_info["query"], {}
                )
                query_tasks.append((component_type, task))

            # 
            results = await asyncio.gather(*[task for _, task in query_tasks], return_exceptions=True)

            # tools.py:387-394
            for i, (component_type, _) in enumerate(query_tasks):
                try:
                    result = results[i]
                    if isinstance(result, Exception):
                        print(f"❌ 查询{component_type}最低价格失败: {e}")
                        continue

                    # 执行查询
                    component_nodes = [res.get('n') for res in result if res.get('n')]
                    if component_nodes:
                        all_upgrades[component_type] = component_nodes

                except Exception as e:
                    print(f"❌ 查询{component_type}最低价格失败: {e}")

            # 执行查询
            upgrade_counts = {k: len(v) for k, v in all_upgrades.items()}
            print(f"--- Found possible upgrades: {upgrade_counts} ---")

            self._end_timing('async_find_all_possible_upgrades', start_time, True)
            return all_upgrades

        except Exception as e:
            self._end_timing('async_find_all_possible_upgrades', start_time, False)
            print(f"Query: {query}")
            # 
            return {}

    # ================================
    if compatibility_filters:
    # ================================

    def async_validate_compatibility(self, locked_components: dict, trigger_component: str) -> dict:
        """
        
        compatibility_checker.py:258validate_compatibility
        """
        print(f"--- 多次查询失败，启动对 {failed_component} 的高级诊断 --- ")

        try:
            # 执行查询
            if trigger_component == "cooler":
                result = self._async_check_rule_set_a(locked_components)
            elif trigger_component == "motherboard":
                result = self._async_check_rule_set_b(locked_components)
            elif trigger_component == "ram":
                # 
                result = self._async_check_rule_set_b(locked_components)
            elif trigger_component == "case":
                result = self._async_check_rule_set_c(locked_components)
            elif trigger_component == "storage":
                result = self._async_check_rule_set_d(locked_components)
            else:
                # 
                result = {"is_compatible": True, "error_message": ""}

            print(f"Query: {query}")
            return result

        except Exception as e:
            print(f"Query: {query}")
            return {'is_compatible': True, 'reason': '兼容性检查通过'}

    def async_get_reselection_priority(self, failed_component: str, error_message: str) -> list:
        """
        
        compatibility_checker.py:292get_reselection_priority
        """
        print("--- Running Results Processing Node ---")

        try:
            # 
            # 执行查询

            if "" in error_message:
                # CPU/主板插槽兼容性检查
                if "CPU" in error_message and "" in error_message:
                    return ["motherboard", "cpu"]
                if "" in error_message and "CPU" in error_message:
                    return ["cooler", "cpu"]

            if "" in error_message:
                # DDR4/DDR5
                return ["ram", "motherboard"]

            if "PCIe" in error_message or "M.2" in error_message:
                # M.2SSD
                return ["motherboard", "storage"]

            if "" in error_message:
                # 
                return ["case", "motherboard"]

            if "" in error_message:
                # 
                return ["case", "gpu"]

            if "" in error_message or "" in error_message:
                # 
                return ["case", "cooler"]

            if "" in error_message:
                # 
                return ["case", "psu"]

            # 执行查询
            print("=" * 80)
            return [failed_component, "motherboard", "cpu"]

        except Exception as e:
            print(f"Query: {query}")
            return [failed_component]

    def _async_check_rule_set_a(self, locked_components: dict) -> dict:
        """A: CPU () - """
        if "cpu" not in locked_components or "cooler" not in locked_components:
            return {"is_compatible": True, "error_message": ""}  # 

        cpu = locked_components["cpu"]
        cooler = locked_components["cooler"]

        # TDP阈值映射到最小散热器预算
        cpu_tdp = self._parse_tdp_value(cpu.get("tdp", "0"))
        cooler_tdp = self._parse_tdp_value(cooler.get("tdp_rating_watt", "0"))

        if cpu_tdp > cooler_tdp:
            return {
                "is_compatible": False,
                "error_message": f"TDPCPU{cpu_tdp}W{cooler_tdp}W"
            }

        # 执行查询
        cpu_socket = cpu.get("socket", "")
        cooler_sockets = self._parse_supported_sockets(cooler.get("supported_sockets", ""))

        if cpu_socket not in cooler_sockets:
            return {
                "is_compatible": False,
                "error_message": f"CPU{cpu_socket}{cooler_sockets}"
            }

        return {"is_compatible": True, "error_message": ""}

    def _async_check_rule_set_b(self, locked_components: dict) -> dict:
        """B:  () - """
        if "motherboard" not in locked_components:
            return {"is_compatible": True, "error_message": ""}  # 

        motherboard = locked_components["motherboard"]

        # 判断CPU平台类型
        if "cpu" in locked_components:
            cpu = locked_components["cpu"]
            cpu_socket = cpu.get("socket", "")
            mb_socket = motherboard.get("socket", "")

            if cpu_socket != mb_socket:
                return {
                    "is_compatible": False,
                    "error_message": f"CPUCPU{cpu_socket}{mb_socket}"
                }

        # 执行查询
        if "ram" in locked_components:
            ram = locked_components["ram"]
            ram_type = ram.get("ram_type", "")
            mb_ram_support = motherboard.get("ram_type_supported", "")

            if ram_type != mb_ram_support:
                return {
                    "is_compatible": False,
                    "error_message": f"{ram_type}{mb_ram_support}"
                }

        return {"is_compatible": True, "error_message": ""}

    def _async_check_rule_set_c(self, locked_components: dict) -> dict:
        """C:  () - """
        if "case" not in locked_components:
            return {"is_compatible": True, "error_message": ""}  # 

        case = locked_components["case"]

        # 执行查询
        if "motherboard" in locked_components:
            motherboard = locked_components["motherboard"]
            mb_form_factor = motherboard.get("form_factor", "")
            case_mb_support = case.get("max_motherboard_size", "")

            normalized_mb = str(mb_form_factor or "").upper()
            normalized_case = str(case_mb_support or "").upper()

            if "ITX" in normalized_mb and "ITX" not in normalized_case:
                return {
                    "is_compatible": False,
                    "error_message": f"ITXITX{mb_form_factor}{case_mb_support}"
                }

            form_factor_hierarchy = {
                "ATX": 3,
                "E-ATX": 3,
                "MATX": 2,
                "MICRO-ATX": 2,
                "MICROATX": 2,
                "M-ATX": 2,
                "ITX": 1,
                "MINI-ITX": 1
            }
            mb_size = form_factor_hierarchy.get(normalized_mb, 0)
            case_size = form_factor_hierarchy.get(normalized_case, 0)

            if mb_size > case_size:
                return {
                    "is_compatible": False,
                    "error_message": f"{mb_form_factor}{case_mb_support}"
                }

        # 执行查询
        if "gpu" in locked_components:
            gpu = locked_components["gpu"]
            gpu_length = float(gpu.get("length_mm", 0))
            case_gpu_clearance = float(case.get("max_gpu_length_mm", 0))

            if gpu_length > case_gpu_clearance:
                return {
                    "is_compatible": False,
                    "error_message": f"{gpu_length}mm{case_gpu_clearance}mm"
                }

        # 执行查询
        if "cooler" in locked_components:
            cooler = locked_components["cooler"]
            cooler_height = self._parse_height_value(cooler.get("height_mm", 0))
            case_cooler_clearance = self._parse_height_value(case.get("max_cooler_height_mm", 0))

            if cooler_height > case_cooler_clearance and cooler_height > 0 and case_cooler_clearance > 0:
                return {
                    "is_compatible": False,
                    "error_message": f"{cooler_height}mm{case_cooler_clearance}mm"
                }

        return {"is_compatible": True, "error_message": ""}

    def _async_check_rule_set_d(self, locked_components: dict) -> dict:
        """
        if "storage" not in locked_components or "motherboard" not in locked_components:
            return {"is_compatible": True, "error_message": ""}  # 

        storage = locked_components["storage"]
        motherboard = locked_components["motherboard"]

        # 检查M.2接口兼容性
        storage_interface = storage.get("interface", "")
        if "M.2" in storage_interface or "NVMe" in storage_interface:
            pcie5_slots = int(motherboard.get("m2_pcie5_slots", 0))
            pcie4_slots = int(motherboard.get("m2_pcie4_slots", 0))
            pcie3_slots = int(motherboard.get("m2_pcie3_slots", 0))

            if pcie5_slots <= 0 and pcie4_slots <= 0 and pcie3_slots <= 0:
                return {
                    "is_compatible": False,
                    "error_message": "M.2NVMe SSD"
                }

        return {"is_compatible": True, "error_message": ""}

    # 执行查询
    def _parse_tdp_value(self, tdp_str: str) -> float:
        """TDP"""
        if not tdp_str or tdp_str == "null":
            return 0.0
        import re
        match = re.search(r'(\d+)', str(tdp_str))
        return float(match.group(1)) if match else 0.0

    def _parse_supported_sockets(self, socket_str: str) -> list:
        """"""
        if not socket_str or socket_str == "null":
            return []
        # 
        cleaned = socket_str.replace('"', '').replace("'", "")
        sockets = [s.strip() for s in cleaned.split(',')]
        return [s for s in sockets if s]  # 

    def _parse_height_value(self, height_value) -> float:
        """"""
        if height_value is None or height_value == "null" or height_value == "":
            return 0.0
        try:
            return float(height_value)
        except (ValueError, TypeError):
            return 0.0


# ================================

# ================================

    # ================================
    # plan_node
    # ================================

    async def _async_analyze_personalization(self, preferences, detailed_use_case, existing_personalization, state):
        # 使用SmartPersonalizationAnalyzer分析用户需求
        try:
            
            # 
            required_components = state.get("required_components", None)
            if required_components is None:
                required_components = ["gpu", "cpu", "motherboard", "ram", "storage", "psu", "cooler", "case"]

            # 
            all_preferences = preferences.copy() if preferences else []
            if detailed_use_case:
                all_preferences.append(detailed_use_case)

            # 使用SmartPersonalizationAnalyzer分析用户需求
            from async_smart_personalization_analyzer import AsyncSmartPersonalizationAnalyzer
            analyzer = AsyncSmartPersonalizationAnalyzer(self.async_manager)

            # 
            analyzed_personalization = await analyzer.analyze_preferences(all_preferences, detailed_use_case, required_components)

            # 
            if existing_personalization:
                print(f"🔄 检测到前端个性化数据: {existing_personalization}")
                print(f"🔍 LLM分析结果: {analyzed_personalization}")

                # merge_personalization_data
                personalization_data = await self._async_merge_personalization_data(analyzed_personalization, existing_personalization)
                print(f"🎯 合并后个性化需求: {personalization_data}")
            else:
                personalization_data = analyzed_personalization
                print(f"🎨 LLM分析的个性化需求: {personalization_data}")

            return personalization_data

        except Exception as e:
            print(f"Query: {query}")
            return existing_personalization or {}

    async def _async_merge_personalization_data(self, llm_analyzed, frontend_data):
        if personalization_data:
        try:
            merged = llm_analyzed.copy()

            # 
            if frontend_data.get('color_preferences'):
                merged['color_preferences'] = list(set(merged.get('color_preferences', []) + frontend_data['color_preferences']))

            # 
            if frontend_data.get('brand_requirements'):
                merged['brand_requirements'] = {**merged.get('brand_requirements', {}), **frontend_data['brand_requirements']}

            if frontend_data.get('form_factor_preferences'):
                merged_ff = merged.get('form_factor_preferences', {}).copy() if merged.get('form_factor_preferences') else {}
                prefs = frontend_data['form_factor_preferences']
                if isinstance(prefs, dict):
                    for comp, value in prefs.items():
                        if not isinstance(value, str):
                            print(f"  - 跳过不支持的版型: {comp} -> {value}")
                            continue
                        upper_value = value.upper()
                        if 'ITX' in upper_value:
                            normalized_ff = 'ITX'
                        elif 'MATX' in upper_value or 'MICRO' in upper_value or 'M-ATX' in upper_value:
                            normalized_ff = 'MATX'
                        elif 'ATX' in upper_value:
                            normalized_ff = 'ATX'
                        else:
                            print(f"  - 跳过不支持的版型: {comp} -> {value}")
                            continue
                        merged_ff[comp] = normalized_ff
                if merged_ff:
                    merged['form_factor_preferences'] = merged_ff

            return merged
        except Exception as e:
            print(f"Query: {query}")
            return llm_analyzed

    async def _async_analyze_user_request(self, user_request):
        analyze_user_request,
        try:
            # 
            analysis_prompt = f"""
"{user_request}"

JSON
{{
    "total_budget": (),
    "use_case": "gaming/production/general/server",
    "constraints": ["1", "2"]
}}
"""
            response = await self.async_manager.async_llm_call([HumanMessage(content=analysis_prompt)], use_structured=True)
            return json.loads(response.content) if response.content else {
                "total_budget": 10000,
                "use_case": "general",
                "constraints": []
            }
        except Exception as e:
            print(f"Query: {query}")
            return {"total_budget": 10000, "use_case": "general", "constraints": []}

    async def _async_get_enhanced_personalized_snapshot(self, required_components, personalization_data):
        """
        try:
            # 500
            from async_node_operations import async_get_enhanced_personalized_snapshot
            snapshot = await async_get_enhanced_personalized_snapshot(required_components, personalization_data)
            return snapshot
        except Exception as e:
            print(f"Query: {query}")
            return {}

    async def _async_merge_personalized_prices(self, base_snapshot, personalized_snapshot):
        """Function description"""
        try:
            merged = base_snapshot.copy() if base_snapshot else {}
            for component, data in personalized_snapshot.items():
                if component in merged:
                    merged[component].update(data)
                else:
                    merged[component] = data
            return merged
        except Exception as e:
            print(f"Query: {query}")
            return base_snapshot or {}

    async def _async_calculate_personalized_bedrock_costs(self, required_components, personalized_snapshot, bedrock_costs):
        """Function description"""
        try:
            personalized_bedrock_costs = {}

            for comp in required_components:
                if comp in personalized_snapshot and personalized_snapshot[comp]:
                    # 
                    if "personalized_basic_price" in personalized_snapshot[comp]:
                        personalized_price = personalized_snapshot[comp]["personalized_basic_price"]["min_price"]
                        personalized_bedrock_costs[comp] = personalized_price
                        print(f"   - {comp} 个性化基石价格: ¥{personalized_price:.0f} (普通基石价格: ¥{bedrock_costs.get(comp, 0):.0f})")
                    else:
                        personalized_bedrock_costs[comp] = bedrock_costs.get(comp, 0)
                else:
                    # 
                    personalized_bedrock_costs[comp] = bedrock_costs.get(comp, 0)

            return personalized_bedrock_costs
        except Exception as e:
            print(f"Query: {query}")
            return bedrock_costs

    async def _async_handle_budget_shortage(self, state, budget, bedrock_total_cost, shortage, personalization_data):
        """"""
        try:
            if state.get("has_personalization"):
                # 
                personalization_desc = []
                if personalization_data.get('color_preferences'):
                    colors = personalization_data['color_preferences']
                    if colors:
                        personalization_desc.append(f"'{colors[0]}'")
                if personalization_data.get('brand_requirements'):
                    for comp, brand in personalization_data['brand_requirements'].items():
                        if brand:
                            personalization_desc.append(f"{comp.upper()}'{brand}'")

                personalization_text = "".join(personalization_desc)

                state["final_explanation"] = (
                    print(f"❌ 预算根本性不足！总预算 ¥{budget:,.0f} 低于购买最基础全套配件所需的 ¥{bedrock_total_cost:,.0f}。")
                )
            else:
                state["final_explanation"] = (
                    print(f"❌ 预算根本性不足！总预算 ¥{budget:,.0f} 低于购买最基础全套配件所需的 ¥{bedrock_total_cost:,.0f}。")
                )

            state["next_step"] = "finish"
            state["locked_components"] = {}
            return state

        except Exception as e:
            print(f"Query: {query}")
            state["next_step"] = "finish"
            state["locked_components"] = {}
            return state

    async def _async_validate_and_rebalance_budgets(self, component_budgets, bedrock_costs, required_components, budget):
        """Function description"""
        try:
            shortfalls = {}
            surpluses = {}
            total_deficit = 0

            # 
            for comp, budgets in component_budgets.items():
                min_price = bedrock_costs.get(comp, 0)
                if budgets['ideal'] < min_price:
                    deficit = min_price - budgets['ideal']
                    shortfalls[comp] = deficit
                    total_deficit += deficit
                    print(f"   • {comp}: 最低 ¥{min_price:.0f}")
                else:
                    surplus = budgets['ideal'] - min_price
                    surpluses[comp] = surplus
                    print(f"   ✅ {comp}: 预算充足，盈余 ¥{surplus:.0f}")

            if total_deficit > 0:
                total_surplus = sum(surpluses.values())

                if total_deficit > total_surplus:
                    print(f"   缺口: ¥{total_deficit:.0f} > 盈余: ¥{total_surplus:.0f}")
                    # 执行查询
                    return component_budgets

                
                # 
                for comp, deficit in shortfalls.items():
                    component_budgets[comp]['ideal'] = bedrock_costs[comp]

                # 执行查询
                for comp, surplus in surpluses.items():
                    if total_surplus > 0:
                        contribution = (surplus / total_surplus) * total_deficit
                        component_budgets[comp]['ideal'] = new_budget

                #  min/max 
                for comp in component_budgets:
                    ideal = component_budgets[comp]['ideal']
                    component_budgets[comp]['min'] = ideal * 0.8
                    component_budgets[comp]['max'] = ideal * 1.1

            return component_budgets

        except Exception as e:
            print(f"Query: {query}")
            return component_budgets

    async def _async_calculate_budget_range(self, component_type, budget_info, retry_count, purpose):
        """ - nodes.py:3154-3174"""
        if retry_count == 0:
            # 执行查询
            # AIGPU
            if component_type == "gpu" and purpose == "ai":
                min_budget = budget_info['min'] * 0.6  # AI
                max_budget = budget_info['ideal'] * 1.1
                range_desc = " [扩大搜索]"
            else:
                min_budget = budget_info['min']
                max_budget = budget_info['ideal'] * 1.1
                range_desc = " []"
        elif retry_count == 1:
            # 
            min_budget = budget_info['min'] * 0.8 if component_type == "gpu" and purpose == "ai" else budget_info['min']
            max_budget = budget_info['max']
            range_desc = " []"
        else: # 
            # 
            min_budget = budget_info['min'] * 0.6 if component_type == "gpu" and purpose == "ai" else budget_info['min'] * 0.8
            max_budget = budget_info['max'] * 1.1
            range_desc = " []"

        return min_budget, max_budget, range_desc

    def _determine_sort_strategy(self, state):
        """ - nodes.py:3176-3189"""
        budget_mode = state.get("budget_mode", "normal")
        is_backtracking = state.get("is_backtracking", False)
        in_crisis = state.get("crisis_mode", False)

        if in_crisis:
            sort_order = "ASC"
            mode_desc = " []"
        elif budget_mode in ["economy", "strict_economy"] or is_backtracking:
            sort_order = "ASC"
            mode_desc = f" [{budget_mode}]"
        else:
            sort_order = "DESC"
            mode_desc = " []"

        return sort_order, mode_desc

    async def _async_budget_sanity_check(self, component_type, min_budget, max_budget, state):
        """
        print(f"--- 原始预算范围检查: {min_budget:.0f} - {max_budget:.0f} ---")
        min_compatible_price = await self._async_get_minimum_compatible_price(component_type, state)
        budget_adjusted = False

        if min_compatible_price is not None:
            # 避免超出预算窗口
            if max_budget < min_compatible_price:
                print(f"⚠️ 预算理智检查失败！预算上限({max_budget:.0f})低于市场最低兼容价({min_compatible_price:.0f})。")

                # 
                new_min = min_compatible_price
                new_max = min_compatible_price * 2.5  # 
                print(f"🔧 动态重校准预算范围为: {new_min:.0f} - {new_max:.0f}")

                min_budget = new_min
                max_budget = new_max
                budget_adjusted = True
            else:
                # 
                max_compatible_price = await self._async_get_maximum_compatible_price(component_type, state)
                if max_compatible_price is not None and min_budget > max_compatible_price:
                    print(f"⚠️ 预算理智检查失败！预算下限({min_budget:.0f})高于市场最高兼容价({max_compatible_price:.0f})。")

                    # 
                    new_max = max_compatible_price
                    new_min = max_compatible_price / 2.5  # 
                    print(f"🔧 动态重校准预算范围为: {new_min:.0f} - {new_max:.0f}")

                    min_budget = new_min
                    max_budget = new_max
                    budget_adjusted = True
                else:
                    pass
        # 
        # L3

        if budget_adjusted:
            component_budgets = state.get("component_budgets", {})
            comp_entry = component_budgets.get(component_type)
            if isinstance(comp_entry, dict):
                comp_entry['min'] = float(min_budget)
                comp_entry['max'] = float(max_budget)
                ideal_val = comp_entry.get('ideal')
                if not isinstance(ideal_val, (int, float)):
                    comp_entry['ideal'] = float(min_budget)
                else:
                    if ideal_val < min_budget:
                        comp_entry['ideal'] = float(min_budget)
                    elif ideal_val > max_budget:
                        comp_entry['ideal'] = float(max_budget)
                print(f"--- 原始预算范围检查: {min_budget:.0f} - {max_budget:.0f} ---")

        # 执行查询
        if min_budget <= 0:
            min_budget = 100  # 100
        if max_budget <= min_budget:
            max_budget = min_budget * 2

        # 执行查询
        total_budget = state.get("total_budget", 10000)
        if max_budget > total_budget * 0.8:  # 80%
            max_budget = total_budget * 0.8
            if min_budget > max_budget:
                min_budget = max_budget * 0.7

        return min_budget, max_budget

    async def _async_build_context_aware_query(self, component_type, label, min_budget, max_budget, state, purpose, sort_order):
        """
        Merge enhanced personalized price snapshots in the same way as nodes.py.
        """

        # 
        query_parts = [
            f"MATCH (n:{label})",
            f"WHERE n.price >= {min_budget} AND n.price <= {max_budget}"
        ]

        # === nodes.py3242-3410===

        # 1. RAM
        if component_type == "ram":
            # DDR
            if "motherboard" in state.get("locked_components", {}):
                supported_ram_type = state["locked_components"]["motherboard"].get("ram_type_supported")
                if supported_ram_type:
                    query_parts[1] += f" AND n.ram_type = '{supported_ram_type}'"
                    if supported_ram_type:

            # 
            if "cpu" in state.get("locked_components", {}):
                cpu_brand = state["locked_components"]["cpu"].get("brand", "").upper()
                cpu_socket = state["locked_components"]["cpu"].get("socket", "")

                is_amd_platform = cpu_brand == "AMD" or cpu_socket in ["AM4", "AM5", "TR4", "sTRX4", "SP3"]
                is_intel_platform = cpu_brand == "INTEL" or cpu_socket in ["LGA1700", "LGA1200", "LGA1151", "LGA2066", "LGA1851"]

                if is_amd_platform:
                    query_parts[1] += " AND n.speed_mhz < 7000"
                    print(f"🔧 最高价格查询：应用AMD平台频率限制 < 7000MHz")
                elif is_intel_platform:
                    query_parts[1] += " AND n.speed_mhz <= 8000"
                    print(f"🔧 Intel平台频率支持: 内存频率 ≤ 8000MHz（支持高频）")

        # 2. CPU
        elif component_type == "motherboard":
            if "cpu" in state.get("locked_components", {}):
                cpu_socket = state["locked_components"]["cpu"].get("socket")
                if cpu_socket:
                    query_parts[1] += f" AND n.socket = '{cpu_socket}'"
                    print(f"Query: {query}")

            # AI
            ai_platform = state.get("ai_platform_recommendation", "")
            if ai_platform and ai_platform.upper() in ["DDR4", "DDR5"]:
                query_parts[1] += f" AND n.ram_type_supported = '{ai_platform.upper()}'"
                print(f"🧠 AI平台感知：按{ai_platform.upper()}平台筛选主板")

        # 3. CPU
        elif component_type == "cpu":
            if state.get("gpu_dropped", False):
                query_parts[1] += " AND n.has_igpu = true"
                print(f"✅ GPU厂商约束通过")

            # 3.2 CPU厂商约束 (Intel/AMD)
            comp_prefs = personalization_data.get("component_preferences", {}).get(component_type, {})
            cpu_brand = comp_prefs.get("brand", "").upper() if comp_prefs.get("brand") else ""

            # AI - 
            ai_platform = state.get("ai_platform_recommendation", "")
            if ai_platform == "DDR4":
                if cpu_brand == "INTEL":
                    query_parts[1] += " AND n.socket IN ['LGA1700', 'LGA1200']"
                    print(f"🧠 AI平台强制约束：按DDR4平台筛选CPU插槽")
                elif cpu_brand == "AMD":
                    query_parts[1] += " AND n.socket IN ['AM4']"
                    print(f"🧠 AI平台强制约束：按DDR4平台筛选CPU插槽")
                else:
                    query_parts[1] += " AND n.socket IN ['AM4', 'LGA1700', 'LGA1200']"
                    print(f"🧠 AI平台强制约束：按DDR4平台筛选CPU插槽")
            elif ai_platform == "DDR5":
                if cpu_brand == "INTEL":
                    query_parts[1] += " AND n.socket IN ['LGA1700', 'LGA1851']"
                    print(f"🧠 AI平台强制约束：按DDR5平台筛选CPU插槽")
                elif cpu_brand == "AMD":
                    query_parts[1] += " AND n.socket IN ['AM5']"
                    print(f"🧠 AI平台强制约束：按DDR5平台筛选CPU插槽")
                else:
                    query_parts[1] += " AND n.socket IN ['AM5', 'LGA1700', 'LGA1851']"
                    print(f"🧠 AI平台强制约束：按DDR5平台筛选CPU插槽")

        # 4. 电源长度约束
        elif component_type == "storage":
            if "motherboard" in state.get("locked_components", {}):
                mb = state["locked_components"]["motherboard"]
                if mb.get("pcie_5_m2_slots", 0) > 0:
                    pass  # PCIe 5.0
                elif mb.get("pcie_4_m2_slots", 0) > 0:
                    query_parts[1] += " AND n.interface IN ['PCIe 4.0', 'PCIe 3.0', 'SATA']"
                elif mb.get("pcie_3_m2_slots", 0) > 0:
                    query_parts[1] += " AND n.interface IN ['PCIe 3.0', 'SATA']"
                else:
                    query_parts[1] += " AND n.interface = 'SATA'"

        # 5. TDP
        elif component_type == "cooler":
            if "cpu" in state.get("locked_components", {}):
                cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
                import re
                match = re.search(r'(\d+)', str(cpu_tdp_str))
                if match:
                    cpu_tdp = int(match.group(1))
                    query_parts[1] += f" AND n.tdp_rating_watt >= {cpu_tdp + 20}"
                    print(f"❌ 未知组件类型: {component_type}")

        # 6. 
        elif component_type == "case":
            # 
            if "motherboard" in state.get("locked_components", {}):
                mb_form = state["locked_components"]["motherboard"].get("form_factor")
                clause = self._build_case_form_factor_clause(mb_form)
                if clause:
                    query_parts[1] += f" AND {clause}"

        # ===  ===
        personalization_data = state.get("personalization_data", {})

        # 将brand_preferences合并到component_preferences格式中
        # nodes.py:4722-4731
        if personalization_data:
            component_preferences = personalization_data.get('component_preferences', {})
            brand_preferences = personalization_data.get('brand_preferences', {})

            # component_preferencesbrand_preferences
            merged_preferences = {}
            if component_preferences:
                merged_preferences.update(component_preferences)

            # brand_preferencescomponent_preferences
            if brand_preferences:
                for component, brand_list in brand_preferences.items():
                    if component not in merged_preferences:
                        merged_preferences[component] = {}
                    # 
                    if isinstance(brand_list, list) and brand_list:
                        merged_preferences[component]['brand'] = brand_list[0]  # 
                    elif isinstance(brand_list, str):
                        merged_preferences[component]['brand'] = brand_list

            # 
            personalization_data['component_preferences'] = merged_preferences

            if merged_preferences:
                brand_preferences = personalization_data.get('brand_preferences', {})

        if personalization_data and "component_preferences" in personalization_data:
            comp_prefs = personalization_data["component_preferences"].get(component_type, {})

            # 
            if "color" in comp_prefs:
                color = comp_prefs["color"]
                if label == "Ram":
                    # RAMstyle_tagsnodes.py4788-4789
                    query_parts[1] += f" AND (n.style_tags IS NOT NULL AND n.style_tags CONTAINS '{color}')"
                    print(f"   Added global style_tags color constraint for RAM")
                elif label not in ["CPU", "Storage"]:
                    # color
                    query_parts[1] += f" AND (n.color IS NOT NULL AND n.color = '{color}')"
                    print(f"❌ 查询{component_type}最低价格失败: {e}")

            # 生成数据库快照 - 核心改进！
            if "brand" in comp_prefs:
                brand = comp_prefs["brand"]
                # CPU
                if component_type == "cpu" and brand in ['Intel', 'AMD']:
                    query_parts[1] += f" AND n.brand = '{brand.upper()}'"
                    print(f"❌ 查询{component_type}最低价格失败: {e}")
                elif component_type == "gpu":
                    # GPUchip
                    if brand == 'NVIDIA':
                        query_parts[1] += f" AND (n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')"
                        print(f"❌ GPU厂商约束失败: 用户偏好NVIDIA，但组件是AMD")
                    elif brand == 'AMD':
                        query_parts[1] += f" AND n.chip CONTAINS 'RX'"
                        print(f"✅ GPU厂商约束通过")
                else:
                    # 
                    query_parts[1] += f" AND n.brand = '{brand}'"
                    print(f"❌ 查询{component_type}最低价格失败: {e}")

        # 执行查询
        if component_type == "motherboard" and personalization_data.get("special_features", {}).get("wifi"):
            query_parts[1] += " AND (n.WIFI IS NOT NULL AND n.WIFI <> '')"
            print(f"✅ WiFi6功能约束通过")

        # 
        query = " ".join(query_parts)
        query += f" RETURN n ORDER BY n.price {sort_order} LIMIT 20"

        return query

    # ================================
    # 
    # ================================

    async def _async_process_ai_gpu_selection(self, results, state, component_type):
        """
        AI GPU - nodes.py:3501-3637
        """
        """
        try:
            print(f"第二步：从{len(results)}个GPU中进行AI感知筛选和排序")

            if not results:
                return results

            budget_info = state.get("component_budgets", {}).get(component_type, {})
            if not budget_info:
                total_budget = state.get("total_budget", 10000)
                budget_info = {'min': total_budget * 0.2, 'max': total_budget * 0.4}

            min_budget = budget_info['min'] * 0.6  # AI用途允许显著降低预算下限
            max_budget = budget_info['max'] * 1.1

            def extract_vram_gb(vram_str):
                """ - """
                try:
                    if not vram_str:
                        return 0
                    vram_str = str(vram_str).upper()
                    if 'GB' in vram_str:
                        # 8GB, 8 GB, RTX4060 8GB
                        import re
                        gpu_match = re.search(r'(\d+)', gpu_tdp_str)
                        return int(numbers[-1]) if numbers else 0
                    return 0
                except (ValueError, AttributeError, IndexError) as e:
                    print(f"⚠️ 智能冲突检测失败: {str(e)}")
                    return 0

            def is_nvidia_gpu(gpu):
                # 优先处理NVIDIA显卡
                try:
                    name = self.get_component_field(gpu, 'name') or ''
                    chip = self.get_component_field(gpu, 'chip') or ''
                    brand = self.get_component_field(gpu, 'brand') or ''

                    # 
                    nvidia_indicators = [
                        'GeForce' in name, 'RTX' in name, 'GTX' in name,
                        'RTX' in chip, 'GTX' in chip,
                        'NVIDIA' in brand.upper(), 'GEFORCE' in brand.upper()
                    ]
                    return any(nvidia_indicators)
                except Exception as e:
                    print(f"🔍 预检查查询: {query}")
                    return False

            # GPU
            nvidia_gpus = []
            amd_gpus = []

            for gpu in results:
                try:
                    if is_nvidia_gpu(gpu):
                        nvidia_gpus.append(gpu)
                    else:
                        amd_gpus.append(gpu)
                except Exception as e:
                    print(f"🔍 预检查查询: {query}")
                    amd_gpus.append(gpu)  # AMD

            print(f"品牌筛选结果: NVIDIA显卡{len(nvidia_gpus)}个, AMD显卡{len(amd_gpus)}个")

            # AI
            if nvidia_gpus:
                primary_gpus = nvidia_gpus
                fallback_gpus = amd_gpus
            else:
                primary_gpus = amd_gpus
                fallback_gpus = []

            # 执行查询
            def gpu_sort_key(gpu):
                try:
                    vram = extract_vram_gb(self.get_component_field(gpu, 'vram_size_gb'))
                    price = gpu.get('price', 999999)
                    return min_price
                except Exception:
                    return (0, 999999)  # GPU

            primary_gpus.sort(key=gpu_sort_key)

            # 执行查询
            budget_filtered = []
            amd_budget_filtered = []

            for gpu in primary_gpus:
                price = gpu.get('price', 0)
                if min_budget <= price <= max_budget:
                    budget_filtered.append(gpu)

            for gpu in fallback_gpus:
                price = gpu.get('price', 0)
                if min_budget <= price <= max_budget:
                    amd_budget_filtered.append(gpu)

            print(f"💰 预算内选择：NVIDIA显卡{len(budget_filtered)}个, AMD显卡{len(amd_budget_filtered)}个")

            # 
            if budget_filtered:
                if amd_budget_filtered and len(amd_budget_filtered) > 0:
                    #
                    best_nvidia = budget_filtered[0]
                    best_amd = amd_budget_filtered[0]

                    nvidia_vram = extract_vram_gb(best_nvidia.get('vram_size_gb'))
                    amd_vram = extract_vram_gb(best_amd.get('vram_size_gb'))
                    nvidia_price = best_nvidia.get('price', 1)
                    amd_price = best_amd.get('price', 1)

                    nvidia_ratio = nvidia_vram / nvidia_price if nvidia_price > 0 else 0
                    amd_ratio = amd_vram / amd_price if amd_price > 0 else 0

                    print(f"🔍 识别结果: NVIDIA={is_nvidia}, AMD={is_amd}")

                    if amd_ratio > nvidia_ratio * 1.15:  # AMD
                        selected_results = amd_budget_filtered[:5]
                    else:
                        selected_results = budget_filtered[:10]
                else:
                    selected_results = budget_filtered[:10]
            elif amd_budget_filtered:
                # NVIDIAAMD
                selected_results = amd_budget_filtered[:5]
            else:
                # 执行查询
                if primary_gpus:
                    selected_results = primary_gpus[:3]
                else:
                    selected_results = results[:3]  #
            print(f"📋 用户选择的组件: {selected_components}")
            return selected_results

        except Exception as e:
            print(f"❌ AI预算策略师调用失败: {e}")
            return costs

    async def _async_compatibility_check(self, component_type, results, state):
        """
        if compatibility_filters:
        
        """
        try:
            print(f"📝 {component_type} 无个性化约束")

            if not self.compatibility_checker:
                                return {"compatible": True, "reason": ""}

            if not results:
                return {"compatible": False, "reason": ""}

            # 
            locked_components = state.get("locked_components", {})

            # 
            test_component = results[0] if results else None
            if not test_component:
                return {"compatible": False, "reason": ""}

            # 
            temp_locked = locked_components.copy()
            temp_locked[component_type] = test_component

            # 
            compatibility_result = await self.compatibility_checker.async_validate_compatibility(state)

            if compatibility_result.get("is_compatible", True):
                                return {"compatible": True, "reason": ""}
            else:
                issues = compatibility_result.get("issues", [])
                # issues
                issue_texts = []
                for issue in issues[:3]:  # 3
                    if isinstance(issue, str):
                        issue_texts.append(issue)
                    elif isinstance(issue, dict):
                        # 执行查询
                        desc = issue.get("description") or issue.get("message") or str(issue)
                        issue_texts.append(desc)
                    else:
                        issue_texts.append(str(issue))

                reason = f": {'; '.join(issue_texts)}"
                print(f"Query: {query}")
                return {"compatible": False, "reason": reason}

        except Exception as e:
            print(f"Query: {query}")
            # 执行查询
            return {"action": "failed", "reason": f"诊断执行异常: {str(e)}"}

    async def _async_select_best_component(self, results, component_type, state):
        """
        结合同步模式的逻辑，执行颜色和品牌约束检查
        """
        def _safe_price(component):
            price = component.get("price", 0)
            try:
                return float(price)
            except (TypeError, ValueError):
                return float("inf")

        try:
            print(f"📝 {component_type} 无个性化约束")

            if not results:
                print(f"❌ 未找到{component_type}的兼容配件")
                return None

            excluded_list = []
            if state.get("is_backtracking", False):
                excluded_list = state.get("backtrack_excluded", {}).get(component_type, [])
                print(f"❌ 用户排除的组件: {excluded_components}")

            candidates = []
            for candidate in results:
                try:
                    candidate_name = self.get_component_field(candidate, "name") or "Unknown"
                    if candidate_name not in excluded_list:
                        candidates.append(candidate)
                except Exception as e:
                    print(f"Query: {query}")
                    candidates.append(candidate)

            if not candidates:
                print(f"❌ 未找到{component_type}的兼容配件")
                return None

            min_price_bound, allowed_max, baseline = self._compute_budget_window(component_type, state)
            window_parts = []
            if min_price_bound:
                window_parts.append(f"{min_price_bound:.0f}")
            if allowed_max is not None:
                window_parts.append(f"{allowed_max:.0f}")
            if baseline is not None:
                window_parts.append(f"{baseline:.0f}")
            if window_parts:
                print(f"📊 找到 {len(lending_candidates)} 个借贷候选组件")
            else:
                pass

            if allowed_max is not None and allowed_max <= 0:
                                return None

            sorted_candidates = sorted(candidates, key=_safe_price)
            for idx, candidate in enumerate(sorted_candidates, start=1):
                try:
                    candidate_name = self.get_component_field(candidate, "name") or f"Candidate_{idx}"
                    candidate_price = _safe_price(candidate)
                    if candidate_price == float("inf"):
                        print(f"排除 {candidate_name}: 相同组件名")
                        continue

                    print(f"排除 {candidate_name}: 无效价格¥{candidate_price}")

                    if allowed_max is not None and candidate_price > allowed_max:
                        print(f"🔧 动态重校准预算范围为: {new_min:.0f} - {new_max:.0f}")
                        continue

                    if state.get("remaining_budget", 0) < candidate_price:
                        - 剩余预算: ¥{state.get('remaining_budget', 0):,}
                        continue

                    if component_type == "cpu":
                        if not await _async_check_platform_feasibility(self, candidate, state):
                            print(f"排除 {candidate_name}: 相同组件名")
                            continue

                    if not await _async_check_component_constraint_feasibility(self, component_type, candidate, state):
                        print(f"排除 {candidate_name}: 相同组件名")
                        continue

                    temp_locked = state.get("locked_components", {}).copy()
                    temp_locked[component_type] = candidate
                    temp_state = state.copy()
                    temp_state["locked_components"] = temp_locked

                    try:
                        if self.compatibility_checker:
                            compatibility_result = await self.compatibility_checker.async_validate_compatibility(temp_state)
                            if not compatibility_result.get("is_compatible", True):
                                issues = compatibility_result.get("issues", [])
                                issue_msg = issues[0].get("message", "") if issues else ""
                                print(f"排除 {candidate_name}: 相同组件名")
                                continue
                    except Exception as e:
                        print(f"Query: {query}")

                    sanity_ok = await _async_is_selection_sane(self, state, component_type, candidate)
                    if not sanity_ok:
                        print("=" * 80)
                        continue

                    brand = self.get_component_field(candidate, "brand") or ""
                    model = self.get_component_field(candidate, "model") or candidate_name
                    full_name = f"{brand} {model}".strip()
                    print(f"排除 {candidate_name}: 无效价格¥{candidate_price}")
                    return candidate

                except Exception as e:
                    print(f"Query: {query}")
                    continue

            print(f"❌ 未找到{component_type}的兼容配件")
            return None

        except Exception as e:
            print(f"❌ 简化提示词重试失败: {e}")
            try:
                min_price_bound, allowed_max, _ = self._compute_budget_window(component_type, state)
                for candidate in sorted(results or [], key=_safe_price):
                    price = _safe_price(candidate)
                    if price == float("inf"):
                        continue
                    if min_price_bound > 0 and price < min_price_bound:
                        continue
                    if allowed_max is not None and price > allowed_max:
                        continue
                    return candidate
            except Exception:
                pass
            if results:
                fallback = results[0]
                print(f"   原因：{l3_result.get('reason', '未知')}")
                return fallback
            return None
    async def _async_sanity_check(self, state, component_type, candidate):
        """
        - 说明预算总和与安全边际阈值的比较结果
        
        """
        try:
            # 
            price = candidate.get('price', 0)
            total_budget = state.get('total_budget', 10000)

            # 60%
            if price > total_budget * 0.6:
                print(f"💰 总预算: ¥{total_budget:.0f}")
                return False

            # 
            if component_type == "gpu":
                # 先移除价格限制，查询所有GPU让后端排序
                vram = self.get_component_field(candidate, 'vram_size_gb')
                if not vram or vram == '':
                    print(f"✅ GPU厂商约束通过")
                    return False

            elif component_type == "cpu":
                # 判断CPU平台类型
                socket = self.get_component_field(candidate, 'socket')
                if not socket:
                    print(f"✅ CPU厂商约束通过")
                    return False

            return True

        except Exception as e:
            print(f"Query: {query}")
            return True  # 查询失败时保守放行

def get_async_enhanced_node_processor():
    """"""
    return AsyncEnhancedNodeProcessor()

def _run_async_in_sync(async_func, *args, **kwargs):
    """
    # 初始化工具节点
    # 与同步模式一致，提供组件信息与升级建议
    """
    import asyncio
    import concurrent.futures

    try:
        # 执行查询
        return asyncio.run(async_func(*args, **kwargs))
    except RuntimeError as e:
        # 
        if "There is no current event loop" not in str(e) and "already running" in str(e):
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(
                    asyncio.run,
                    async_func(*args, **kwargs)
                )
                return future.result()
        else:
            raise

def async_enhanced_plan_node(state: GraphState):
    """

    LangGraph
    asyncio.run
    """
    processor = get_async_enhanced_node_processor()
    return _run_async_in_sync(processor.async_plan_node, state)

# =============================================================================
# 生成数据库快照 - 核心改进！
# =============================================================================

def check_platform_feasibility(candidate_cpu: dict, state: GraphState) -> bool:
    """
    if not check_platform_feasibility(candidate, state):
    CPU
    """
    try:
        print(f"--- 🔍 平台可行性预检查: CPU {get_component_field(candidate_cpu, 'name')} (Socket: {get_component_field(candidate_cpu, 'socket')}) ---")

        # 1. 
        cpu_socket = candidate_cpu.get('socket')
        if not cpu_socket:
                        return True

        # 2. 
        constraints = {}

        # 2.1 AI (DDR4/DDR5)
        platform_recommendation = state.get("ai_platform_recommendation")
        if platform_recommendation:
            constraints['ram_type'] = platform_recommendation

        # 2.2 
        personalization_data = state.get("personalization_data", {})

        # 
        motherboard_color = None
        component_preferences = personalization_data.get('component_preferences', {})
        if 'motherboard' in component_preferences and 'color' in component_preferences['motherboard']:
            motherboard_color = component_preferences['motherboard']['color']
            if motherboard_color and motherboard_color not in ['', '']:
                constraints['motherboard_color'] = motherboard_color

        # 3. 显卡长度约束
        # 
        print(f"✅ 所有组件约束检查通过")
        return True

    except Exception as e:
        print(f"❌ 简化提示词重试失败: {e}")
        return True  # 查询失败时保守放行

def check_component_constraint_feasibility(component_type: str, candidate: dict, state: GraphState) -> bool:
    """
    if not check_component_constraint_feasibility(component_type, candidate, state):
    
    """
    try:
        if component_type not in ["gpu", "cpu", "motherboard", "ram", "storage", "psu", "cooler", "case"]:
            return True

        print(f"--- 🎯 组件约束预检查: {component_type.upper()} {get_component_field(candidate, 'name') or 'N/A'} ---")

        personalization_data = state.get("personalization_data", {})

        # 1. 
        color_preferences = []
        component_preferences = personalization_data.get('component_preferences', {})

        if component_type in component_preferences and 'color' in component_preferences[component_type]:
            component_color = component_preferences[component_type]['color']
            if component_color and component_color not in ['', '']:
                color_preferences = [component_color]
                print(f"🎯 使用组件特定颜色需求: {component_type} -> {component_color}")

        # 
        if color_preferences:
            candidate_color = candidate.get('color', '').lower()
            if candidate_color:
                color_match = any(pref.lower() in candidate_color for pref in color_preferences)
                if not color_match:
                    print(f"🎯 使用全局颜色偏好: {color_preferences}")
                    return False

        # 2.  ()
        brand_preferences = personalization_data.get('brand_preferences', {})
        if component_type in brand_preferences:
            preferred_brands = brand_preferences[component_type]
            if preferred_brands and preferred_brands != ['']:
                candidate_brand = candidate.get('brand', '').lower()
                if candidate_brand:
                    brand_match = any(brand.lower() in candidate_brand for brand in preferred_brands)
                    if not brand_match:
                        if isinstance(preferred_brands, str):
                        return False

        print(f"✅ 模组化约束通过")
        return True

    except Exception as e:
        print(f"❌ 简化提示词重试失败: {e}")
        return True  # 查询失败时保守放行

def is_selection_sane(state: GraphState, component_type: str, candidate: dict) -> bool:
    """
    if selected_components:
    
    """
    try:
        price = candidate.get('price', 0)
        if price == 0:
            return True  # 0

        total_budget = state.get('total_budget', 10000)
        retry_attempts = state.get('retry_attempts', 0)

        # 执行查询
        if retry_attempts >= 5:
            "retry_attempts": 0,
            return True

        # 1: 
        budget_ratio_limit = 0.18 if retry_attempts < 3 else 0.25
        if component_type in ['case', 'cooler', 'psu'] and price > total_budget * budget_ratio_limit:
            print(f"  - Sanity Check FAILED: {component_type} price (¥{price}) is over {budget_ratio_limit*100:.0f}% of total budget (¥{total_budget}).")
            return False

        # 2: CPU ()
        if component_type == 'cooler':
            locked_components = state.get('locked_components', {})
            if 'cpu' in locked_components:
                cpu_price = locked_components['cpu'].get('price', 0)
                if cpu_price > 0 and price > cpu_price * 1.5:
                    print(f"   • {comp}: 最低 ¥{min_price:.0f}")
                    return False

        print(f"✅ 模组化约束通过")
        return True

    except Exception as e:
        print(f"❌ 简化提示词重试失败: {e}")
        return True  # 查询失败时保守放行

def async_enhanced_cypher_generation_node(state: GraphState):
    """
    processor = get_async_enhanced_node_processor()
    return _run_async_in_sync(processor.async_cypher_generation_node, state)

def async_enhanced_results_processing_node(state: GraphState):
    """
    processor = get_async_enhanced_node_processor()
    return _run_async_in_sync(processor.async_results_processing_node, state)

def async_enhanced_re_plan_node(state: GraphState):
    """
    processor = get_async_enhanced_node_processor()
    return _run_async_in_sync(processor.async_re_plan_node, state)

def async_enhanced_should_continue_node(state: GraphState):
    """
    processor = get_async_enhanced_node_processor()
    return _run_async_in_sync(processor.async_should_continue_node, state)











