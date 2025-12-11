#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
异步回溯与启发式重规划模块 (Async Backtracking & Heuristic Re-planning Module)
当系统遇到"死局"时，智能回溯到之前的决策点，修改已选组件，释放资源并重新规划。
完全异步实现，移除同步依赖。
"""

from typing import Dict, List, Tuple, Optional, Any
from state import GraphState
import asyncio

# 组件重要性权重（复制自原版本）
COMPONENT_IMPORTANCE_WEIGHTS = {
    "gpu": 3.0,      # 核心性能件，权重最高
    "cpu": 3.0,      # 核心性能件，权重最高
    "motherboard": 2.0,  # 平台件，权重中等
    "ram": 1.0,      # 功能件，权重低
    "storage": 1.0,  # 功能件，权重低
    "psu": 1.0,      # 功能件，权重低
    "cooler": 1.0,   # 功能件，权重低
    "case": 1.0      # 外观件，权重低
}

# 灵活性影响系数（复制自原版本）
FLEXIBILITY_IMPACT = {
    "cpu": 5.0,        # 降级CPU会改变平台，影响巨大
    "motherboard": 5.0, # 降级主板会改变平台，影响巨大
    "gpu": 5.0,        # 对于AI/游戏等场景，GPU同样是核心，影响巨大
    "ram": 2.0,        # 内存容量和频率也较为重要
    "storage": 1.0,    # 独立组件，影响小
    "psu": 1.0,        # 独立组件，影响小
    "cooler": 1.0,     # 独立组件，影响小
    "case": 1.0        # 独立组件，影响小
}

def create_safe_failure_state(state: Any, error_reason: str = "未知错误") -> Dict:
    """
    创建一个安全的失败状态，确保系统能够优雅退出
    完全对标同步版本
    """
    print(f"=== 创建安全失败状态: {error_reason} ===")

    # 如果状态不是字典，创建一个新的空字典
    if not isinstance(state, dict):
        state = {}

    # 保留基本字段，设置安全默认值
    safe_state = {
        "next_step": "finish",
        "current_step_index": state.get("current_step_index", 0),
        "component_plan": state.get("component_plan", []),
        "locked_components": state.get("locked_components", {}),
        "remaining_budget": state.get("remaining_budget", 0.0),
        "current_spent": state.get("current_spent", 0.0),
        "total_budget": state.get("total_budget", 0.0),
        "user_requirements": state.get("user_requirements", {}),
        "is_backtracking": False,
        "backtrack_excluded": state.get("backtrack_excluded", {}),
        "backtrack_depth": state.get("backtrack_depth", 0),
        "error_message": f"系统错误: {error_reason}",
        "failure_reason": error_reason,
        "system_status": "failed"
    }

    # 尝试保留其他非关键字段
    for key, value in state.items():
        if key not in safe_state:
            try:
                safe_state[key] = value
            except Exception:
                pass  # 忽略无法复制的字段

    print(f"已创建安全失败状态，系统将优雅退出")
    return safe_state

def safe_float_conversion(value, default=0.0):
    """
    安全的浮点数转换函数

    Args:
        value: 待转换的值
        default: 默认值

    Returns:
        转换后的浮点数或默认值
    """
    if value is None:
        return default

    try:
        return float(value)
    except (ValueError, TypeError):
        return default

class AsyncBacktrackHandler:
    """异步回溯处理器"""

    def __init__(self, async_manager):
        self.async_manager = async_manager

    def _get_neo4j_label(self, comp_type: str) -> str:
        """
        将组件类型映射到正确的Neo4j标签

        Args:
            comp_type: 组件类型（如 'cpu', 'motherboard', 'gpu' 等）

        Returns:
            正确的Neo4j标签名称
        """
        label_mapping = {
            'cpu': 'CPU',
            'motherboard': 'Motherboard',
            'gpu': 'GPU',
            'ram': 'Ram',
            'storage': 'Storage',
            'psu': 'PowerSupply',
            'case': 'Case',
            'cooler': 'Cooler'
        }
        return label_mapping.get(comp_type.lower(), comp_type.capitalize())

    async def async_initiate_backtracking(self, state: GraphState, failed_component_type: str, budget_deficit: float = 0) -> GraphState:
        """
        异步版本的回溯启动函数
        完全对标同步版本 backtrack_handler.py 的 initiate_backtracking 函数
        """
        print(f"🔄 === 启动异步智能回溯：{failed_component_type} (预算缺口: ¥{budget_deficit:.0f}) ===")

        try:
            # === 重要：添加递归深度检查（同步版本第392-395行）===
            backtrack_depth = state.get("backtrack_depth", 0)
            if backtrack_depth >= 3:  # 最多回溯3层
                print("❌ 达到最大回溯深度(3层)，停止回溯")
                return create_safe_failure_state(state, "达到最大回溯深度")

            # 安全检查：验证必要的状态字段
            if not isinstance(state, dict):
                print("❌ 错误：状态不是有效的字典对象")
                return create_safe_failure_state(state, "状态对象无效")

            component_plan = state.get("component_plan", [])
            if not component_plan:
                print("❌ 错误：component_plan为空或不存在")
                return create_safe_failure_state(state, "组件计划为空")

            locked_components = state.get("locked_components", {})
            if not locked_components:
                print("⚠️ 警告：没有已锁定的组件，无法执行回溯")
                return create_safe_failure_state(state, "没有已锁定组件")

            # 安全的预算不足处理
            try:
                budget_deficit = safe_float_conversion(budget_deficit, 0.0)
            except Exception as e:
                print(f"⚠️ 预算不足数值转换错误: {e}")
                budget_deficit = 0.0

            # 记录失败的源头，用于关联性分析
            state['failure_source'] = failed_component_type

            # 异步查找最佳回溯目标
            backtrack_target = await self._async_find_best_backtrack_target(state, failed_component_type, budget_deficit)

            if not backtrack_target:
                print("❌ 未找到合适的回溯目标，结束流程")
                return create_safe_failure_state(state, "无法找到回溯目标")

            print(f"🎯 选择回溯目标: {backtrack_target['component']}")

            # 异步执行回溯操作
            updated_state = await self._async_execute_backtrack_operation(state, backtrack_target, failed_component_type)

            return updated_state

        except Exception as e:
            print(f"❌ 异步回溯失败: {e}")
            return create_safe_failure_state(state, f"回溯执行失败: {str(e)}")

    async def _async_find_best_backtrack_target(self, state: GraphState, failed_component: str, budget_deficit: float) -> Optional[Dict]:
        """异步寻找最佳回溯目标"""
        try:
            locked_components = state.get("locked_components", {})
            component_budgets = state.get("component_budgets", {})

            candidates = []

            # 并发评估所有可能的回溯候选组件
            tasks = []
            for comp_type, component in locked_components.items():
                if comp_type != failed_component:
                    task = self._async_evaluate_backtrack_candidate(
                        comp_type, component, state, budget_deficit
                    )
                    tasks.append((comp_type, task))

            # 等待所有评估完成
            results = await asyncio.gather(*[task for _, task in tasks], return_exceptions=True)

            # 收集有效候选
            for (comp_type, _), result in zip(tasks, results):
                if isinstance(result, dict) and result.get("viable"):
                    candidates.append({
                        "component": comp_type,
                        "score": result.get("score", 0),
                        "potential_savings": result.get("potential_savings", 0),
                        "replacement_options": result.get("replacement_options", 0)
                    })

            if not candidates:
                return None

            # 选择最佳候选（按评分排序）
            candidates.sort(key=lambda x: x["score"], reverse=True)
            return candidates[0]

        except Exception as e:
            print(f"⚠️ 异步寻找回溯目标失败: {e}")
            return None

    async def _async_evaluate_backtrack_candidate(self, comp_type: str, component: dict, state: GraphState, budget_deficit: float) -> dict:
        """异步评估回溯候选组件"""
        try:
            current_price = component.get("price")

            # 确保 current_price 不是 None
            if current_price is None:
                print(f"⚠️ {comp_type} 组件价格为空，跳过评估")
                return {"viable": False, "score": 0}

            current_price = float(current_price)

            # 异步查询更便宜的替代品数量
            neo4j_label = self._get_neo4j_label(comp_type)
            query = f"""
                MATCH (n:{neo4j_label})
                WHERE n.price IS NOT NULL AND n.price < {current_price * 0.8}
                RETURN count(n) as cheaper_count, min(n.price) as min_price
            """
            result = await self.async_manager.async_execute_neo4j_query(query, {})

            if result and len(result) > 0:
                cheaper_count = result[0].get("cheaper_count", 0)
                min_price = result[0].get("min_price")

                # 确保 min_price 不是 None
                if min_price is None:
                    min_price = 0

                if cheaper_count > 0 and min_price > 0:
                    potential_savings = current_price - min_price
                    importance_weight = COMPONENT_IMPORTANCE_WEIGHTS.get(comp_type, 1.0)
                    flexibility_impact = FLEXIBILITY_IMPACT.get(comp_type, 1.0)

                    # 计算回溯评分（越高越适合回溯）
                    score = (potential_savings / importance_weight) * (1.0 / flexibility_impact)

                    return {
                        "viable": potential_savings >= budget_deficit * 0.5,  # 至少能解决50%的预算缺口
                        "score": score,
                        "potential_savings": potential_savings,
                        "replacement_options": cheaper_count
                    }

            return {"viable": False, "score": 0}

        except Exception as e:
            print(f"⚠️ 评估{comp_type}回溯候选失败: {e}")
            return {"viable": False, "score": 0}

    async def _async_execute_backtrack_operation(self, state: GraphState, backtrack_target: dict, failed_component: str) -> GraphState:
        """异步执行回溯操作 - 实现级联清空逻辑（完全对标同步版本）"""
        try:
            target_component = backtrack_target["component"]
            component_plan = state.get("component_plan", [])
            locked_components = state.get("locked_components", {}).copy()

            # 找到目标组件在计划中的位置
            backtrack_index = -1
            if target_component in component_plan:
                backtrack_index = component_plan.index(target_component)

            if backtrack_index == -1:
                print(f"⚠️ 无法在组件计划中找到 {target_component}")
                return create_safe_failure_state(state, f"组件{target_component}不在计划中")

            print(f"🔄 执行异步回溯操作: 从 {target_component} 开始级联清空")

            # 计算释放的总预算
            total_released_budget = 0.0
            components_to_remove = []

            # 级联清空：从目标组件开始，清空所有后续组件
            for i in range(backtrack_index, len(component_plan)):
                comp_type = component_plan[i]
                if comp_type in locked_components and locked_components[comp_type]:
                    removed_component = locked_components[comp_type]
                    removed_price = float(removed_component.get("price", 0))
                    total_released_budget += removed_price
                    components_to_remove.append((comp_type, removed_component, removed_price))

            # 执行级联清空
            backtrack_excluded = state.get("backtrack_excluded", {})
            for comp_type, removed_component, removed_price in components_to_remove:
                # 从locked_components中移除
                del locked_components[comp_type]

                # 如果是目标组件，加入排除列表（重要：防止再次选择相同组件）
                if comp_type == target_component:
                    if comp_type not in backtrack_excluded:
                        backtrack_excluded[comp_type] = []
                    # 避免重复添加
                    if removed_component not in backtrack_excluded[comp_type]:
                        backtrack_excluded[comp_type].append(removed_component)
                    print(f"  - 目标移除并拉黑：{comp_type.upper()} - ¥{removed_price:.0f}")
                else:
                    print(f"  - 级联移除：{comp_type.upper()} - ¥{removed_price:.0f}")

            # 重新计算预算
            new_remaining_budget = state["remaining_budget"] + total_released_budget
            new_current_spent = state["current_spent"] - total_released_budget

            # 获取当前回溯深度
            current_backtrack_depth = state.get("backtrack_depth", 0)

            print(f"✅ 异步回溯成功: {target_component} 节省 ¥{total_released_budget:.0f}")

            # 将释放的预算分配给失败的组件 - 修复预算更新机制
            if failed_component in state.get('component_budgets', {}):
                old_budget = state['component_budgets'][failed_component].get('ideal', 0)
                new_budget = old_budget + total_released_budget
                state['component_budgets'][failed_component]['ideal'] = new_budget
                state['component_budgets'][failed_component]['min'] = new_budget * 0.8
                state['component_budgets'][failed_component]['max'] = new_budget * 1.1
                print(f"🎯 {failed_component} 预算增加到 ¥{new_budget:.0f} (从¥{old_budget:.0f}增加¥{total_released_budget:.0f})")
            else:
                print(f"⚠️ 警告：{failed_component} 不在component_budgets中，无法更新预算")

            # === 上下文重置机制（对标同步版本第471-493行）===
            print(f"=== 上下文重置：清理所有临时状态 ===")

            # 更新状态（完全对标同步版本）
            state.update({
                "locked_components": locked_components,
                "current_step_index": backtrack_index,
                "remaining_budget": new_remaining_budget,
                "current_spent": new_current_spent,
                "is_backtracking": True,
                "backtrack_excluded": backtrack_excluded,
                "backtrack_depth": current_backtrack_depth + 1,  # 重要：增加回溯深度
                "retry_attempts": 0,
                "compatibility_failure_count": 0,
                "budget_mode": "strict_economy",
                "crisis_mode": True,  # 进入危机模式
                "next_step": "continue"
            })

            print(f"  - retry_attempts: 0")
            print(f"  - compatibility_failure_count: 0")
            print(f"  - budget_mode: strict_economy")
            print(f"  - crisis_mode: True")
            print(f"  - backtrack_depth: {state['backtrack_depth']}")

            print(f"=== 智能回溯流程完成，准备重新规划 ===")

            return state

        except Exception as e:
            print(f"❌ 异步回溯操作失败: {e}")
            return create_safe_failure_state(state, f"回溯操作失败: {str(e)}")

# 创建全局异步回溯处理器实例的工厂函数
def create_async_backtrack_handler(async_manager):
    """创建异步回溯处理器实例"""
    return AsyncBacktrackHandler(async_manager)