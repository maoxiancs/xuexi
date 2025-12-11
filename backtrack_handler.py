#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
回溯与启发式重规划模块 (Backtracking & Heuristic Re-planning Module)
当系统遇到"死局"时，智能回溯到之前的决策点，修改已选组件，释放资源并重新规划。
"""

from typing import Dict, List, Tuple, Optional
from state import GraphState

# 组件重要性权重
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

# 灵活性影响系数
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

# 平台锁定概念：直接使用插槽接口作为平台标识
# 这样可以适应未来的新处理器，不需要频繁更新平台定义
INTEL_SOCKETS = ["LGA1700", "LGA1200", "LGA1151", "LGA2066", "LGA1851"]  # Intel插槽
AMD_SOCKETS = ["AM4", "AM5", "TR4", "sTRX4", "SP3"]  # AMD插槽

def get_platform_brand(socket: str) -> str:
    """根据插槽判断平台品牌"""
    if socket in INTEL_SOCKETS:
        return "Intel"
    elif socket in AMD_SOCKETS:
        return "AMD"
    else:
        return "Unknown"

def get_current_platform(state: GraphState) -> Optional[str]:
    """
    获取当前配置的平台插槽信息
    
    Args:
        state: 当前图状态
    
    Returns:
        当前平台插槽（如LGA1700、AM5），如果未确定则返回None
    """
    locked_components = state.get("locked_components", {})
    
    # 优先从CPU获取平台信息
    if "cpu" in locked_components:
        cpu_socket = locked_components["cpu"].get("socket")
        if cpu_socket:
            return cpu_socket
    
    # 从主板获取平台信息
    if "motherboard" in locked_components:
        mb_socket = locked_components["motherboard"].get("socket")
        if mb_socket:
            return mb_socket
    
    return None

def would_change_platform(component_type: str, candidate_component: Dict, current_platform: str) -> bool:
    """
    判断选择某个候选组件是否会改变当前平台插槽
    
    Args:
        component_type: 组件类型
        candidate_component: 候选组件
        current_platform: 当前平台插槽（如LGA1700、AM5）
    
    Returns:
        如果会改变平台插槽则返回True
    """
    if component_type not in ["cpu", "motherboard"]:
        return False  # 其他组件不影响平台
    
    candidate_socket = candidate_component.get("socket")
    if not candidate_socket:
        return False  # 无法确定插槽，保守假设不改变
    
    # 直接比较插槽是否相同
    return candidate_socket != current_platform

def calculate_platform_change_penalty(state: GraphState, component_type: str, current_component: Dict, 
                                     candidate_list: List[Dict]) -> float:
    """
    计算平台更换惩罚：如果回溯会导致平台插槽更换，增加额外的成本分
    
    Args:
        state: 当前图状态
        component_type: 组件类型
        current_component: 当前组件
        candidate_list: 候选列表
    
    Returns:
        平台更换惩罚系数（1.0表示无惩罚，>1.0表示有惩罚）
    """
    if component_type not in ["cpu", "motherboard"]:
        return 1.0  # 非平台组件无惩罚
    
    current_platform_socket = get_current_platform(state)
    if not current_platform_socket:
        return 1.0  # 平台未确定，无惩罚
    
    # 检查候选列表中是否有同插槽的更便宜选择
    current_price = current_component.get("price", 0)
    same_socket_options = []
    different_socket_options = []
    
    for candidate in candidate_list:
        if candidate.get("price", 0) < current_price:  # 只考虑更便宜的选项
            if would_change_platform(component_type, candidate, current_platform_socket):
                different_socket_options.append(candidate)
            else:
                same_socket_options.append(candidate)
    
    # 根据平台品牌判断惩罚程度
    current_brand = get_platform_brand(current_platform_socket)
    
    # 分析跨插槽选项的品牌分布
    cross_brand_options = []  # 跨品牌选项（Intel <-> AMD）
    same_brand_different_socket = []  # 同品牌不同插槽
    
    for candidate in different_socket_options:
        candidate_socket = candidate.get("socket", "")
        candidate_brand = get_platform_brand(candidate_socket)
        
        if candidate_brand != current_brand and candidate_brand != "Unknown":
            cross_brand_options.append(candidate)
        else:
            same_brand_different_socket.append(candidate)
    
    # 惩罚策略
    if same_socket_options:
        # 有同插槽选择，跨插槽切换应该被重惩罚
        penalty = 4.0
        print(f"  平台锁定分析 - {component_type.upper()}: 存在{current_platform_socket}同插槽替代方案，"
              f"跨插槽切换惩罚系数={penalty:.1f}")
        return penalty
    elif same_brand_different_socket:
        # 同品牌不同插槽，中等惩罚
        penalty = 2.5
        print(f"  平台锁定分析 - {component_type.upper()}: 存在{current_brand}同品牌不同插槽选择，"
              f"插槽切换惩罚系数={penalty:.1f}")
        return penalty
    elif cross_brand_options:
        # 跨品牌切换，重惩罚
        penalty = 5.0
        print(f"  平台锁定分析 - {component_type.upper()}: 只有跨品牌选择（{current_brand}->其他），"
              f"品牌切换重惩罚系数={penalty:.1f}")
        return penalty
    
    return 1.0  # 无合适的替代方案，无惩罚

def calculate_price_drop_potential(component_type: str, current_component: Dict, candidate_list: List[Dict]) -> float:
    """
    计算组件的价格下降潜力：当前选择与下一个更便宜选项的差价
    
    Args:
        component_type: 组件类型
        current_component: 当前已选择的组件
        candidate_list: 该组件的候选列表
    
    Returns:
        价格差异，如果没有更便宜的选项则返回0
    """
    if not candidate_list:
        return 0.0
    
    current_price = current_component.get("price", 0)
    
    # 寻找比当前价格更便宜的选项
    cheaper_options = [comp for comp in candidate_list if comp.get("price", 0) < current_price]
    
    if not cheaper_options:
        return 0.0
    
    # 选择最接近当前价格但更便宜的选项
    cheaper_options.sort(key=lambda x: x.get("price", 0), reverse=True)
    next_best_price = cheaper_options[0].get("price", 0)
    
    return current_price - next_best_price

def calculate_backtrack_cost(state: GraphState, budget_deficit: float = 0.0) -> List[Tuple[str, float]]:
    """
    启发式回溯成本函数：计算每个已选组件的回溯成本分（增强鲁棒性版本：考虑预算充足性）
    
    成本分公式: Cost = (Flexibility_Impact * 1000) / (Price_Drop_Potential * Budget_Solution_Bonus)
    
    Args:
        state: 当前图状态
        budget_deficit: 预算不足金额，用于计算预算充足性
    
    Returns:
        [(component_type, cost_score), ...] 按成本分排序（低到高）
    """
    # 安全检查
    if not isinstance(state, dict):
        print("回溯成本计算错误：状态不是字典")
        return []
    
    locked_components = state.get("locked_components", {})
    if not locked_components or not isinstance(locked_components, dict):
        print("回溯成本计算：没有已锁定的组件")
        return []
    
    cost_scores = []
    candidate_lists = state.get("candidate_lists", {})
    
    # 安全的预算赤字处理
    try:
        budget_deficit = safe_float_conversion(budget_deficit, 0.0)
    except Exception as e:
        print(f"预算赤字转换错误: {e}")
        budget_deficit = 0.0
    
    for component_type, current_component in locked_components.items():
        # 验证组件数据的有效性
        if not validate_component_data(current_component):
            print(f"跳过无效组件数据: {component_type}")
            continue
        
        try:
            importance_weight = COMPONENT_IMPORTANCE_WEIGHTS.get(component_type, 1.0)
            flexibility_impact = FLEXIBILITY_IMPACT.get(component_type, 1.0)
            
            candidate_list = candidate_lists.get(component_type, [])
            if not isinstance(candidate_list, list):
                candidate_list = []
            
            price_drop_potential = calculate_price_drop_potential(
                component_type, current_component, candidate_list
            )
            
            if price_drop_potential <= 0:
                continue
                
            # 预算解决方案奖励
            budget_solution_bonus = 1.0
            if budget_deficit > 0:
                try:
                    if price_drop_potential >= budget_deficit:
                        # 如果降价能完全解决问题，给予巨大奖励
                        budget_solution_bonus = 5.0  
                        print(f"  预算解决方案 - {component_type.upper()}: 降价Y{price_drop_potential:.0f}能解决Y{budget_deficit:.0f}的缺口，奖励系数={budget_solution_bonus}")
                    else:
                        # 不能完全解决，奖励打折扣
                        ratio = price_drop_potential / budget_deficit if budget_deficit > 0 else 0
                        budget_solution_bonus = max(0.1, ratio * 0.5)  # 最低0.1，最高0.5
                        print(f"  预算解决方案 - {component_type.upper()}: 降价Y{price_drop_potential:.0f}不足以解决Y{budget_deficit:.0f}的缺口，奖励系数={budget_solution_bonus:.2f}")
                except (ValueError, TypeError, ZeroDivisionError):
                    budget_solution_bonus = 1.0

            # 平台锁定惩罚
            try:
                platform_penalty = calculate_platform_change_penalty(state, component_type, current_component, candidate_list)
            except Exception as e:
                print(f"平台惩罚计算错误 - {component_type}: {e}")
                platform_penalty = 1.0

            # 新的成本计算公式，增加安全除零处理
            try:
                denominator = price_drop_potential * budget_solution_bonus
                if denominator <= 0:
                    denominator = 0.001  # 避免除零
                final_cost_score = (flexibility_impact * platform_penalty * 1000) / denominator
            except (ValueError, TypeError, ZeroDivisionError):
                final_cost_score = float('inf')  # 计算错误时设为无穷大，优先级最低

            # 失败关联性惩罚: 如果某个组件的失败很可能由另一个组件导致，则大幅降低"罪魁祸首"的回溯成本
            failure_source = state.get('failure_source', '')
            if (failure_source == 'ram' and component_type == 'motherboard') or \
               (failure_source == 'cooler' and component_type == 'cpu') or \
               (failure_source == 'motherboard' and component_type == 'cpu'):
                final_cost_score *= 0.01  # 成本分乘以一个极小值，使其成为最优先的回溯目标
                print(f"  关联性惩罚 - {component_type.upper()}: 因{failure_source}选择失败，此组件嫌疑重大，成本分x0.01")

            cost_scores.append((component_type, final_cost_score))
            
            print(f"回溯成本分析 - {component_type.upper()}: 降价潜力=Y{price_drop_potential:.0f}, 灵活性影响={flexibility_impact}, "
                  f"预算奖励={budget_solution_bonus:.2f}, 平台惩罚={platform_penalty:.2f}, 最终成本分={final_cost_score:.1f}")
        
        except Exception as e:
            print(f"组件 {component_type} 成本计算异常: {e}")
            continue  # 跳过异常组件
    
    # 安全排序，处理无穷大值
    try:
        cost_scores.sort(key=lambda x: x[1] if x[1] != float('inf') else float('inf'))
    except Exception as e:
        print(f"成本排序错误: {e}")
        # 降级处理：仅保留有效的成本分
        valid_scores = [(name, score) for name, score in cost_scores if isinstance(score, (int, float)) and score != float('inf')]
        cost_scores = sorted(valid_scores, key=lambda x: x[1])
    
    return cost_scores

def find_best_backtrack_target(state: GraphState, budget_deficit: float = 0.0) -> Optional[str]:
    """
    找到最佳的回溯目标组件 (V5: 增强鲁棒性处理)
    """
    # 检查是否存在由兼容性检查器指定的"罪魁祸首"
    culprit = state.get("backtrack_culprit")
    if culprit:
        # 验证culprit是否在locked_components中
        locked_components = state.get("locked_components", {})
        if culprit in locked_components:
            print(f"=== 回溯决策：优先处理指定的冲突源 ===")
            print(f"选择回溯组件：{culprit.upper()} (由兼容性分析指定)")
            # 清除标记，避免在后续回溯中被错误使用
            state["backtrack_culprit"] = None
            return culprit
        else:
            print(f"警告：指定的冲突源 {culprit} 不在已锁定组件中，忽略该指定")
            state["backtrack_culprit"] = None

    # 如果没有指定冲突源，则使用成本计算
    print(f"=== 回溯目标分析 (基于成本) ===")
    
    # 安全检查：确保有locked_components
    locked_components = state.get("locked_components", {})
    if not locked_components:
        print("警告：没有已锁定的组件可供回溯")
        return None
    
    cost_scores = calculate_backtrack_cost(state, budget_deficit)
    
    if not cost_scores:
        print("警告：没有找到可以回溯的组件")
        # 作为最后的尝试，返回component_plan中最后一个已锁定的组件
        component_plan = state.get("component_plan", [])
        if component_plan:
            for component_type in reversed(component_plan):
                if component_type in locked_components:
                    print(f"最后尝试：回溯到最近锁定的组件 {component_type.upper()}")
                    return component_type
        return None
    
    best_target = cost_scores[0][0]
    print(f"=== 回溯决策 (基于成本) ===")
    print(f"选择回溯组件：{best_target.upper()}")
    return best_target

def initiate_backtracking(state: GraphState, failed_component_type: str, budget_deficit: float = 0.0) -> GraphState:
    """
    启动回溯流程（增强版：级联清空 + 上下文重置 + 鲁棒性处理）
    
    Args:
        state: 当前图状态
        failed_component_type: 失败的组件类型
        budget_deficit: 预算不足金额（用于预算超支场景）
    
    Returns:
        更新后的状态
    """
    print(f"=== 启动智能回溯流程 ===")
    if budget_deficit > 0:
        print(f"触发原因：预算超支 Y{budget_deficit:.0f}")
    else:
        print(f"触发原因：{failed_component_type} 组件选择失败")
    
    # 安全检查：验证必要的状态字段
    if not isinstance(state, dict):
        print("错误：状态不是有效的字典对象")
        return create_safe_failure_state(state, "状态对象无效")
    
    component_plan = state.get("component_plan", [])
    if not component_plan:
        print("错误：component_plan为空或不存在")
        return create_safe_failure_state(state, "组件计划为空")
    
    locked_components = state.get("locked_components", {})
    if not locked_components:
        print("警告：没有已锁定的组件，无法执行回溯")
        return create_safe_failure_state(state, "没有已锁定组件")
    
    # 防止无限回溯
    backtrack_depth = state.get("backtrack_depth", 0)
    if backtrack_depth >= 3:  # 最多回溯3层
        print("达到最大回溯深度，停止回溯")
        return create_safe_failure_state(state, "达到最大回溯深度")
    
    # 安全的预算不足处理
    try:
        budget_deficit = safe_float_conversion(budget_deficit, 0.0)
    except Exception as e:
        print(f"预算不足数值转换错误: {e}")
        budget_deficit = 0.0
    
    # 记录失败的源头，用于关联性分析
    state['failure_source'] = failed_component_type
    
    # 找到最佳回溯目标
    backtrack_target = find_best_backtrack_target(state, budget_deficit)
    if not backtrack_target:
        print("找不到合适的回溯目标")
        return create_safe_failure_state(state, "无法找到回溯目标")
    
    # 找到回溯目标在组件计划中的索引
    try:
        backtrack_index = component_plan.index(backtrack_target)
    except ValueError:
        print(f"错误：组件 {backtrack_target} 不在组件计划中")
        # 尝试降级处理：找到最后一个可用的组件进行回溯
        fallback_target = None
        for i, comp_type in enumerate(component_plan):
            if comp_type in locked_components:
                fallback_target = comp_type
                backtrack_index = i
        
        if fallback_target:
            print(f"降级处理：回溯到 {fallback_target.upper()}")
            backtrack_target = fallback_target
        else:
            return create_safe_failure_state(state, "组件计划索引错误")
    
    # === 级联清空机制 ===
    locked_components = state["locked_components"].copy()
    backtrack_excluded = state.get("backtrack_excluded", {})
    
    total_released_budget = 0.0
    
    print(f"=== 级联清空：从索引 {backtrack_index} ({backtrack_target.upper()}) 开始清空所有后续组件 ===")
    
    # 遍历从回溯目标开始的所有组件
    for i in range(backtrack_index, len(component_plan)):
        component_type = component_plan[i]
        
        if component_type in locked_components:
            removed_component = locked_components.pop(component_type)
            removed_price = removed_component.get("price", 0)
            total_released_budget += removed_price
            
            # 将被移除的组件加入排除列表（仅回溯目标）
            if component_type == backtrack_target:
                if component_type not in backtrack_excluded:
                    backtrack_excluded[component_type] = []
                # 避免重复添加
                if removed_component not in backtrack_excluded[component_type]:
                    backtrack_excluded[component_type].append(removed_component)
                print(f"  - 目标移除并拉黑：{component_type.upper()} ({removed_component.get('brand', '')} "
                      f"{removed_component.get('name', '') or removed_component.get('model', '')}) - Y{removed_price}")
            else:
                print(f"  - 级联移除：{component_type.upper()} ({removed_component.get('brand', '')} "
                      f"{removed_component.get('name', '') or removed_component.get('model', '')}) - Y{removed_price} - 可重新选择")

    # 重新计算预算
    new_remaining_budget = state["remaining_budget"] + total_released_budget
    new_current_spent = state["current_spent"] - total_released_budget
    
    print(f"=== 级联清空结果 ===")
    print(f"  - 释放总预算：Y{total_released_budget:.0f}")
    print(f"  - 新剩余预算：Y{new_remaining_budget:.0f}")
    print(f"  - 重置到步骤：{backtrack_index} ({component_plan[backtrack_index].upper()})")
    
    # === 上下文重置机制 ===
    print(f"=== 上下文重置：清理所有临时状态 ===")
    
    state.update({
        "locked_components": locked_components,
        "current_step_index": backtrack_index,
        "remaining_budget": new_remaining_budget,
        "current_spent": new_current_spent,
        "is_backtracking": True,
        "backtrack_excluded": backtrack_excluded,
        "backtrack_depth": backtrack_depth + 1,
        "retry_attempts": 0,
        "compatibility_failure_count": 0,
        "budget_mode": "strict_economy",
        "crisis_mode": True, # 进入危机模式
        "next_step": "continue"
    })
    
    print(f"  - retry_attempts: 0")
    print(f"  - compatibility_failure_count: 0")
    print(f"  - budget_mode: strict_economy")
    print(f"  - crisis_mode: True")
    print(f"  - backtrack_depth: {state['backtrack_depth']}")
    
    print(f"=== 智能回溯流程完成，准备重新规划 ===")
    
    return state

def get_filtered_candidates(component_type: str, candidate_list: List[Dict], 
                          excluded_list: List[Dict]) -> List[Dict]:
    """
    获取过滤掉已排除选项的候选列表
    
    Args:
        component_type: 组件类型
        candidate_list: 原始候选列表
        excluded_list: 需要排除的选项列表
    
    Returns:
        过滤后的候选列表
    """
    if not excluded_list:
        return candidate_list
    
    # 构建排除的价格集合，用于快速匹配
    excluded_prices = {comp.get("price", 0) for comp in excluded_list}
    excluded_names = {(comp.get("brand", ""), comp.get("name", "")) for comp in excluded_list}
    
    filtered_candidates = []
    for candidate in candidate_list:
        candidate_price = candidate.get("price", 0)
        candidate_name = (candidate.get("brand", ""), candidate.get("name", ""))
        
        # 如果价格和名称都不在排除列表中，则保留
        if candidate_price not in excluded_prices and candidate_name not in excluded_names:
            filtered_candidates.append(candidate)
    
    print(f"候选过滤：{component_type} 原有{len(candidate_list)}个选项，排除{len(excluded_list)}个，"
          f"剩余{len(filtered_candidates)}个")
    
    return filtered_candidates

def create_safe_failure_state(state: GraphState, error_reason: str) -> GraphState:
    """
    创建安全的失败状态，确保系统能够优雅地处理错误
    
    Args:
        state: 当前状态
        error_reason: 失败原因
    
    Returns:
        安全的失败状态
    """
    print(f"=== 创建安全失败状态 ===")
    print(f"失败原因: {error_reason}")
    
    # 确保状态是字典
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

def validate_component_data(component_data):
    """
    验证组件数据的有效性
    
    Args:
        component_data: 组件数据字典
    
    Returns:
        bool: 数据是否有效
    """
    if not isinstance(component_data, dict):
        return False
    
    # 检查必要的字段
    required_fields = ["name", "price"]
    for field in required_fields:
        if field not in component_data:
            return False
        
        # 价格必须是有效数字
        if field == "price":
            try:
                price = float(component_data[field])
                if price <= 0:
                    return False
            except (ValueError, TypeError):
                return False
    
    return True