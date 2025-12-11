from state import GraphState
from typing import Optional, List
from langchain_core.messages import AIMessage
from cache_manager import cache_manager
from budget_planner import (
    analyze_user_request, 
    calculate_component_budgets, 
    generate_budget_plan_summary,
    get_component_budget_range,
    calculate_budget_pressure,
    reallocate_budget_after_purchase,
    get_database_snapshot
)
from compatibility_checker import compatibility_checker
from backtrack_handler import initiate_backtracking, get_filtered_candidates
import json
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field
from langgraph.prebuilt import ToolNode
# --- 修改：导入两个LLM实例 ---
from tools import execute_query, get_component_info, find_all_possible_upgrades, get_thinking_llm, get_structured_llm
import re

LABEL_MAPPING = {
    "gpu": "GPU", "cpu": "CPU", "motherboard": "Motherboard",
    "ram": "Ram", "storage": "Storage", "case": "Case",
    "cooler": "Cooler", "psu": "PowerSupply", "ssd": "Storage"
}

def get_component_field(component, field_name):
    """
    🔧 鲁棒的组件字段访问函数
    处理不同组件类型的字段名差异，确保兼容性
    
    Args:
        component: 组件数据字典
        field_name: 逻辑字段名 ('name', 'wifi', 'model')
    
    Returns:
        字段值或默认值
    """
    if not component or not isinstance(component, dict):
        return None
        
    # 字段名映射表：逻辑字段名 -> 实际数据库字段名的可能性
    field_mappings = {
        'name': ['name', 'model', 'series'],  # 组件名称的可能字段
        'wifi': ['WIFI', 'wifi'],              # WiFi字段的可能名称
        'model': ['model', 'name'],            # 型号字段
        'series': ['series'],                  # 系列字段
        'brand': ['brand'],                    # 品牌字段
        'price': ['price'],                    # 价格字段
        'socket': ['socket'],                  # 插槽字段
        'ram_type': ['ram_type'],              # 内存类型
        'form_factor': ['form_factor'],        # 板型
        'tdp_watt': ['tdp_watt'],             # 功耗
        'length_mm': ['length_mm'],            # 长度
        'supported_sockets': ['supported_sockets'],  # 支持的插槽
        'type': ['type'],                      # 类型
        'wattage': ['wattage'],               # 功率
        'modularity': ['modularity'],          # 模组化
        'vram_size_gb': ['vram_size_gb'],     # 显存大小
        'chip': ['chip'],                     # GPU芯片
        'capacity_gb': ['capacity_gb'],       # 容量
        'interface': ['interface'],           # 接口
        'ram_type_supported': ['ram_type_supported'], # 主板支持的内存类型
        'supported_form_factors': ['supported_form_factors'], # 支持的板型
    }
    
    # 获取字段映射候选项
    candidates = field_mappings.get(field_name, [field_name])
    
    # 按优先级尝试获取字段值
    for candidate in candidates:
        if candidate in component:
            value = component[candidate]
            if value is not None and value != '':
                return value
    
    # 特殊处理：WiFi字段的默认值
    if field_name == 'wifi':
        return '无'
    
    # 其他字段返回None或空字符串
    return None

def check_platform_feasibility(candidate_cpu: dict, state: GraphState) -> bool:
    """
    🔧 增强版平台可行性预检查
    在锁定CPU前，预检查是否存在满足所有硬性约束的兼容主板和其他组件
    支持多种个性化约束：颜色、品牌偏好、特殊功能等
    """
    print(f"--- 🔍 平台可行性预检查: CPU {get_component_field(candidate_cpu, 'name')} (Socket: {get_component_field(candidate_cpu, 'socket')}) ---")
    
    # 1. 提取关键平台信息
    cpu_socket = candidate_cpu.get('socket')
    if not cpu_socket:
        print("⚠️ CPU插槽信息缺失，暂时放行")
        return True
    
    # 2. 收集所有约束条件
    constraints = {}
    
    # 2.1 AI平台推荐 (DDR4/DDR5)
    platform_recommendation = state.get("ai_platform_recommendation")
    if platform_recommendation:
        constraints['ram_type'] = platform_recommendation
        
    # 2.2 用户个性化需求
    personalization_data = state.get("personalization_data", {})
    
    # 🔧 修复：正确提取主板颜色偏好 - 优先使用组件特定颜色需求
    motherboard_color = None
    
    # 方法1：检查组件特定颜色需求（推荐）
    component_preferences = personalization_data.get('component_preferences', {})
    if 'motherboard' in component_preferences and 'color' in component_preferences['motherboard']:
        motherboard_color = component_preferences['motherboard']['color']
        print(f"🎯 找到主板特定颜色需求: {motherboard_color}")
    
    # 方法2：如果没有组件特定需求，检查全局颜色偏好
    if not motherboard_color:
        color_preferences = personalization_data.get('color_preferences', [])
        if isinstance(color_preferences, list) and color_preferences:
            motherboard_color = color_preferences[0]  # 使用第一个颜色
            print(f"🎯 使用全局颜色偏好作为主板颜色: {motherboard_color}")
    
    # 设置颜色约束（仅当找到有效颜色时）
    if motherboard_color and motherboard_color not in ['不限', '']:
        constraints['colors'] = [motherboard_color]
        print(f"🎯 设置主板颜色约束: {motherboard_color}")
        
    # 品牌偏好（针对主板） - 修复：处理字符串和列表两种格式
    brand_preferences = personalization_data.get('brand_requirements', {})
    motherboard_brands = brand_preferences.get('motherboard', [])
    # 确保品牌列表格式正确
    if isinstance(motherboard_brands, str):
        motherboard_brands = [motherboard_brands]
    if motherboard_brands:
        constraints['motherboard_brands'] = motherboard_brands
        
    # 特殊功能要求 - 修复：处理列表和字典两种格式
    special_features = personalization_data.get('special_features', {})
    if isinstance(special_features, dict) and special_features.get('wifi'):
        constraints['wifi'] = True
    elif isinstance(special_features, list) and 'wifi' in [f.lower() for f in special_features if isinstance(f, str)]:
        constraints['wifi'] = True
        
    # 2.3 旧版本个性化字段兼容
    if not constraints.get('colors'):
        color_prefs = state.get("color_preferences", [])
        if color_prefs:
            constraints['colors'] = color_prefs
            
    if not constraints.get('motherboard_brands'):
        brand_prefs = state.get("brand_preferences", {})
        mb_brands = brand_prefs.get("motherboard", [])
        if mb_brands:
            constraints['motherboard_brands'] = mb_brands
    
    print(f"📋 检测到的约束条件: {constraints}")
    
    # 3. 构建主板存在性检查查询
    query = f"MATCH (n:Motherboard) WHERE n.socket = '{cpu_socket}'"
    
    # 3.1 内存类型约束
    if constraints.get('ram_type'):
        if constraints['ram_type'] == "DDR5":
            query += " AND n.ram_type_supported = 'DDR5'"
        elif constraints['ram_type'] == "DDR4":
            query += " AND n.ram_type_supported = 'DDR4'"
    
    # 3.2 颜色约束
    if constraints.get('colors'):
        color_conditions = " OR ".join([f"n.color = '{color}'" for color in constraints['colors']])
        query += f" AND ({color_conditions})"
    
    # 3.3 品牌约束
    if constraints.get('motherboard_brands'):
        brand_conditions = " OR ".join([f"n.brand = '{brand}'" for brand in constraints['motherboard_brands']])
        query += f" AND ({brand_conditions})"
    
    # 3.4 WiFi功能约束
    if constraints.get('wifi'):
        wifi_requirement = constraints['wifi']
        if wifi_requirement == 'WIFI6':
            # 精确匹配WIFI6
            query += " AND n.WIFI = 'WIFI6'"
        elif wifi_requirement == 'WIFI7':
            # 精确匹配WIFI7
            query += " AND n.WIFI = 'WIFI7'"
        else:
            # 通用WiFi需求，匹配所有以WIFI开头且不为"无"的值
            query += " AND (n.WIFI IS NOT NULL AND n.WIFI <> '无' AND n.WIFI STARTS WITH 'WIFI')"
    
    query += " RETURN count(n) > 0 AS platform_is_viable"
    
    print(f"🔍 预检查查询: {query}")
    
    # 4. 执行查询并返回结果
    try:
        result = execute_query(query, {})
        if result and result[0]['platform_is_viable']:
            print("✅ 平台预检查通过: 存在满足所有约束的兼容主板")
            return True
        else:
            constraint_desc = f"Socket={cpu_socket}"
            if constraints.get('ram_type'):
                constraint_desc += f", Platform={constraints['ram_type']}"
            if constraints.get('colors'):
                constraint_desc += f", Color={'/'.join(constraints['colors'])}"
            if constraints.get('motherboard_brands'):
                constraint_desc += f", Brand={'/'.join(constraints['motherboard_brands'])}"
            if constraints.get('wifi'):
                constraint_desc += f", WiFi=Required"
            
            print(f"❌ 平台预检查失败: 找不到满足约束的主板 ({constraint_desc})")
            return False
    except Exception as e:
        print(f"⚠️ 平台可行性预检查查询失败: {e}")
        return True  # 查询失败时保守放行

def check_component_constraint_feasibility(component_type: str, candidate: dict, state: GraphState) -> bool:
    """
    🔧 组件约束可行性预检查
    检查特定组件是否满足个性化约束，支持举一反三的多种约束
    """
    if component_type not in ["gpu", "cpu", "motherboard", "ram", "storage", "psu", "cooler", "case"]:
        return True
        
    print(f"--- 🎯 组件约束预检查: {component_type.upper()} {get_component_field(candidate, 'name') or 'N/A'} ---")
    
    personalization_data = state.get("personalization_data", {})
    
    # 1. 颜色约束检查 - 修复：正确提取组件特定颜色需求
    color_preferences = []
    
    # 优先检查组件特定颜色需求
    component_preferences = personalization_data.get('component_preferences', {})
    if component_type in component_preferences and 'color' in component_preferences[component_type]:
        component_color = component_preferences[component_type]['color']
        if component_color and component_color not in ['不限', '']:
            color_preferences = [component_color]
            print(f"🎯 使用组件特定颜色需求: {component_type} -> {component_color}")
    
    # 如果没有组件特定需求，检查全局颜色偏好  
    if not color_preferences:
        global_color_prefs = personalization_data.get('color_preferences', [])
        if isinstance(global_color_prefs, list) and global_color_prefs:
            color_preferences = global_color_prefs
            print(f"🎯 使用全局颜色偏好: {color_preferences}")
        elif isinstance(global_color_prefs, str) and global_color_prefs:
            color_preferences = [global_color_prefs]
    
    # 应用颜色约束检查 - 只对有颜色属性的组件类型进行检查
    if color_preferences:
        if component_type in ["case", "motherboard", "gpu", "psu", "cooler", "ram"]:
            component_color = candidate.get('color', '').strip()
            if component_type == "ram":
                # RAM颜色在style_tags字段中
                style_tags = candidate.get('style_tags', '').strip()
                if style_tags and not any(color in style_tags for color in color_preferences):
                    print(f"❌ 颜色约束失败: RAM style_tags'{style_tags}' 不包含偏好颜色 {color_preferences}")
                    return False
            else:
                # 标准颜色字段检查
                if component_color and component_color not in color_preferences:
                    print(f"❌ 颜色约束失败: 组件颜色'{component_color}' 不在偏好列表 {color_preferences} 中")
                    return False
        elif component_type in ["cpu", "storage"]:
            # CPU和存储设备没有颜色属性，跳过颜色约束检查
            print(f"🔍 跳过 {component_type} 的颜色约束检查: 该组件类型无颜色属性")
        else:
            print(f"⚠️ 未知组件类型 {component_type} 的颜色约束检查")
    
    # 2. 品牌约束检查 - 修复：GPU使用厂商检查而非制造商品牌检查
    brand_requirements = personalization_data.get('brand_requirements', {})
    preferred_brands = brand_requirements.get(component_type, [])
    
    # 确保品牌列表格式正确
    if isinstance(preferred_brands, str):
        preferred_brands = [preferred_brands]
    
    # 🔧 修复：GPU组件跳过基础品牌检查，使用后续的厂商检查
    if preferred_brands and component_type != "gpu":
        component_brand = candidate.get('brand', '').strip()
        if component_brand and component_brand not in preferred_brands:
            print(f"❌ 品牌约束失败: 组件品牌'{component_brand}' 不在偏好列表 {preferred_brands} 中")
            return False
        elif component_brand:
            print(f"✅ 品牌约束通过: 组件品牌'{component_brand}' 符合偏好")
    elif preferred_brands and component_type == "gpu":
        print(f"🎯 GPU品牌检查：跳过制造商检查，使用厂商检查（{preferred_brands}）")
    
    # 3. 特定组件的特殊约束
    
    # 3.1 GPU厂商约束 (NVIDIA/AMD)
    if component_type == "gpu":
        gpu_preferences = personalization_data.get('gpu_vendor', [])
        if not gpu_preferences:
            gpu_brand_prefs = brand_requirements.get('gpu', [])
            # 确保品牌列表格式正确
            if isinstance(gpu_brand_prefs, str):
                gpu_brand_prefs = [gpu_brand_prefs]
            # 将品牌映射为厂商
            if any(brand.upper() in ['NVIDIA', 'GTX', 'RTX'] for brand in gpu_brand_prefs):
                gpu_preferences.append('NVIDIA')
            if any(brand.upper() in ['AMD', 'RADEON', 'RX'] for brand in gpu_brand_prefs):
                gpu_preferences.append('AMD')
        
        if gpu_preferences:
            # 🔧 修复：复用已有的准确GPU厂商识别逻辑
            gpu_name = get_component_field(candidate, 'name') or ''
            gpu_series = candidate.get('series', '')
            gpu_chip = candidate.get('chip', '')
            
            # 使用与results_processing_node相同的NVIDIA识别逻辑
            is_nvidia = ('GeForce' in gpu_name or 'RTX' in gpu_name or 'GTX' in gpu_name or 
                        'RTX' in gpu_chip or 'GTX' in gpu_chip or 'GeForce' in gpu_series)
            
            # AMD识别逻辑（更全面）
            is_amd = ('Radeon' in gpu_name or 'RX' in gpu_name or 'RX' in gpu_chip or 
                     'Radeon' in gpu_series or 'RDNA' in gpu_chip)
            
            preferred_nvidia = 'NVIDIA' in [p.upper() for p in gpu_preferences]
            preferred_amd = 'AMD' in [p.upper() for p in gpu_preferences]
            
            print(f"🔍 GPU厂商识别: name='{gpu_name}', series='{gpu_series}', chip='{gpu_chip}'")
            print(f"🔍 识别结果: NVIDIA={is_nvidia}, AMD={is_amd}")
            
            if preferred_nvidia and not is_nvidia:
                print(f"❌ GPU厂商约束失败: 用户偏好NVIDIA，但组件是AMD")
                return False
            if preferred_amd and not is_amd:
                print(f"❌ GPU厂商约束失败: 用户偏好AMD，但组件是NVIDIA")
                return False
            
            print(f"✅ GPU厂商约束通过")
    
    # 3.2 CPU厂商约束 (Intel/AMD)
    if component_type == "cpu":
        cpu_preferences = personalization_data.get('cpu_vendor', [])
        if not cpu_preferences:
            cpu_brand_prefs = brand_requirements.get('cpu', [])
            # 确保品牌列表格式正确
            if isinstance(cpu_brand_prefs, str):
                cpu_brand_prefs = [cpu_brand_prefs]
            if any(brand.upper() in ['INTEL', 'CORE'] for brand in cpu_brand_prefs):
                cpu_preferences.append('Intel')
            if any(brand.upper() in ['AMD', 'RYZEN'] for brand in cpu_brand_prefs):
                cpu_preferences.append('AMD')
        
        if cpu_preferences:
            cpu_name = (get_component_field(candidate, 'name') or '').upper()
            cpu_brand = candidate.get('brand', '').upper()
            is_intel = 'INTEL' in cpu_brand or 'CORE' in cpu_name or 'I3' in cpu_name or 'I5' in cpu_name or 'I7' in cpu_name or 'I9' in cpu_name
            is_amd = 'AMD' in cpu_brand or 'RYZEN' in cpu_name
            
            preferred_intel = any(p.upper() == 'INTEL' for p in cpu_preferences)
            preferred_amd = any(p.upper() == 'AMD' for p in cpu_preferences)
            
            if preferred_intel and not is_intel:
                print(f"❌ CPU厂商约束失败: 用户偏好Intel，但组件是AMD")
                return False
            if preferred_amd and not is_amd:
                print(f"❌ CPU厂商约束失败: 用户偏好AMD，但组件是Intel")
                return False
            
            print(f"✅ CPU厂商约束通过")
    
    # 3.3 内存类型和频率约束
    if component_type == "ram":
        ram_type_pref = personalization_data.get('ram_type')
        if ram_type_pref:
            component_ram_type = candidate.get('ram_type', '')
            if component_ram_type and component_ram_type != ram_type_pref:
                print(f"❌ 内存类型约束失败: 组件类型'{component_ram_type}' 不符合偏好'{ram_type_pref}'")
                return False
        
        min_ram_speed = personalization_data.get('min_ram_speed')
        if min_ram_speed:
            component_speed = candidate.get('speed_mhz', 0)
            if component_speed and component_speed < min_ram_speed:
                print(f"❌ 内存频率约束失败: 组件频率{component_speed}MHz 低于最低要求{min_ram_speed}MHz")
                return False
    
    # 4. 功能约束检查 - 修复：处理列表和字典两种格式
    special_features = personalization_data.get('special_features', {})
    
    # 4.1 WiFi约束(主要针对主板)
    if component_type == "motherboard":
        wifi_requirement = None
        if isinstance(special_features, dict) and special_features.get('wifi'):
            wifi_requirement = special_features.get('wifi')
        elif isinstance(special_features, list) and 'wifi' in [f.lower() for f in special_features if isinstance(f, str)]:
            wifi_requirement = True
        
        if wifi_requirement:
            candidate_wifi = get_component_field(candidate, 'wifi')  # 使用鲁棒字段访问函数
            
            if wifi_requirement == 'WIFI6':
                # 精确匹配WIFI6
                if candidate_wifi != 'WIFI6':
                    print(f"❌ WiFi6功能约束失败: 主板不支持WIFI6 (实际: {candidate_wifi})")
                    return False
                print(f"✅ WiFi6功能约束通过")
            elif wifi_requirement == 'WIFI7':
                # 精确匹配WIFI7
                if candidate_wifi != 'WIFI7':
                    print(f"❌ WiFi7功能约束失败: 主板不支持WIFI7 (实际: {candidate_wifi})")
                    return False
                print(f"✅ WiFi7功能约束通过")
            else:
                # 通用WiFi需求，检查是否以WIFI开头且不为"无"
                if not (candidate_wifi and candidate_wifi != '无' and candidate_wifi.startswith('WIFI')):
                    print(f"❌ WiFi功能约束失败: 主板不支持WiFi (实际: {candidate_wifi})")
                    return False
                print(f"✅ WiFi功能约束通过 (支持: {candidate_wifi})")
    
    # 4.2 模组化约束(主要针对电源)
    if component_type == "psu":
        required_modularity = None
        if isinstance(special_features, dict) and special_features.get('modularity'):
            required_modularity = special_features['modularity']
        elif isinstance(special_features, list):
            # 从列表中查找模组化相关的特性
            modularity_features = [f for f in special_features if isinstance(f, str) and 'modularity' in f.lower()]
            if modularity_features:
                required_modularity = 'Full'  # 默认要求全模组
        
        if required_modularity:
            component_modularity = candidate.get('modularity', '')
            if required_modularity == 'Full' and component_modularity != 'Full':
                print(f"❌ 模组化约束失败: 电源模组化'{component_modularity}' 不符合要求'{required_modularity}'")
                return False
            print(f"✅ 模组化约束通过")
    
    print(f"✅ 所有组件约束检查通过")
    return True


def adjust_cooler_budget_for_cpu_tdp(state: GraphState, cpu_component: dict):
    """
    TDP感知散热器预算调整算法
    
    当CPU被选中时，根据其TDP自动调整散热器预算，确保散热能力匹配
    """
    if "cooler" not in state.get("component_plan", []):
        return  # 没有散热器组件，无需调整
        
    cpu_tdp_str = cpu_component.get("tdp_watt", "0")
    match = __import__("re").search(r'(\d+)', cpu_tdp_str)
    if not match:
        return  # 无法解析TDP，跳过调整
        
    cpu_tdp = int(match.group(1))
    required_cooling_capacity = cpu_tdp + 20  # 散热器需要比CPU TDP高20W
    
    # TDP阈值映射到最小散热器预算
    tdp_budget_mapping = {
        65: 80,    # 65W CPU 需要至少80元散热器
        95: 120,   # 95W CPU 需要至少120元散热器  
        125: 180,  # 125W CPU 需要至少180元散热器
        181: 250,  # 181W CPU 需要至少250元散热器（高性能）
        250: 400   # 250W+ CPU 需要至少400元散热器（旗舰级）
    }
    
    # 找到合适的最小预算
    min_cooler_budget = 80  # 默认最小值
    for tdp_threshold, budget_needed in sorted(tdp_budget_mapping.items()):
        if cpu_tdp >= tdp_threshold:
            min_cooler_budget = budget_needed
    
    current_cooler_budget = state["component_budgets"]["cooler"]["ideal"]
    
    if current_cooler_budget < min_cooler_budget:
        # 需要增加散热器预算
        budget_deficit = min_cooler_budget - current_cooler_budget
        
        print(f"=== TDP感知散热器预算调整 ===")
        print(f"CPU TDP: {cpu_tdp}W，需要散热能力: ≥{required_cooling_capacity}W")
        print(f"当前散热器预算: ¥{current_cooler_budget}，推荐预算: ¥{min_cooler_budget}")
        print(f"预算缺口: ¥{budget_deficit}")
        
        # 预算来源优先级：存储 > 内存 > 主板 > 机箱
        budget_sources = ["storage", "ram", "motherboard", "case"]
        successful_adjustments = []
        
        for source in budget_sources:
            if budget_deficit <= 0:
                break
            if source not in state["component_budgets"]:
                continue
                
            source_budget = state["component_budgets"][source]["ideal"]
            # 每个组件最多贡献其预算的20%，避免过度影响
            max_contribution = source_budget * 0.2
            actual_contribution = min(budget_deficit, max_contribution)
            
            if actual_contribution >= 20:  # 最少调整20元才有意义
                # --- 新增的验证逻辑 ---
                min_safe_price = get_minimum_compatible_price(source, state)
                if min_safe_price and source_budget - actual_contribution < min_safe_price:
                    print(f"⚠️ 预算调整跳过: {source} 借出 ¥{actual_contribution:.0f} 后预算不足 (剩余¥{source_budget - actual_contribution:.0f} vs 最低需¥{min_safe_price:.0f})")
                    continue
                # --- 验证结束 ---

                # 执行预算调整
                for key in ["ideal", "min", "max"]:
                    state["component_budgets"]["cooler"][key] += actual_contribution
                    state["component_budgets"][source][key] -= actual_contribution
                    # 确保预算不为负
                    state["component_budgets"][source][key] = max(50, state["component_budgets"][source][key])
                
                successful_adjustments.append(f"{source}(-¥{actual_contribution:.0f})")
                budget_deficit -= actual_contribution
        
        if successful_adjustments:
            print(f"✅ 散热器预算调整完成: {' '.join(successful_adjustments)} → 散热器(+¥{min_cooler_budget - current_cooler_budget:.0f})")
        else:
            print(f"⚠️ 无法调整散热器预算，可能出现散热不足问题")


def get_minimum_compatible_price(component_type: str, state: GraphState) -> float:
    """
    获取符合兼容性要求的最低价格配件
    
    复用现有的兼容性约束构建逻辑，只是将查询改为获取最低价格
    """
    label = LABEL_MAPPING.get(component_type)
    if not label:
        print(f"❌ 未知组件类型: {component_type}")
        return None
    
    # 基础查询，移除价格范围限制
    query = f"MATCH (n:{label}) WHERE 1=1"
    
    # 完全复用现有的兼容性约束逻辑
    if component_type == "ram":
        # 1. DDR类型兼容性约束
        if "motherboard" in state.get("locked_components", {}):
            supported_ram_type = state["locked_components"]["motherboard"].get("ram_type_supported")
            if supported_ram_type:
                query += f" AND n.ram_type = '{supported_ram_type}'"
        
        # 2. 平台感知的内存频率限制（与cypher_generation_node保持一致）
        if "cpu" in state.get("locked_components", {}):
            cpu_brand = state["locked_components"]["cpu"].get("brand", "").upper()
            cpu_socket = state["locked_components"]["cpu"].get("socket", "")
            
            # 判断CPU平台类型
            is_amd_platform = cpu_brand == "AMD" or cpu_socket in ["AM4", "AM5", "TR4", "sTRX4", "SP3"]
            is_intel_platform = cpu_brand == "INTEL" or cpu_socket in ["LGA1700", "LGA1200", "LGA1151", "LGA2066", "LGA1851"]
            
            if is_amd_platform:
                # AMD平台：限制内存频率在7000MHz以下
                query += " AND n.speed_mhz < 7000"
                print(f"🔧 最低价格查询：应用AMD平台频率限制 < 7000MHz")
            elif is_intel_platform:
                # Intel平台：设置合理上限
                query += " AND n.speed_mhz <= 8000"
                print(f"🔧 最低价格查询：应用Intel平台频率限制 ≤ 8000MHz")
            else:
                # 未知平台：采用保守策略
                query += " AND n.speed_mhz < 7000"
                print(f"🔧 最低价格查询：未知平台，应用保守频率限制 < 7000MHz")
        
        query += f" RETURN min(n.price) AS min_price"
        
    elif component_type == "storage":
        interface_filter = ""
        if "motherboard" in state.get("locked_components", {}):
            mb = state["locked_components"]["motherboard"]
            if mb.get("pcie_5_m2_slots", 0) > 0: 
                pass  # 支持所有接口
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
        
        # AI感知平台选择：根据AI策略师的平台推荐过滤DDR4/DDR5主板
        ai_platform = state.get("ai_platform_recommendation", "")
        if ai_platform and ai_platform.upper() in ["DDR4", "DDR5"]:
            query += f" AND n.ram_type_supported = '{ai_platform.upper()}'"
            print(f"🧠 AI平台感知（最低价格查询）：按{ai_platform.upper()}平台筛选主板")
        
        query += " RETURN min(n.price) AS min_price"
        
    elif component_type == "cooler":
        if "cpu" in state.get("locked_components", {}):
            cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
            match = __import__("re").search(r'(\d+)', cpu_tdp_str)
            if match:
                cpu_tdp = int(match.group(1))
                query += f" AND n.tdp_rating_watt >= {cpu_tdp + 20}"
        query += f" RETURN min(n.price) AS min_price"
        
    elif component_type == "case":
        # 1. 主板版型约束
        if "motherboard" in state.get("locked_components", {}):
            mb_form = state["locked_components"]["motherboard"].get("form_factor")
            if mb_form == "ATX": 
                form_filter = "n.supported_form_factors = 'ATX'"
            elif mb_form == "MATX": 
                form_filter = "n.supported_form_factors IN ['ATX', 'MATX']"
            else: 
                form_filter = "n.supported_form_factors IN ['ATX', 'MATX', 'ITX']"
            query += f" AND {form_filter}"

        # 2. 散热器尺寸约束
        if "cooler" in state.get("locked_components", {}):
            cooler = state["locked_components"]["cooler"]
            if cooler.get("type") == "Air":
                cooler_height = cooler.get("height_mm")
                if cooler_height and cooler_height != "null":
                    try:
                        height_value = float(cooler_height)
                        if height_value > 0:
                            query += f" AND n.max_cpu_cooler_height_mm >= {height_value}"
                    except (ValueError, TypeError):
                        pass
            elif cooler.get("type") == "AIO":
                radiator_size = cooler.get("radiator_size_mm")
                if radiator_size:
                    try:
                        radiator_value = float(radiator_size)
                        if radiator_value > 0:
                            query += f" AND n.AIO_support >= {radiator_value}"
                    except (ValueError, TypeError):
                        pass

        # 3. 显卡长度约束
        if "gpu" in state.get("locked_components", {}):
            gpu_length = state["locked_components"]["gpu"].get("length_mm")
            if gpu_length:
                try:
                    length_value = float(gpu_length)
                    if length_value > 0:
                        query += f" AND n.max_gpu_length_mm >= {length_value}"
                except (ValueError, TypeError):
                    pass
            
        # 4. 电源长度约束
        if "psu" in state.get("locked_components", {}):
            psu_length = state["locked_components"]["psu"].get("length_mm")
            if psu_length:
                try:
                    psu_length_value = float(psu_length)
                    if psu_length_value > 0:
                        query += f" AND n.max_psu_length_mm >= {psu_length_value}"
                except (ValueError, TypeError):
                    pass
                    
        query += f" RETURN min(n.price) AS min_price"
        
    elif component_type == "psu":
        if ("cpu" in state.get("locked_components", {}) and 
            "gpu" in state.get("locked_components", {})):
            cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
            gpu_tdp_str = state["locked_components"]["gpu"].get("tdp_watt", "0")
            cpu_match = __import__("re").search(r'(\d+)', cpu_tdp_str)
            gpu_match = __import__("re").search(r'(\d+)', gpu_tdp_str)
            cpu_tdp = int(cpu_match.group(1)) if cpu_match else 0
            gpu_tdp = int(gpu_match.group(1)) if gpu_match else 0
            # 更智能的功率计算：基础需求 + 动态安全边际
            base_wattage = cpu_tdp + gpu_tdp
            
            # 检查是否有电源功率降级请求
            if "psu_reduced_safety_margin" in state:
                safety_margin = state["psu_reduced_safety_margin"]
                print(f"🔽 使用降级安全边际: {safety_margin}W")
            else:
                # 根据总功率动态调整安全边际
                if base_wattage <= 300:
                    safety_margin = 100   # 低功耗系统：100W边际
                elif base_wattage <= 450:
                    safety_margin = 200  # 中功耗系统：200W边际  
                else:
                    safety_margin = 200  # 高功耗系统：200W边际
                
            required_wattage = base_wattage + safety_margin
            print(f"💡 智能功率计算: CPU({cpu_tdp}W) + GPU({gpu_tdp}W) + 安全边际({safety_margin}W) = {required_wattage}W")
            query += f" AND CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= {required_wattage}"
        query += f" RETURN min(n.price) AS min_price"
    else:
        query += f" RETURN min(n.price) AS min_price"
    
    print(f"=== 查询{component_type}最低兼容价格 ===")
    print(f"Query: {query}")
    
    # 执行查询
    try:
        result = execute_query(query, {})
        if result and len(result) > 0 and result[0].get('min_price'):
            min_price = float(result[0]['min_price'])
            print(f"✅ {component_type}最低兼容价格: ¥{min_price}")
            return min_price
        else:
            print(f"❌ 未找到{component_type}的兼容配件")
            return None
    except Exception as e:
        print(f"❌ 查询{component_type}最低价格失败: {e}")
        return None

def get_maximum_compatible_price(component_type: str, state: GraphState) -> float:
    """获取符合兼容性要求的最高价格配件"""
    label = LABEL_MAPPING.get(component_type)
    if not label:
        return None
    
    query = f"MATCH (n:{label}) WHERE 1=1"
    
    # 复用与get_minimum_compatible_price完全相同的兼容性约束逻辑
    if component_type == "ram":
        # 1. DDR类型兼容性约束
        if "motherboard" in state.get("locked_components", {}):
            supported_ram_type = state["locked_components"]["motherboard"].get("ram_type_supported")
            if supported_ram_type:
                query += f" AND n.ram_type = '{supported_ram_type}'"
        
        # 2. 平台感知的内存频率限制（与cypher_generation_node保持一致）
        if "cpu" in state.get("locked_components", {}):
            cpu_brand = state["locked_components"]["cpu"].get("brand", "").upper()
            cpu_socket = state["locked_components"]["cpu"].get("socket", "")
            
            # 判断CPU平台类型
            is_amd_platform = cpu_brand == "AMD" or cpu_socket in ["AM4", "AM5", "TR4", "sTRX4", "SP3"]
            is_intel_platform = cpu_brand == "INTEL" or cpu_socket in ["LGA1700", "LGA1200", "LGA1151", "LGA2066", "LGA1851"]
            
            if is_amd_platform:
                # AMD平台：限制内存频率在7000MHz以下
                query += " AND n.speed_mhz < 7000"
                print(f"🔧 最高价格查询：应用AMD平台频率限制 < 7000MHz")
            elif is_intel_platform:
                # Intel平台：设置合理上限
                query += " AND n.speed_mhz <= 8000"
                print(f"🔧 最高价格查询：应用Intel平台频率限制 ≤ 8000MHz")
            else:
                # 未知平台：采用保守策略
                query += " AND n.speed_mhz < 7000"
                print(f"🔧 最高价格查询：未知平台，应用保守频率限制 < 7000MHz")
    elif component_type == "storage":
        interface_filter = ""
        if "motherboard" in state.get("locked_components", {}):
            mb = state["locked_components"]["motherboard"]
            if mb.get("pcie_5_m2_slots", 0) > 0: pass
            elif mb.get("pcie_4_m2_slots", 0) > 0: interface_filter = " AND n.interface IN ['PCIe 4.0', 'PCIe 3.0', 'SATA']"
            elif mb.get("pcie_3_m2_slots", 0) > 0: interface_filter = " AND n.interface IN ['PCIe 3.0', 'SATA']"
            else: interface_filter = " AND n.interface = 'SATA'"
        query += f"{interface_filter}"
    elif component_type == "cpu":
        if state.get("gpu_dropped", False): query += " AND n.has_igpu = true"
    elif component_type == "motherboard":
        if "cpu" in state.get("locked_components", {}):
            cpu_socket = state["locked_components"]["cpu"].get("socket")
            if cpu_socket: query += f" AND n.socket = '{cpu_socket}'"
        
        # AI感知平台选择：根据AI策略师的平台推荐过滤DDR4/DDR5主板
        ai_platform = state.get("ai_platform_recommendation", "")
        if ai_platform and ai_platform.upper() in ["DDR4", "DDR5"]:
            query += f" AND n.ram_type_supported = '{ai_platform.upper()}'"
            print(f"🧠 AI平台感知（最高价格查询）：按{ai_platform.upper()}平台筛选主板")
            
    elif component_type == "cooler":
        if "cpu" in state.get("locked_components", {}):
            cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
            match = __import__("re").search(r'(\d+)', cpu_tdp_str)
            if match:
                cpu_tdp = int(match.group(1))
                query += f" AND n.tdp_rating_watt >= {cpu_tdp + 20}"
    elif component_type == "case":
        # 1. 主板版型约束
        if "motherboard" in state.get("locked_components", {}):
            mb_form = state["locked_components"]["motherboard"].get("form_factor")
            if mb_form == "ATX": form_filter = "n.supported_form_factors = 'ATX'"
            elif mb_form == "MATX": form_filter = "n.supported_form_factors IN ['ATX', 'MATX']"
            else: form_filter = "n.supported_form_factors IN ['ATX', 'MATX', 'ITX']"
            query += f" AND {form_filter}"
            
        # 2. 散热器尺寸约束
        if "cooler" in state.get("locked_components", {}):
            cooler = state["locked_components"]["cooler"]
            if cooler.get("type") == "Air":
                cooler_height = cooler.get("height_mm")
                if cooler_height and cooler_height != "null":
                    try:
                        height_value = float(cooler_height)
                        if height_value > 0:
                            query += f" AND n.max_cpu_cooler_height_mm >= {height_value}"
                    except (ValueError, TypeError):
                        pass
            elif cooler.get("type") == "AIO":
                radiator_size = cooler.get("radiator_size_mm")
                if radiator_size:
                    try:
                        radiator_value = float(radiator_size)
                        if radiator_value > 0:
                            query += f" AND n.AIO_support >= {radiator_value}"
                    except (ValueError, TypeError):
                        pass

        # 3. 显卡长度约束
        if "gpu" in state.get("locked_components", {}):
            gpu_length = state["locked_components"]["gpu"].get("length_mm")
            if gpu_length:
                try:
                    length_value = float(gpu_length)
                    if length_value > 0:
                        query += f" AND n.max_gpu_length_mm >= {length_value}"
                except (ValueError, TypeError):
                    pass
            
        # 4. 电源长度约束
        if "psu" in state.get("locked_components", {}):
            psu_length = state["locked_components"]["psu"].get("length_mm")
            if psu_length:
                try:
                    psu_length_value = float(psu_length)
                    if psu_length_value > 0:
                        query += f" AND n.max_psu_length_mm >= {psu_length_value}"
                except (ValueError, TypeError):
                    pass
    elif component_type == "psu":
        if ("cpu" in state.get("locked_components", {}) and "gpu" in state.get("locked_components", {})):
            cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
            gpu_tdp_str = state["locked_components"]["gpu"].get("tdp_watt", "0")
            cpu_match = __import__("re").search(r'(\d+)', cpu_tdp_str)
            gpu_match = __import__("re").search(r'(\d+)', gpu_tdp_str)
            cpu_tdp = int(cpu_match.group(1)) if cpu_match else 0
            gpu_tdp = int(gpu_match.group(1)) if gpu_match else 0
            # 更智能的功率计算：基础需求 + 动态安全边际
            base_wattage = cpu_tdp + gpu_tdp
            
            # 检查是否有电源功率降级请求
            if "psu_reduced_safety_margin" in state:
                safety_margin = state["psu_reduced_safety_margin"]
                print(f"🔽 使用降级安全边际: {safety_margin}W")
            else:
                # 根据总功率动态调整安全边际
                if base_wattage <= 300:
                    safety_margin = 100   # 低功耗系统：100W边际
                elif base_wattage <= 450:
                    safety_margin = 200  # 中功耗系统：200W边际  
                else:
                    safety_margin = 200  # 高功耗系统：200W边际
                
            required_wattage = base_wattage + safety_margin
            print(f"💡 智能功率计算: CPU({cpu_tdp}W) + GPU({gpu_tdp}W) + 安全边际({safety_margin}W) = {required_wattage}W")
            query += f" AND CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= {required_wattage}"
            
    query += f" RETURN max(n.price) AS max_price"
    
    try:
        result = execute_query(query, {})
        if result and len(result) > 0 and result[0].get('max_price'):
            max_price = float(result[0]['max_price'])
            print(f"✅ {component_type}最高兼容价格: ¥{max_price}")
            return max_price
        else:
            return None
    except Exception as e:
        print(f"❌ 查询{component_type}最高价格失败: {e}")
        return None


def calculate_downgrade_risk(component_type: str, current_price: float, min_safe_price: float) -> float:
    """计算组件降级的风险评分，分数越低风险越小"""
    price_drop_ratio = (current_price - min_safe_price) / current_price if current_price > 0 else 0
    
    # 基础风险权重
    base_risk = {
        'motherboard': 1.0,    # 主板降级风险相对较低
        'storage': 1.2,        # 存储降级影响中等
        'cooler': 1.3,         # 散热器降级需谨慎TDP匹配
        'case': 1.0,           # 机箱降级风险较低
        'ram': 2.0,            # 内存降级可能影响容量/频率
        'psu': 2.2,            # 电源降级可能影响功率充足性
        'cpu': 3.0,            # CPU降级影响核心性能
        'gpu': 3.5             # GPU降级影响最大
    }.get(component_type, 2.0)
    
    # 综合风险评分
    risk_score = base_risk * (1 - price_drop_ratio)  # 价格降幅越大，风险越小
    
    return risk_score


def calculate_budget_borrowing(state: GraphState, failed_component: str, 
                            required_budget: float) -> dict:
    """
    精确预算借贷算法：从已选组件中借钱给失败组件
    
    改进：采用精确借贷，只借取实际需要的金额，避免过度降级
    """
    current_budget = state['component_budgets'][failed_component]['ideal']
    budget_deficit = required_budget - current_budget
    
    if budget_deficit <= 0:
        return {'success': True, 'borrowing_plan': []}
    
    print(f"=== 精确预算借贷分析：{failed_component} 需要额外 ¥{budget_deficit:.0f} ===")
    
    # 增强的可借贷组件分析（支持多轮借贷）
    lending_candidates = []
    locked_components = state.get('locked_components', {})
    component_plan = state.get('component_plan', [])
    
    for comp_type, comp_info in locked_components.items():
        # 只考虑在当前component_plan中的组件，且不是失败组件
        if comp_type == failed_component or comp_type not in component_plan:
            continue
        
        current_price = comp_info.get('price', 0)
        
        # 精确计算该组件的实际可借贷金额
        # 通过查询该组件类型的价格范围来确定安全的降级空间
        min_safe_price = get_component_minimum_safe_price(comp_type, current_price)
        actual_borrowable = current_price - min_safe_price if min_safe_price else 0
        
        # 降低借贷门槛，增加灵活性
        min_borrow_threshold = 20 if comp_type in ['motherboard', 'cpu'] else 30
        
        if actual_borrowable >= min_borrow_threshold:
            # 计算降级风险评分
            risk_score = calculate_downgrade_risk(comp_type, current_price, min_safe_price)
            
            lending_candidates.append({
                'component': comp_type,
                'current_price': current_price,
                'actual_borrowable': actual_borrowable,
                'min_safe_price': min_safe_price,
                'risk_score': risk_score
            })
    
    # 增强的借贷策略：分层处理
    # 第一层：低风险组件（主板、存储、散热器）
    # 第二层：中等风险组件（内存、电源）
    # 第三层：高风险组件（CPU、GPU）
    
    low_risk_components = ['motherboard', 'storage', 'cooler', 'case']
    medium_risk_components = ['ram', 'psu']
    high_risk_components = ['cpu', 'gpu']
    
    def get_component_tier(comp_type):
        if comp_type in low_risk_components:
            return 1
        elif comp_type in medium_risk_components:
            return 2
        else:
            return 3
    
    # 按风险层级和借贷能力排序
    lending_candidates.sort(key=lambda x: (get_component_tier(x['component']), -x['actual_borrowable'], x['risk_score']))
    
    # 增强的分层借贷算法：按风险层级逐层借贷
    remaining_deficit = budget_deficit
    borrowing_plan = []
    
    print(f"📊 找到 {len(lending_candidates)} 个借贷候选组件")
    for i, candidate in enumerate(lending_candidates):
        print(f"  {i+1}. {candidate['component']}: 可借¥{candidate['actual_borrowable']:.0f}, 风险评分: {candidate['risk_score']:.1f}")
    
    # 第一轮：尝试从低风险组件借贷
    for candidate in lending_candidates:
        if remaining_deficit <= 0:
            break
            
        if get_component_tier(candidate['component']) > 1:  # 跳过非低风险组件
            continue
        
        # 精确计算本次借贷金额
        borrow_amount = min(remaining_deficit, candidate['actual_borrowable'])
        min_threshold = 20 if candidate['component'] in ['motherboard', 'cpu'] else 30
        
        if borrow_amount >= min_threshold:
            new_target_price = candidate['current_price'] - borrow_amount
            
            borrowing_plan.append({
                'lender': candidate['component'],
                'amount': borrow_amount,
                'old_price': candidate['current_price'],
                'new_target': new_target_price,
                'tier': 'low_risk'
            })
            remaining_deficit -= borrow_amount
            print(f"📉 [低风险] {candidate['component']}: ¥{candidate['current_price']:.0f} → ¥{new_target_price:.0f} (借出¥{borrow_amount:.0f})")
    
    # 第二轮：如果仍有缺口，从中等风险组件借贷
    if remaining_deficit > budget_deficit * 0.2:  # 缺口超过20%才进入第二轮
        print(f"💡 第一轮借贷后剩余缺口 ¥{remaining_deficit:.0f}，进入第二轮借贷")
        for candidate in lending_candidates:
            if remaining_deficit <= 0:
                break
                
            if get_component_tier(candidate['component']) != 2:  # 只处理中等风险组件
                continue
            
            borrow_amount = min(remaining_deficit, candidate['actual_borrowable'])
            
            if borrow_amount >= 30:
                new_target_price = candidate['current_price'] - borrow_amount
                
                borrowing_plan.append({
                    'lender': candidate['component'],
                    'amount': borrow_amount,
                    'old_price': candidate['current_price'],
                    'new_target': new_target_price,
                    'tier': 'medium_risk'
                })
                remaining_deficit -= borrow_amount
                print(f"📉 [中等风险] {candidate['component']}: ¥{candidate['current_price']:.0f} → ¥{new_target_price:.0f} (借出¥{borrow_amount:.0f})")
    
    # 第三轮：最后手段，从高风险组件借贷
    if remaining_deficit > budget_deficit * 0.3:  # 缺口超过30%才考虑高风险借贷
        print(f"⚠️ 进入高风险借贷阶段，剩余缺口 ¥{remaining_deficit:.0f}")
        for candidate in lending_candidates:
            if remaining_deficit <= 0:
                break
                
            if get_component_tier(candidate['component']) != 3:  # 只处理高风险组件
                continue
            
            # 高风险组件只借贷50%的可借金额，保留一定安全边际
            max_borrow_from_high_risk = candidate['actual_borrowable'] * 0.5
            borrow_amount = min(remaining_deficit, max_borrow_from_high_risk)
            
            if borrow_amount >= 50:  # 高风险借贷要求更高门槛
                new_target_price = candidate['current_price'] - borrow_amount
                
                borrowing_plan.append({
                    'lender': candidate['component'],
                    'amount': borrow_amount,
                    'old_price': candidate['current_price'],
                    'new_target': new_target_price,
                    'tier': 'high_risk'
                })
                remaining_deficit -= borrow_amount
                print(f"📉 [高风险] {candidate['component']}: ¥{candidate['current_price']:.0f} → ¥{new_target_price:.0f} (谨慎借出¥{borrow_amount:.0f})")
    
    total_borrowed = budget_deficit - remaining_deficit
    success = remaining_deficit <= budget_deficit * 0.15  # 85%覆盖即可
    
    if success:
        print(f"✅ 精确借贷成功：总借贷¥{total_borrowed:.0f}，剩余缺口¥{remaining_deficit:.0f}")
    else:
        print(f"❌ 精确借贷不足：总借贷¥{total_borrowed:.0f}，剩余缺口¥{remaining_deficit:.0f}")
    
    return {
        'success': success,
        'total_borrowed': total_borrowed,
        'budget_deficit': budget_deficit,
        'borrowing_plan': borrowing_plan
    }


def validate_component_compatibility(component_type: str, new_component: dict, state: GraphState) -> dict:
    """
    验证新组件与现有配置的兼容性，防止降级后出现不兼容问题
    """
    locked_components = state.get('locked_components', {})
    
    if component_type == "cpu":
        # CPU降级时检查与主板插槽兼容性
        if "motherboard" in locked_components:
            mb_socket = locked_components["motherboard"].get("socket")
            cpu_socket = new_component.get("socket")
            if mb_socket and cpu_socket and mb_socket != cpu_socket:
                return {
                    'is_compatible': False,
                    'reason': f"CPU插槽({cpu_socket})与主板插槽({mb_socket})不兼容"
                }
    
    elif component_type == "motherboard":
        # 主板降级时检查与CPU插槽兼容性
        if "cpu" in locked_components:
            cpu_socket = locked_components["cpu"].get("socket")
            mb_socket = new_component.get("socket")
            if cpu_socket and mb_socket and cpu_socket != mb_socket:
                return {
                    'is_compatible': False,
                    'reason': f"主板插槽({mb_socket})与CPU插槽({cpu_socket})不兼容"
                }
        
        # 检查内存类型兼容性
        if "ram" in locked_components:
            ram_type = locked_components["ram"].get("type", "").upper()
            mb_ram_type = new_component.get("ram_type_supported", "").upper()
            if ram_type and mb_ram_type and ram_type != mb_ram_type:
                return {
                    'is_compatible': False,
                    'reason': f"主板支持{mb_ram_type}内存，但已选择{ram_type}内存"
                }
    
    elif component_type == "ram":
        # 内存降级时检查与主板DDR类型兼容性
        if "motherboard" in locked_components:
            mb_ram_type = locked_components["motherboard"].get("ram_type_supported", "").upper()
            ram_type = new_component.get("type", "").upper()
            if mb_ram_type and ram_type and mb_ram_type != ram_type:
                return {
                    'is_compatible': False,
                    'reason': f"内存类型({ram_type})与主板支持类型({mb_ram_type})不兼容"
                }
    
    elif component_type == "storage":
        # 存储降级时检查接口兼容性
        if "motherboard" in locked_components:
            mb = locked_components["motherboard"]
            storage_interface = new_component.get("interface", "")
            
            # 检查M.2接口兼容性
            if "PCIe" in storage_interface:
                if ("PCIe 5.0" in storage_interface and not mb.get("pcie_5_m2_slots", 0)) or \
                    ("PCIe 4.0" in storage_interface and not mb.get("pcie_4_m2_slots", 0) and not mb.get("pcie_5_m2_slots", 0)) or \
                    ("PCIe 3.0" in storage_interface and not mb.get("pcie_3_m2_slots", 0) and not mb.get("pcie_4_m2_slots", 0) and not mb.get("pcie_5_m2_slots", 0)):
                    return {
                        'is_compatible': False,
                        'reason': f"主板不支持{storage_interface}存储接口"
                    }
    
    return {'is_compatible': True, 'reason': '兼容性检查通过'}


def get_component_minimum_safe_price(component_type: str, current_price: float) -> float:
    """
    获取组件的最低安全价格，确保降级后仍有合理选择
    
    基于组件类型的市场价格分布估算
    """
    # 基于不同组件类型的最低合理价格
    min_safe_ratios = {
        'storage': 0.4,     # 存储可以降到40%（1TB->500GB等）
        'ram': 0.6,         # 内存可以降到60%（32GB->16GB等）
        'motherboard': 0.7, # 主板可以降到70%（高端->中端）
        'cooler': 0.5,      # 散热器可以降到50%（AIO->风冷）
        'psu': 0.8,         # 电源只能小幅降级（安全考虑）
        'cpu': 0.8,         # CPU降级影响很大
        'gpu': 0.75,        # GPU降级影响大但有一定空间
        'case': 0.6         # 机箱可以适度降级
    }
    
    ratio = min_safe_ratios.get(component_type, 0.7)  # 默认70%
    min_price = current_price * ratio
    
    # 设置绝对最低价格，确保组件质量
    absolute_minimums = {
        'storage': 200,      # 存储至少200元
        'ram': 300,          # 内存至少300元
        'motherboard': 400,  # 主板至少400元
        'cooler': 50,        # 散热器至少50元
        'psu': 200,          # 电源至少200元
        'cpu': 800,          # CPU至少800元
        'gpu': 1000,         # GPU至少1000元
        'case': 100          # 机箱至少100元
    }
    
    absolute_min = absolute_minimums.get(component_type, 100)
    return max(min_price, absolute_min)

def find_cheaper_component(component_type: str, target_budget: float, state: GraphState) -> dict:
    """
    智能组件降级算法：为指定组件在目标预算内寻找更便宜的替代品
    
    改进：避免选择相同组件，优先选择性价比最优的降级选择
    """
    label = LABEL_MAPPING.get(component_type)
    if not label:
        return None
    
    # 基础查询，设置价格上限
    query = f"MATCH (n:{label}) WHERE n.price <= {target_budget}"
    
    # 复用现有的兼容性约束逻辑（与cypher_generation_node相同）
    if component_type == "ram":
        if "motherboard" in state.get("locked_components", {}):
            supported_ram_type = state["locked_components"]["motherboard"].get("ram_type_supported")
            if supported_ram_type:
                query += f" AND n.ram_type = '{supported_ram_type}'"
        query += f" RETURN n"
    elif component_type == "storage":
        interface_filter = ""
        if "motherboard" in state.get("locked_components", {}):
            mb = state["locked_components"]["motherboard"]
            if mb.get("pcie_5_m2_slots", 0) > 0: pass
            elif mb.get("pcie_4_m2_slots", 0) > 0: interface_filter = " AND n.interface IN ['PCIe 4.0', 'PCIe 3.0', 'SATA']"
            elif mb.get("pcie_3_m2_slots", 0) > 0: interface_filter = " AND n.interface IN ['PCIe 3.0', 'SATA']"
            else: interface_filter = " AND n.interface = 'SATA'"
        query += f"{interface_filter} RETURN n"
    elif component_type == "cpu":
        if state.get("gpu_dropped", False): query += " AND n.has_igpu = true"
        # 确保CPU降级时保持相同插槽，避免兼容性问题
        if "cpu" in state.get("locked_components", {}):
            current_cpu_socket = state["locked_components"]["cpu"].get("socket")
            if current_cpu_socket:
                query += f" AND n.socket = '{current_cpu_socket}'"
                print(f"🔒 CPU降级限制在 {current_cpu_socket} 插槽内")
        query += f" RETURN n"
    elif component_type == "motherboard":
        if "cpu" in state.get("locked_components", {}):
            cpu_socket = state["locked_components"]["cpu"].get("socket")
            if cpu_socket: query += f" AND n.socket = '{cpu_socket}'"
        
        # AI感知平台选择：根据AI策略师的平台推荐过滤DDR4/DDR5主板
        ai_platform = state.get("ai_platform_recommendation", "")
        if ai_platform and ai_platform.upper() in ["DDR4", "DDR5"]:
            query += f" AND n.ram_type_supported = '{ai_platform.upper()}'"
            print(f"🧠 AI平台感知（降级搜索）：按{ai_platform.upper()}平台筛选主板")
        
        query += " RETURN n"
    elif component_type == "gpu":
        query += f" RETURN n"
    elif component_type == "cooler":
        if "cpu" in state.get("locked_components", {}):
            cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
            match = __import__("re").search(r'(\d+)', cpu_tdp_str)
            if match:
                cpu_tdp = int(match.group(1))
                query += f" AND n.tdp_rating_watt >= {cpu_tdp + 20}"
        query += f" RETURN n"
    elif component_type == "case":
        # 1. 主板版型约束 (已有)
        if "motherboard" in state.get("locked_components", {}):
            mb_form = state["locked_components"]["motherboard"].get("form_factor")
            if mb_form == "ATX": form_filter = "n.supported_form_factors = 'ATX'"
            elif mb_form == "MATX": form_filter = "n.supported_form_factors IN ['ATX', 'MATX']"
            else: form_filter = "n.supported_form_factors IN ['ATX', 'MATX', 'ITX']"
            query += f" AND {form_filter}"

        # 2. 散热器尺寸约束 (新增！)
        if "cooler" in state.get("locked_components", {}):
            cooler = state["locked_components"]["cooler"]
            if cooler.get("type") == "Air":
                cooler_height = cooler.get("height_mm")
                if cooler_height and cooler_height != "null":
                    try:
                        height_value = float(cooler_height)
                        if height_value > 0:
                            query += f" AND n.max_cpu_cooler_height_mm >= {height_value}"
                            print(f"🔧 机箱约束: 散热器高度 >= {height_value}mm")
                    except (ValueError, TypeError):
                        pass
            elif cooler.get("type") == "AIO":
                radiator_size = cooler.get("radiator_size_mm")
                if radiator_size:
                    try:
                        radiator_value = float(radiator_size)
                        if radiator_value > 0:
                            query += f" AND n.AIO_support >= {radiator_value}"
                            print(f"🔧 机箱约束: AIO支持 >= {radiator_value}mm")
                    except (ValueError, TypeError):
                        pass

        # 3. 显卡长度约束 (新增！)
        if "gpu" in state.get("locked_components", {}):
            gpu_length = state["locked_components"]["gpu"].get("length_mm")
            if gpu_length:
                try:
                    length_value = float(gpu_length)
                    if length_value > 0:
                        query += f" AND n.max_gpu_length_mm >= {length_value}"
                        print(f"🔧 机箱约束: 显卡长度 >= {length_value}mm")
                except (ValueError, TypeError):
                    pass
            
        # 4. 电源长度约束 (新增！)
        if "psu" in state.get("locked_components", {}):
            psu_length = state["locked_components"]["psu"].get("length_mm")
            if psu_length:
                try:
                    psu_length_value = float(psu_length)
                    if psu_length_value > 0:
                        query += f" AND n.max_psu_length_mm >= {psu_length_value}"
                        print(f"🔧 机箱约束: 电源长度 >= {psu_length_value}mm")
                except (ValueError, TypeError):
                    pass
        
        # 记录详细的机箱约束信息到日志
        constraint_details = {
            "组件类型": "机箱",
            "主板版型": state.get("locked_components", {}).get("motherboard", {}).get("form_factor"),
            "散热器类型": state.get("locked_components", {}).get("cooler", {}).get("type"),
            "散热器尺寸": state.get("locked_components", {}).get("cooler", {}).get("radiator_size_mm") or state.get("locked_components", {}).get("cooler", {}).get("height_mm"),
            "显卡长度": state.get("locked_components", {}).get("gpu", {}).get("length_mm"),
            "电源长度": state.get("locked_components", {}).get("psu", {}).get("length_mm")
        }
            
        query += f" RETURN n"
    elif component_type == "psu":
        if ("cpu" in state.get("locked_components", {}) and 
            "gpu" in state.get("locked_components", {})):
            cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
            gpu_tdp_str = state["locked_components"]["gpu"].get("tdp_watt", "0")
            cpu_match = __import__("re").search(r'(\d+)', cpu_tdp_str)
            gpu_match = __import__("re").search(r'(\d+)', gpu_tdp_str)
            cpu_tdp = int(cpu_match.group(1)) if cpu_match else 0
            gpu_tdp = int(gpu_match.group(1)) if gpu_match else 0
            # 更智能的功率计算：基础需求 + 动态安全边际
            base_wattage = cpu_tdp + gpu_tdp
            
            # 检查是否有电源功率降级请求
            if "psu_reduced_safety_margin" in state:
                safety_margin = state["psu_reduced_safety_margin"]
                print(f"🔽 使用降级安全边际: {safety_margin}W")
            else:
                # 根据总功率动态调整安全边际
                if base_wattage <= 300:
                    safety_margin = 100   # 低功耗系统：100W边际
                elif base_wattage <= 450:
                    safety_margin = 200  # 中功耗系统：200W边际  
                else:
                    safety_margin = 200  # 高功耗系统：200W边际
                
            required_wattage = base_wattage + safety_margin
            print(f"💡 智能功率计算: CPU({cpu_tdp}W) + GPU({gpu_tdp}W) + 安全边际({safety_margin}W) = {required_wattage}W")
            query += f" AND CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= {required_wattage}"
        query += f" RETURN n"
    else:
        query += f" RETURN n"

    # 获取当前选择的组件信息，避免选择相同组件
    current_component = state.get("locked_components", {}).get(component_type, {})
    current_price = current_component.get("price", 0)
    current_name = get_component_field(current_component, "name") or ""
    
    # 智能降级策略：获取多个候选项并选择最优降级
    query += f" ORDER BY n.price DESC LIMIT 10"  # 获取多个选项进行智能选择
    
    print(f"=== 智能{component_type}降级替代品查询（预算≤¥{target_budget:.0f}）===")
    print(f"当前组件: {current_name} ¥{current_price}")
    
    try:
        results = execute_query(query, {})
        if not results or len(results) == 0:
            print(f"❌ 未找到{component_type}的降级替代品")
            return None
        
        # 🔧 修复：转换Neo4j查询结果格式
        if results and isinstance(results[0], dict) and 'n' in results[0]:
            print(f"[FORMAT] 智能降级查询格式转换: {len(results)} 条记录")
            results = [item['n'] for item in results if 'n' in item and item['n']]
        
        # 智能选择降级组件
        best_downgrade = select_optimal_downgrade(
            component_type, results, current_component, target_budget, state
        )
        
        if best_downgrade:
            downgrade_name = get_component_field(best_downgrade, "name") or ""
            downgrade_price = best_downgrade.get("price", 0)
            savings = current_price - downgrade_price
            print(f"✅ 智能降级选择: {downgrade_name} ¥{downgrade_price} (节省¥{savings:.0f})")
            return best_downgrade
        else:
            print(f"❌ 无法找到合适的{component_type}降级选择")
            return None
            
    except Exception as e:
        print(f"❌ 查询{component_type}降级替代品失败: {e}")
        return None


def select_optimal_downgrade(component_type: str, candidates: list, current_component: dict, target_budget: float, state: GraphState = None) -> dict:
    """
    智能降级选择算法：从候选组件中选择最优降级选择
    
    评估标准：
    1. 避免选择相同组件
    2. 优先选择性价比最优的降级（价格适中，性能损失最小）
    3. 确保在预算范围内
    """
    if not candidates:
        return None
    
    current_price = current_component.get("price", 0)
    current_name = get_component_field(current_component, "name") or ""
    
    # 过滤候选项
    valid_candidates = []
    for candidate in candidates:
        candidate_price = candidate.get("price", 0)
        candidate_name = get_component_field(candidate, "name") or ""
        
        # 排除条件
        if candidate_price <= 0:                      # 无效价格
            print(f"排除 {candidate_name}: 无效价格¥{candidate_price}")
            continue
        if candidate_price > target_budget:           # 超出预算
            print(f"排除 {candidate_name}: 超出预算¥{candidate_price} > ¥{target_budget}")
            continue
        if candidate_price >= current_price:          # 价格不降反升
            print(f"排除 {candidate_name}: 价格不降¥{candidate_price} >= ¥{current_price}")
            continue
        if candidate_name == current_name:            # 相同组件
            print(f"排除 {candidate_name}: 相同组件名")
            continue
        
        # 计算降级评分
        price_savings = current_price - candidate_price
        savings_ratio = price_savings / current_price
        
        # 根据组件类型调整评分权重
        type_weights = {
            'gpu': 0.8,        # GPU注重性能保持
            'cpu': 0.9,        # CPU降级影响大，保守选择
            'storage': 0.4,    # 存储容量差异可接受
            'ram': 0.6,        # 内存降级影响中等
            'motherboard': 0.7, # 主板功能性降级需谨慎
            'cooler': 0.5,     # 散热器性能差异相对明显
            'psu': 0.8,        # 电源安全性优先
            'case': 0.3        # 机箱主要是外观差异
        }
        
        # 理想节约比例：既要节约预算，又不过度牺牲性能
        optimal_savings_ratio = type_weights.get(component_type, 0.6)
        ratio_deviation = abs(savings_ratio - optimal_savings_ratio)
        
        # 基础降级评分：节约金额重要，但过度节约会扣分
        base_score = price_savings * (1 - ratio_deviation * 2)
        
        # 如果是主板降级，必须检查内存兼容性
        if component_type == 'motherboard' and state and 'ram' in state.get('locked_components', {}):
            current_ram_type = state['locked_components']['ram'].get('ram_type')
            candidate_ram_support = candidate.get('ram_type_supported')
            if current_ram_type and candidate_ram_support and current_ram_type != candidate_ram_support:
                print(f"  - Downgrade Check FAIL: {get_component_field(candidate, 'name') or 'N/A'} supports {candidate_ram_support}, which is incompatible with existing {current_ram_type} RAM.")
                continue

        # AI感知GPU降级评分调整
        if component_type == "gpu":
            current_vram = current_component.get("vram_size_gb", 0)
            candidate_vram = candidate.get("vram_size_gb", 0)
            
            # 如果当前是AI用途，显存损失的惩罚更严重
            if state and state.get("purpose") == "ai":
                if candidate_vram < current_vram and current_vram > 0:
                    vram_loss_ratio = (current_vram - candidate_vram) / current_vram
                    vram_penalty = vram_loss_ratio * 200  # AI用途下显存损失重惩罚
                    base_score -= vram_penalty
                    print(f"AI用途GPU降级：显存从{current_vram}GB降至{candidate_vram}GB，惩罚-{vram_penalty:.1f}")
        
        score = base_score
        
        valid_candidates.append({
            'component': candidate,
            'price_savings': price_savings,
            'savings_ratio': savings_ratio,
            'ratio_deviation': ratio_deviation,
            'score': score
        })
    
    if not valid_candidates:
        print(f"所有候选组件都不满足降级条件")
        return None
    
    # 选择评分最高的降级选择
    best_candidate = max(valid_candidates, key=lambda x: x['score'])
    
    print(f"降级分析: 节约¥{best_candidate['price_savings']:.0f} "
        f"({best_candidate['savings_ratio']*100:.1f}%), 评分: {best_candidate['score']:.1f}")
    
    return best_candidate['component']

def is_selection_sane(state: GraphState, component_type: str, candidate: dict) -> bool:
    """
    最终合理性审查 (第三道防线): 检查一个选择是否符合常识。
    
    修复：增加循环检测，避免Sanity Check死循环
    """
    price = candidate.get('price', 0)
    if price == 0: return True # 价格为0的组件不检查
    
    total_budget = state['total_budget']
    retry_attempts = state.get('retry_attempts', 0)
    
    # 循环检测：如果已经重试太多次，放宽检查标准
    if retry_attempts >= 5:
        print(f"  - Sanity Check RELAXED: 重试{retry_attempts}次后放宽检查标准")
        return True
    
    # 规则1: 任何单个非核心性能件（非CPU/GPU）的价格不应超过总预算的特定比例
    # 主板是一个例外，它可以比较贵
    budget_ratio_limit = 0.18 if retry_attempts < 3 else 0.25  # 重试后放宽
    if component_type in ['case', 'cooler', 'psu'] and price > total_budget * budget_ratio_limit:
        print(f"  - Sanity Check FAILED: {component_type} price (¥{price}) is over {budget_ratio_limit*100:.0f}% of total budget (¥{total_budget}).")
        return False
        
    # 规则2: 散热器的价格不应显著超过CPU价格
    if component_type == 'cooler' and 'cpu' in state['locked_components']:
        cpu_price = state['locked_components']['cpu'].get('price', 0)
        cooler_ratio_limit = 0.8 if retry_attempts < 3 else 1.2  # 重试后放宽
        if cpu_price > 0 and price > cpu_price * cooler_ratio_limit:
            print(f"  - Sanity Check FAILED: Cooler price (¥{price}) is too high compared to CPU price (¥{cpu_price}). Limit: {cooler_ratio_limit*100:.0f}%")
            return False
            
    # 规则3: 电源价格不应超过GPU价格的比例 (如果有GPU)
    if component_type == 'psu' and 'gpu' in state['locked_components']:
        gpu_price = state['locked_components']['gpu'].get('price', 0)
        # 动态调整PSU价格限制：基础50%，重试后逐步放宽到80%
        psu_ratio_limit = min(0.5 + (retry_attempts * 0.1), 0.8)
        if gpu_price > 0 and price > gpu_price * psu_ratio_limit:
            print(f"  - Sanity Check FAILED: PSU price (¥{price}) is over {psu_ratio_limit*100:.0f}% of GPU price (¥{gpu_price}).")
            return False

    return True


import re

def get_platform_entry_costs() -> dict:
    """
    实时查询数据库，获取DDR4和DDR5平台的最低入门成本（CPU + 主板）。
    """
    costs = {}
    
    # 查询DDR5平台 (AM5)
    try:
        min_am5_cpu_q = "MATCH (n:CPU {socket: 'AM5'}) RETURN min(n.price) AS price"
        min_am5_mobo_q = "MATCH (n:Motherboard {socket: 'AM5', ram_type_supported: 'DDR5'}) RETURN min(n.price) AS price"
        
        cpu_res = execute_query(min_am5_cpu_q, {})
        mobo_res = execute_query(min_am5_mobo_q, {})
        
        min_am5_cpu = cpu_res[0].get('price') if cpu_res and cpu_res[0].get('price') else 0
        min_am5_mobo = mobo_res[0].get('price') if mobo_res and mobo_res[0].get('price') else 0
        
        if min_am5_cpu and min_am5_mobo:
            costs['DDR5'] = min_am5_cpu + min_am5_mobo
            print(f"📊 DDR5平台(AM5) 最低成本: CPU¥{min_am5_cpu} + 主板¥{min_am5_mobo} = ¥{costs['DDR5']}")
    except Exception as e:
        print(f"❌ 查询DDR5平台成本失败: {e}")

    # 查询DDR4平台 (AM4)
    try:
        min_am4_cpu_q = "MATCH (n:CPU {socket: 'AM4'}) RETURN min(n.price) AS price"
        min_am4_mobo_q = "MATCH (n:Motherboard {socket: 'AM4', ram_type_supported: 'DDR4'}) RETURN min(n.price) AS price"

        cpu_res = execute_query(min_am4_cpu_q, {})
        mobo_res = execute_query(min_am4_mobo_q, {})

        min_am4_cpu = cpu_res[0].get('price') if cpu_res and cpu_res[0].get('price') else 0
        min_am4_mobo = mobo_res[0].get('price') if mobo_res and mobo_res[0].get('price') else 0
        
        if min_am4_cpu and min_am4_mobo:
            costs['DDR4'] = min_am4_cpu + min_am4_mobo
            print(f"📊 DDR4平台(AM4) 最低成本: CPU¥{min_am4_cpu} + 主板¥{min_am4_mobo} = ¥{costs['DDR4']}")
    except Exception as e:
        print(f"❌ 查询DDR4平台成本失败: {e}")

    # 查询Intel LGA1700平台 (支持DDR4和DDR5)
    try:
        min_lga1700_cpu_q = "MATCH (n:CPU {socket: 'LGA1700'}) RETURN min(n.price) AS price"
        min_lga1700_ddr4_mobo_q = "MATCH (n:Motherboard {socket: 'LGA1700', ram_type_supported: 'DDR4'}) RETURN min(n.price) AS price"
        min_lga1700_ddr5_mobo_q = "MATCH (n:Motherboard {socket: 'LGA1700', ram_type_supported: 'DDR5'}) RETURN min(n.price) AS price"

        cpu_res = execute_query(min_lga1700_cpu_q, {})
        ddr4_mobo_res = execute_query(min_lga1700_ddr4_mobo_q, {})
        ddr5_mobo_res = execute_query(min_lga1700_ddr5_mobo_q, {})

        min_lga1700_cpu = cpu_res[0].get('price') if cpu_res and cpu_res[0].get('price') else 0
        min_lga1700_ddr4_mobo = ddr4_mobo_res[0].get('price') if ddr4_mobo_res and ddr4_mobo_res[0].get('price') else 0
        min_lga1700_ddr5_mobo = ddr5_mobo_res[0].get('price') if ddr5_mobo_res and ddr5_mobo_res[0].get('price') else 0
        
        if min_lga1700_cpu and min_lga1700_ddr4_mobo:
            intel_ddr4_cost = min_lga1700_cpu + min_lga1700_ddr4_mobo
            # 如果Intel DDR4平台比AMD DDR4平台更便宜，或者AMD DDR4不存在，就更新DDR4成本
            if 'DDR4' not in costs or intel_ddr4_cost < costs['DDR4']:
                costs['DDR4'] = intel_ddr4_cost
                print(f"📊 DDR4平台(LGA1700) 最低成本: CPU¥{min_lga1700_cpu} + 主板¥{min_lga1700_ddr4_mobo} = ¥{intel_ddr4_cost}")
        
        if min_lga1700_cpu and min_lga1700_ddr5_mobo:
            intel_ddr5_cost = min_lga1700_cpu + min_lga1700_ddr5_mobo
            # 如果Intel DDR5平台比AMD DDR5平台更便宜，或者AMD DDR5不存在，就更新DDR5成本
            if 'DDR5' not in costs or intel_ddr5_cost < costs['DDR5']:
                costs['DDR5'] = intel_ddr5_cost
                print(f"📊 DDR5平台(LGA1700) 最低成本: CPU¥{min_lga1700_cpu} + 主板¥{min_lga1700_ddr5_mobo} = ¥{intel_ddr5_cost}")
    except Exception as e:
        print(f"❌ 查询Intel LGA1700平台成本失败: {e}")
        
    print(f"✅ 实时平台入门成本查询完成: {costs}")
    return costs

def get_real_time_component_prices(required_components: list) -> dict:
    """
    实时查询数据库获取各组件的价格底线
    支持Redis缓存，TTL 30分钟
    """
    # 尝试从缓存获取价格信息
    cached_prices = cache_manager.get_market_snapshot(required_components, "component_prices")
    if cached_prices is not None:
        return cached_prices
    
    print("🔍 正在查询数据库获取实时组件价格信息...")
    
    price_info = {}
    component_mapping = {
        "cpu": "CPU", "gpu": "GPU", "motherboard": "Motherboard", 
        "ram": "Ram", "storage": "Storage", "psu": "PowerSupply", 
        "cooler": "Cooler", "case": "Case"
    }
    
    for component in required_components:
        if component in component_mapping:
            label = component_mapping[component]
            try:
                # 查询最低价格
                min_query = f"MATCH (n:{label}) RETURN min(n.price) AS min_price"
                min_result = execute_query(min_query, {})
                min_price = min_result[0]['min_price'] if min_result and min_result[0]['min_price'] else 0
                
                # 查询最高价格
                max_query = f"MATCH (n:{label}) RETURN max(n.price) AS max_price"
                max_result = execute_query(max_query, {})
                max_price = max_result[0]['max_price'] if max_result and max_result[0]['max_price'] else 0
                
                # 查询数量
                count_query = f"MATCH (n:{label}) RETURN count(n) AS count"
                count_result = execute_query(count_query, {})
                count = count_result[0]['count'] if count_result else 0
                
                price_info[component] = {
                    "min_price": float(min_price) if min_price else 0,
                    "max_price": float(max_price) if max_price else 0,
                    "count": int(count) if count else 0
                }
                print(f"  {component}: ¥{min_price:.0f} - ¥{max_price:.0f} ({count}个产品)")
                
            except Exception as e:
                print(f"  ❌ 查询{component}价格失败: {e}")
                price_info[component] = {"min_price": 0, "max_price": 0, "count": 0}
    
    # 缓存价格信息
    if price_info:
        cache_manager.cache_market_snapshot(required_components, price_info, "component_prices")
    
    return price_info

def get_ai_budget_plan(user_request: str, budget: int, purpose: str, preferences: list, required_components: list = None, detailed_use_case: str = "", replan_constraints: dict = None, platform_costs: dict = None, bedrock_costs: dict = None, discretionary_budget: float = 0.0, market_snapshot: dict = None, has_personalization: bool = False) -> dict:
    """
    调用LLM来动态生成一个基于市场行情和用户需求的预算分配方案。
    这是"AI预算策略师"的核心函数，用于替代静态预算分配矩阵。
    V2: 采用"基石+优化"模型，AI只负责分配优化预算。
    """
    print("=== 启动AI预算策略师进行顶层战略规划 (V2: 基石+优化模型) ===")
    
    # 处理动态组件选择
    all_components = ["cpu", "motherboard", "gpu", "ram", "storage", "psu", "cooler", "case"]
    if required_components:
        selected_components = [comp for comp in required_components if comp in all_components]
        excluded_components = [comp for comp in all_components if comp not in selected_components]
        print(f"📋 用户选择的组件: {selected_components}")
        print(f"❌ 用户排除的组件: {excluded_components}")
    else:
        selected_components = all_components
        excluded_components = []
        print("📋 用户需要完整配置 (全部8个组件)")
    
    # 组件映射
    component_name_mapping = {
        "cpu": "CPU/处理器", "motherboard": "主板", "gpu": "显卡", "ram": "内存",
        "storage": "存储/硬盘", "psu": "电源", "case": "机箱", "cooler": "散热器"
    }
    
    # 构建动态的组件需求描述
    if selected_components:
        selected_names = [component_name_mapping.get(comp, comp) for comp in selected_components]
        component_requirement = f"用户只需要以下 {len(selected_components)} 个组件: {', '.join(selected_names)}"
        if excluded_components:
            excluded_names = [component_name_mapping.get(comp, comp) for comp in excluded_components]
            component_requirement += f"\n**用户明确不需要**: {', '.join(excluded_names)}"
    else:
        component_requirement = "用户需要完整的电脑配置 (所有组件)"
    
    # 获取实时价格信息
    price_info = get_real_time_component_prices(selected_components)
    
    # 生成数据库快照 - 核心改进！
    db_snapshot = get_database_snapshot(selected_components)
    
    # 获取平台成本信息（如果尚未提供）
    if not platform_costs:
        from budget_planner import get_platform_entry_costs
        platform_costs = get_platform_entry_costs()
    
    # 构建数据快照的prompt部分
    snapshot_prompt_section = "\n**🚨 内部数据参考：数据库实时快照 (Your Ground Truth) 🚨**\n"
    snapshot_prompt_section += "你必须严格依据以下数据进行所有预算和性能等级的判断。'中位价'是判断'主流级'产品的核心基准。\n"
    
    for comp, data in db_snapshot.items():
        p = data['price_dist']
        snapshot_prompt_section += f"\n**- {component_name_mapping.get(comp, comp)}:**\n"
        snapshot_prompt_section += (
            f"  - **整体价格分布**: 最低¥{p['min']:.0f}, 主流(中位价)¥{p['median']:.0f}, 最高¥{p['max']:.0f}\n"
            f"  - (25%-75%价格区间: ¥{p['q1']:.0f} - ¥{p['q3']:.0f}, 产品总数: {p['count']}个)\n"
        )
        
        # 显示详细分类信息
        if 'brands' in data:
            snapshot_prompt_section += f"  - **品牌分类**: "
            brand_info = []
            for brand, brand_data in data['brands'].items():
                brand_info.append(f"{brand}(中位价¥{brand_data['median']:.0f}, {brand_data['count']}个)")
            snapshot_prompt_section += ", ".join(brand_info) + "\n"
        
        if 'platforms' in data:
            snapshot_prompt_section += f"  - **平台分类**: "
            platform_info = []
            for platform, platform_data in data['platforms'].items():
                platform_info.append(f"{platform}(中位价¥{platform_data['median']:.0f}, {platform_data['count']}个)")
            snapshot_prompt_section += ", ".join(platform_info) + "\n"
        
        if 'types' in data:
            snapshot_prompt_section += f"  - **类型分类**: "
            type_info = []
            for type_name, type_data in data['types'].items():
                type_info.append(f"{type_name}(中位价¥{type_data['median']:.0f}, {type_data['count']}个)")
            snapshot_prompt_section += ", ".join(type_info) + "\n"
        
        if 'memory_types' in data:
            snapshot_prompt_section += f"  - **内存类型**: "
            mem_info = []
            for mem_type, mem_data in data['memory_types'].items():
                mem_info.append(f"{mem_type}主板(中位价¥{mem_data['median']:.0f}, {mem_data['count']}个)")
            snapshot_prompt_section += ", ".join(mem_info) + "\n"
        
        if 'interfaces' in data:
            snapshot_prompt_section += f"  - **接口类型**: "
            interface_info = []
            for interface, interface_data in data['interfaces'].items():
                interface_info.append(f"{interface}(中位价¥{interface_data['median']:.0f}, {interface_data['count']}个)")
            snapshot_prompt_section += ", ".join(interface_info) + "\n"
        
        if 'power_ranges' in data:
            snapshot_prompt_section += f"  - **功率档位**: "
            power_info = []
            for power_range, power_data in data['power_ranges'].items():
                power_info.append(f"{power_range}(中位价¥{power_data['median']:.0f}, {power_data['count']}个)")
            snapshot_prompt_section += ", ".join(power_info) + "\n"
        
        if 'form_factors' in data:
            snapshot_prompt_section += f"  - **版型规格**: "
            form_info = []
            for form_factor, form_data in data['form_factors'].items():
                form_info.append(f"{form_factor}(中位价¥{form_data['median']:.0f}, {form_data['count']}个)")
            snapshot_prompt_section += ", ".join(form_info) + "\n"
        
        if 'features' in data:
            for feature_name, values in data['features'].items():
                if len(values) <= 10:  # 避免过长的特性列表
                    snapshot_prompt_section += f"  - **可选{feature_name}**: {values}\n"
                else:
                    snapshot_prompt_section += f"  - **{feature_name}范围**: {values[0]} - {values[-1]} (共{len(values)}种选择)\n"
    
    snapshot_prompt_section += "\n**🔥 数据快照使用铁律 🔥:**\n"
    snapshot_prompt_section += "1. **主流级组件**的预算必须围绕对应组件的**中位价**设定\n"
    snapshot_prompt_section += "2. **入门级组件**的预算必须接近对应组件的**最低价**\n"
    snapshot_prompt_section += "3. **性能级组件**的预算应在**中位价**和**75%分位价**之间\n"
    snapshot_prompt_section += "4. **品牌选择参考**: Intel vs AMD CPU、NVIDIA vs AMD GPU、DDR4 vs DDR5等分类数据\n"
    snapshot_prompt_section += "5. **禁止**脱离数据快照进行凭空估算或'想当然'的预算分配\n"
    snapshot_prompt_section += "6. 你的reasoning中必须引用快照数据来支撑每个决策\n\n"
    
    # 构建市场价格信息字符串
    market_price_info = "**当前市场价格信息（实时数据）：**\n"
    total_min_cost = 0
    for component in selected_components:
        if component in price_info:
            info = price_info[component]
            market_price_info += f"- {component_name_mapping.get(component, component)}: ¥{info['min_price']:.0f} - ¥{info['max_price']:.0f} (共{info['count']}个产品)\n"
            total_min_cost += info['min_price']
        else:
            market_price_info += f"- {component_name_mapping.get(component, component)}: 价格信息获取失败\n"
    
    # 添加绝对强制性规则（按照文档建议）
    market_price_info += f"""
**🚨 绝对强制性规则（不可违反）🚨:**
1. **硬性底价约束**: 你制定的预算分配方案中，为任何一个组件分配的**最终预算金额**，绝对不能低于其在上方"当前市场价格信息"中显示的**min_price**。
2. **优先级最高**: 这是硬性约束，优先级高于一切性能或用途的考量。
3. **预算充足性检查**: 所有组件最低价格总和为¥{total_min_cost:.0f}，如果总预算¥{budget}不足以满足，你必须在reasoning中明确指出。
4. **底线之上优化**: 只有在满足所有组件最低价格的基础上，再根据用户用途进行预算比例的优化分配。

**违反此规则的后果**: 将导致整个配置流程失败，出现"贫穷死锁"问题。
"""
    
    # 🔥 新增：构建个性化价格信息部分
    personalization_info = ""
    if has_personalization and market_snapshot:
        personalization_info = "\n**🎨 个性化价格参考（重要！）🎨**\n"
        personalization_info += "用户有个性化需求，以下是个性化组件的专门价格信息，您必须基于这些价格进行预算分配：\n\n"
        
        for component, data in market_snapshot.items():
            if "personalized_data" in data:
                personalized_data = data["personalized_data"]
                component_display_name = component_name_mapping.get(component, component)
                
                # 个性化整体价格
                if "personalized_price_dist" in personalized_data:
                    price_dist = personalized_data["personalized_price_dist"]
                    premium_rate = data.get("premium_rate", 0)
                    
                    personalization_info += f"**- {component_display_name} (个性化):**\n"
                    personalization_info += f"  - **个性化价格区间**: ¥{price_dist['min']:.0f} - ¥{price_dist['max']:.0f}\n"
                    personalization_info += f"  - **个性化中位价**: ¥{price_dist['median']:.0f} (相比标准产品溢价: {premium_rate:+.1%})\n"
                    personalization_info += f"  - **可选产品数**: {price_dist['count']}个\n"
                
                # 个性化品牌价格
                if "personalized_brands" in personalized_data:
                    for brand, brand_data in personalized_data["personalized_brands"].items():
                        personalization_info += f"  - **{brand}品牌个性化**: ¥{brand_data['min']:.0f} - ¥{brand_data['max']:.0f} (中位价: ¥{brand_data['median']:.0f}, {brand_data['count']}个产品)\n"
                
                # 个性化兼容性分类价格
                if "personalized_memory_types" in personalized_data:
                    for ram_type, ram_data in personalized_data["personalized_memory_types"].items():
                        personalization_info += f"  - **{ram_type}支持个性化**: ¥{ram_data['min']:.0f} - ¥{ram_data['max']:.0f} (中位价: ¥{ram_data['median']:.0f})\n"
                
                if "personalized_form_factors" in personalized_data:
                    for form_factor, ff_data in personalized_data["personalized_form_factors"].items():
                        personalization_info += f"  - **{form_factor}规格个性化**: ¥{ff_data['min']:.0f} - ¥{ff_data['max']:.0f} (中位价: ¥{ff_data['median']:.0f})\n"
                
                if "personalized_types" in personalized_data:
                    for type_name, type_data in personalized_data["personalized_types"].items():
                        personalization_info += f"  - **{type_name}类型个性化**: ¥{type_data['min']:.0f} - ¥{type_data['max']:.0f} (中位价: ¥{type_data['median']:.0f})\n"
                
                personalization_info += "\n"
        
        personalization_info += "**🚨 个性化预算分配铁律 🚨:**\n"
        personalization_info += "1. **优先使用个性化价格**: 对于有个性化需求的组件，必须基于上述个性化价格区间进行预算分配\n"
        personalization_info += "2. **溢价预算保障**: 如果个性化价格明显高于标准价格，必须相应增加该组件的预算分配\n"
        personalization_info += "3. **可行性保证**: 确保分配的预算能够覆盖个性化产品的中位价，避免用户需求无法满足\n"
        personalization_info += "4. **平衡调整**: 为个性化组件增加预算时，可适当减少非个性化组件的预算进行平衡\n\n"
    
    # 构建重规划提示词部分（支持多目标约束和常识金规反馈）
    replan_prompt_section = ""
    if replan_constraints:
        constraint_type = replan_constraints.get('type', 'single')
        
        if constraint_type == 'golden_rules_feedback':
            # 常识金规反馈处理
            reason = replan_constraints.get('reason', '')
            replan_prompt_section = f"""
**!!! 常识金规违规反馈 !!!**
{reason}

**请特别注意：**
1. 严格检查你的预算分配是否符合上述"装机常识金规"
2. 重新审视每个组件的预算占比，确保没有违反硬性限制
3. 在你的`reasoning`中详细说明你如何修正了违规问题
4. 确保核心性能组件（CPU+GPU）获得了足够的预算份额

"""
        elif constraint_type == 'multi_component':
            # 多组件约束处理
            constraints = replan_constraints.get('constraints', {})
            replan_attempt = replan_constraints.get('replan_attempt', 1)
            reason = replan_constraints.get('reason', '')
            
            constraints_list = []
            for comp, min_price in constraints.items():
                constraints_list.append(f"`{comp}` 预算 ≥ ¥{min_price:.0f}")
            
            replan_prompt_section = f"""
**!!! 超级重要：多目标约束战略重规划 (第{replan_attempt}次) !!!**
你的之前多次预算方案都失败了，陷入了"按下葫芦浮起瓢"的问题。现在必须**同时满足所有约束**，避免死循环。

失败原因：{reason}

**你必须遵守以下所有硬性约束：**
{chr(10).join([f"{i+1}. {constraint}" for i, constraint in enumerate(constraints_list)])}

**关键要求：**
1. **同时满足**上述所有约束，不允许为了满足一个而牺牲另一个
2. 在满足所有硬性约束的前提下，重新平衡其他组件的预算
3. 在你的`reasoning`中，必须解释你如何**平衡多个约束**，做出了哪些权衡
4. **这是避免死循环的最后机会**，必须制定一个能同时满足所有约束的可行方案

"""
        else:
            # 单组件约束处理（保持原有逻辑）
            component = replan_constraints.get('component', 'unknown')
            min_price = replan_constraints.get('min_price', 0)
            reason = replan_constraints.get('reason', '')
            replan_prompt_section = f"""
**!!! 重要：战略重规划指示 !!!**
你之前的预算方案已失败，因为在当前市场环境下，`{component}`组件最便宜的型号也需要 **{min_price:.0f}元**。
失败原因：{reason}

现在，你的任务是**从头开始**，创建一个全新的、可行的预算分配方案。
**你必须遵守以下硬性规则：**
1.  为 `{component}` 分配的预算，其金额**绝对不能低于 {min_price:.0f}元**。
2.  在满足上述规则的前提下，重新平衡所有其他组件的预算，并依然要尽力满足用户的核心任务："{detailed_use_case if detailed_use_case else purpose}"。
3.  在你的`reasoning`中，必须解释你为了满足这个新的硬性约束，做出了哪些权衡和牺牲。
4.  **这是一次完全的重新规划，不要被之前的预算分配思路束缚。**

"""

    # 构建平台成本提示词部分
    platform_costs_section = ""
    if platform_costs:
        platform_costs_section += "\n**⚡ 实时平台入门成本 (来自数据库的真实数据) ⚡:**\n"
        if 'DDR5' in platform_costs:
            platform_costs_section += f"- **DDR5 平台 (CPU + 主板) 最低预算要求: ¥{platform_costs['DDR5']:.0f}**\n"
        if 'DDR4' in platform_costs:
            platform_costs_section += f"- **DDR4 平台 (CPU + 主板) 最低预算要求: ¥{platform_costs['DDR4']:.0f}**\n"
        platform_costs_section += "**这是你决策的基石，必须严格遵守！**\n\n"

    # 构建专业的预算规划提示词
    prompt_template = f"""
你是一位数据驱动的顶级电脑配置专家，你的核心任务是为用户打造最具性价比和合理性的配置。

**🎯 你的核心目标**
在一个给定的"可优化预算"下，为用户的**特定任务**找到**性能最强、最合理**的升级路径。你的目标是**最大化性价比**，把钱花在刀刃上。

{personalization_info}

**🧠 重要：请启用深度思考模式 🧠**
在回答之前，请花时间仔细思考和分析。你的预算分配决策将直接影响用户的配置质量。
请展示你的完整思考过程，包括：分析用户需求→研究市场数据→评估性能等级→制定策略→计算预算→验证合规性。

{snapshot_prompt_section}

**👑 预算分配黄金三角 (The Golden Trio of Budget Allocation) 👑**
作为顶级专家，你必须始终基于以下三个核心原则进行综合决策，以制定出既满足当前需求又具备未来潜力的完美配置。

**原则一：通用目的原则 (The Purpose Principle) - 决定预算的"形状"**
- **这是最高准则！** 用户的通用目的 (`purpose`) 决定了预算分配的基本结构。
- **对于 `gaming`（游戏）目的**：**显卡(GPU)是性能的灵魂**。在确定了一个"够用且出色"的CPU后，剩余的性能预算**必须优先、且最大化地**分配给GPU。这是为了确保电脑在未来几年内都能应对新的3A大作。
- **对于 `production`（生产力）目的**：CPU、内存(RAM)通常是核心，预算应向它们倾斜。
- **对于 `ai`（人工智能）目的**：GPU（特别是显存容量）和内存(RAM)是核心。

**原则二：预算最大化原则 (The Budget Maximization Principle) - 决定配置的"高度"**
- 你的目标是**聪慧地花光用户的每一分钱**，打造出该预算下最强的机器，而不是简单满足最低要求后为用户"省钱"。
- **更高预算 = 更强配置**：同样是"游戏"目的，20000元的预算必须配出比10000元预算强得多的电脑。你不应该因为用户只提了一个老游戏，就给出一个5000元水平的配置方案。

**原则三：具体场景原则 (The Specificity Principle) - 作为"智能微调"**
- 用户的具体游戏或任务 (`detailed_use_case`) 是用来**微调**预算分配，而不是**限制**性能上限。
- **它帮助你做出更聪明的"同级选择"**。例如：
    - **场景**: 预算10000元，目的`gaming`，具体游戏《星际争霸2》。
    - **❌ 错误思维**: "《星际争霸2》不吃显卡，所以我给GPU分配2000元入门预算就够了。"
    - **✅ 正确思维**: "用户的核心目的是**游戏**，预算是**10000元**。我必须构建一台强大的万元游戏主机。因为他提到了《星际争霸2》，这个游戏对CPU单核和高频内存敏感。所以，在分配CPU预算时（遵循下面的'CPU甜点区'原则），我会选择一个单核性能强劲的型号；在选择内存时，我会确保频率足够高。但是，**GPU的预算依然要占据大头（例如4000元）**，因为这台电脑必须能玩未来的新游戏，这才是'游戏电脑'的真正含义。"

**总结：你的思考流程应该是 `通用目的` (定结构) -> `预算总额` (定档次) -> `具体场景` (做微调)。**

**🎯 游戏电脑专项指令：CPU预算"甜点区"原则 (CPU Budget "Sweet Spot" Principle)**
这个原则是**"通用目的原则"**在游戏场景下的具体执行方法：
- **核心思想**：独立且优先地确定CPU预算，将其锚定在市场的"甜点区"，然后将剩余预算的大头全力投入GPU。
- **数据化决策**：
    - **主流游戏配置 (如10000元预算)**：CPU预算应**围绕数据库快照中的`中位价(median)`**设定。
    - **高端游戏配置 (如20000元预算)**：CPU预算可适当提高，但**一般不应超过`75%分位价(q3)`**。

{replan_prompt_section}

{platform_costs_section}

**🚨 装机常识金规 (Golden Rules of PC Building) 🚨**
作为一名专家，你必须将以下行业共识作为你预算分配的最高准则，其优先级高于一切！

1.  **性能核心优先原则**: 对于 **游戏(gaming)** 或 **生产力(production)** 配置，**CPU和GPU**是性能核心。它们的预算总和**必须占据总预算的50%以上**（通常在60%-70%之间）。

2.  **辅助组件预算硬顶原则**: 
    *   **机箱(Case)**：主要影响外观和散热风道，其预算占比**绝不能超过8%**。对于万元以下配置，通常应在5%以内。
    *   **电源(PSU)**：是系统的基石，但其预算应与功耗需求匹配，而非盲目堆高。预算占比**绝不能超过10%**。
    *   **散热器(Cooler)**：预算应与CPU的TDP和价格相匹配，通常**不应超过CPU预算的30%**。

3.  **平台平衡原则**:
    *   **主板(Motherboard)**的预算应与**CPU**相匹配。廉价的CPU搭配昂贵的主板是巨大的浪费。主板预算通常是CPU预算的**60%到100%**之间。

**违反后果**: 任何违反上述金规的预算方案都将被视为**不专业**和**不可行**的，并会被系统驳回。请在你的`reasoning`中解释你是如何遵守这些规则的。

**用户信息:**
- **总预算:** {budget}元
- **用户的核心具体任务:** "{detailed_use_case if detailed_use_case else '未提供'}"
- **任务分类:** "{purpose}"
- **品牌偏好:** {', '.join(preferences) if preferences else '无'}
- **组件需求:** {component_requirement}

**🎯 你的战略规划任务 (新模式)**
我们的系统已经计算出搭建这套配置的"基石预算"（即购买所有必需组件最低价型号的总和），并从总预算中预留了这部分资金。

{f'''- **用户总预算:** {budget}元
- **必需组件基石总价:** {sum(bedrock_costs.values()):.0f}元
- **可供你分配的"可优化预算":** {discretionary_budget:.0f}元

你的核心任务是，将这笔 **{discretionary_budget:.0f}元 的"可优化预算"**，以比例的形式，最智能地分配给以下各个组件。

**决策流程：**
1. **判定性能等级**: 首先，根据 **{budget}元的总预算** 和数据库快照，判断这台电脑应该属于哪个性能等级（如：主流级、性能级、旗舰级）。
2. **分配优化预算**: 然后，将 **{discretionary_budget:.0f}元** 的优化预算，按照你对该性能等级的理解进行分配。例如，对于旗舰游戏电脑，你应该将大部分优化预算投入到GPU和CPU上，将它们从"能用"的基石水平提升到"卓越"的旗舰水平。
3. **输出比例**: 最后，输出你对这笔"可优化预算"的分配**比例**。系统会自动将你分配的优化金额加到每个组件的基石预算上，形成最终预算。''' if bedrock_costs and discretionary_budget > 0 else '''
**传统预算分配任务**
1. **任务性能定级 (Performance Tiering)**: 根据用户的核心具体任务，从入门级、主流级、性能级、旗舰级中选择一个性能等级。
2. **诊断硬件瓶颈。** 你需要了解不同游戏和应用的硬件特性：
   - 《星际争霸2》：CPU密集型游戏，极度依赖CPU单核性能和高频内存，对GPU要求不高 → **主流级**
   - 《英雄联盟》《文明5》等老游戏：对硬件要求较低 → **入门级到主流级**
   - 3A单机游戏：GPU为重点，需要高性能显卡 → **性能级到旗舰级**
   - AI/机器学习：显存容量最重要，DDR5平台带宽优势明显 → **性能级到旗舰级**
   - 视频剪辑：GPU编码、大容量内存、快速存储都很重要 → **性能级**'''}
3. **⚡ 强制性预算驱动平台选择 (绝对不可违反) ⚡:**
   
   **唯一正确的流程：先分配预算→根据预算确定平台**
   
   **第一步：基于用户需求分配所有组件的预算比例。**
   - 根据用户的具体任务需求，为所有8个组件分配预算比例
   - 计算出CPU和主板的预算总和
   
   **第二步：根据CPU+主板预算总和，强制确定平台类型。**
   - 计算你为`cpu`和`motherboard`分配的预算总和
   - **绝对强制的判断逻辑（含15%安全边际，不允许任何例外）：**
   
   {f"**如果 CPU+主板预算总和 ≥ ¥{platform_costs.get('DDR5', 9999) * 1.15:.0f}** (DDR5最低成本 × 1.15) → platform_recommendation **必须**是 `\"DDR5\"`" if platform_costs and 'DDR5' in platform_costs else ""}
   {f"**如果 CPU+主板预算总和 < ¥{platform_costs.get('DDR5', 9999) * 1.15:.0f}** (DDR5最低成本 × 1.15) → platform_recommendation **必须**是 `\"DDR4\"`" if platform_costs and 'DDR5' in platform_costs else ""}
   {f"**同时确保DDR4平台也满足安全边际：CPU+主板预算总和 ≥ ¥{platform_costs.get('DDR4', 999) * 1.15:.0f}** (DDR4最低成本 × 1.15)" if platform_costs and 'DDR4' in platform_costs else ""}
   
   **⚠️ 绝对禁止条款：**
   - **禁止**以"未来扩展性"、"性能优势"等任何理由推翻上述数学判断
   - **禁止**先选择平台再调整预算来"迎合"平台选择
   - **禁止**输出任何自相矛盾的结果
   - 你的`platform_recommendation`**必须且只能**由CPU+主板预算总和的数学计算结果决定
   
   **⚠️ 重要平台兼容性约束：**
   - Intel LGA1700平台：同时支持DDR4和DDR5，可以根据预算灵活选择
   - AMD AM4平台：只支持DDR4内存，如果选择AM4 CPU必须搭配DDR4平台
   - AMD AM5平台：只支持DDR5内存，如果选择AM5 CPU必须搭配DDR5平台
   - 选择平台时必须考虑CPU插槽的内存支持情况，不能出现AM5配DDR4的错误组合
   
   **⚠️ 内存频率兼容性重要提醒：**
   - **AMD平台内存频率限制**：AMD平台（AM4/AM5）对高频内存支持较差，经常出现分频问题
   - **AMD平台推荐频率**：选择AMD平台时，内存频率应控制在7000MHz以下，最好选择3200-6400MHz范围
   - **Intel平台内存频率**：Intel平台对高频内存支持较好，可以选择更高频率的内存
   - **避免性能浪费**：AMD平台选择超过6400MHz的高频内存通常无法达到标称性能，造成预算浪费
4. **输出定制化的预算分配JSON。** 你的分配方案必须反映你对具体任务的分析。例如：
   - 为《星际争霸2》配置：CPU和内存预算比例应显著高于常规游戏配置，GPU预算可以降低
   - 为AI配置：GPU显存容量优先，分配最大预算比例
   - 为3A游戏配置：GPU为重点，占预算40-50%

{market_price_info}

**平台价格差异:**
- DDR5主板通常比DDR4贵200-400元
- DDR5内存比DDR4贵约100-300元  
- 但DDR5的性能提升在某些场景下值得额外投资
- **重要：**请根据用户的实际需求和预算进行合理分配，不要轻易放弃用户选择的硬件组件

**输出要求:** 请严格按照以下JSON格式返回你的预算分配方案。

**重要:** 你只需要为用户选择的组件分配预算，用户未选择的组件请不要包含在JSON中。
**所有选择组件的预算比例总和必须精确等于1.0**

**预算分配原则：**
1. **尊重用户选择：**用户选择了哪些组件，就必须为这些组件分配合理的预算
2. **基于实际需求：**根据具体使用场景（如《文明5》游戏）调整各组件的预算比例
3. **市场价格导向：**确保分配的预算能够购买到相应组件的合适产品

**⚠️ reasoning字段强制性要求：**
你必须进行逐步思考和推理。在你的reasoning中，你**必须**清晰地展示你遵循"预算分配黄金三角"的完整思考链条：

1.  **通用目的分析 (Purpose Analysis)**：首先点明用户的核心目的是什么（如`gaming`），并阐述基于这个目的，预算分配的基本结构（如"GPU优先"）。
2.  **预算与性能定级 (Budget & Tiering)**：根据用户的总预算，结合数据库快照，确定这台电脑在当前市场应达到的性能等级（主流级、性能级、旗舰级）。解释为什么这个预算对应这个等级。
3.  **具体场景微调 (Specificity Fine-tuning)**：分析具体游戏/任务（`detailed_use_case`）如何影响你的组件选择策略。明确说明这只是微调，**不会降低**为通用目的和总预算所确定的整体性能等级。
4.  **预算分配策略与数据引用**：
    - **对于游戏配置**，必须先执行 **"CPU甜点区"验证**：引用CPU中位价，解释你如何锚定了一个合理的CPU预算。
    - 解释你如何将剩余的性能预算**最大化地分配给GPU**，以确保未来游戏性能。
    - 引用数据快照中的具体数字来支撑你对其他组件的预算分配。
5.  **平台选择验证**：包含以下数学验证过程：
   - 明确写出CPU预算比例和主板预算比例
   - 计算CPU+主板预算总和的具体金额
   - 计算含15%安全边际的平台成本阈值（即：平台最低成本 × 1.15）
   - 说明预算总和与安全边际阈值的比较结果
   - 基于数学比较结果解释platform_recommendation的选择
   - **必须提及**："考虑15%安全边际，确保预算分配能够应对市场价格波动"

{f'''**重要：必须严格按照以下JSON格式输出，确保格式完整正确！**

**JSON输出格式 (新模式 - 基石+优化):** 
请注意：
1. 你现在分配的是"可优化预算"的比例，总和必须为1.0
2. 必须包含所有三个字段：discretionary_budgets_ratio, platform_recommendation, reasoning
3. 使用标准JSON格式，不要添加任何markdown代码块标记

{{
  "discretionary_budgets_ratio": {{
    "cpu": 0.25,
    "gpu": 0.50,
    "motherboard": 0.05,
    "ram": 0.10,
    "storage": 0.0,
    "psu": 0.05,
    "cooler": 0.03,
    "case": 0.02
  }},
  "platform_recommendation": "DDR5",
  "reasoning": "【性能等级判定】根据总预算{budget}元，此配置定位为高端性能级游戏主机。【优化预算分配策略】总计{discretionary_budget:.0f}元的可优化预算中，我将50%（约{discretionary_budget*0.5:.0f}元）分配给GPU，25%（约{discretionary_budget*0.25:.0f}元）分配给CPU，将这两个核心组件从入门级提升至高端。剩余预算用于升级内存和电源，确保平台稳定。存储、主板和机箱使用基石预算即可满足需求，不分配额外优化预算。【平台推荐】考虑15%安全边际，确保预算分配能够应对市场价格波动。"
}}

**🔥 关键要求：作为thinking模型，请在内部思考分析完成后，必须将最终的JSON结果输出到响应内容中！**
**不要只进行内部思考而不输出结果！必须输出完整的JSON到响应中！**

请直接输出上述JSON格式，不要包含任何其他文字说明或代码块标记！''' if bedrock_costs and discretionary_budget > 0 else '''**重要：必须严格按照以下JSON格式输出，确保格式完整正确！**

**JSON输出格式 (传统模式):** 
请注意：
1. 分配的是总预算的比例，总和必须为1.0
2. 必须包含所有三个字段：component_budgets_ratio, platform_recommendation, reasoning
3. 使用标准JSON格式，不要添加任何markdown代码块标记

{
  "component_budgets_ratio": {
    "cpu": 0.15,
    "gpu": 0.48,
    "motherboard": 0.12,
    "ram": 0.12,
    "storage": 0.05,
    "psu": 0.04,
    "cooler": 0.02,
    "case": 0.02
  },
  "platform_recommendation": "DDR5",
  "reasoning": "【性能等级判定】根据总预算''' + str(budget) + '''元，此配置定位为主流级游戏配置。【预算分配策略】GPU占用48%预算确保游戏性能，CPU占用15%提供充足处理能力。【平台推荐】考虑15%安全边际，确保预算分配能够应对市场价格波动。"
}

**🔥 关键要求：作为thinking模型，请在内部思考分析完成后，必须将最终的JSON结果输出到响应内容中！**
**不要只进行内部思考而不输出结果！必须输出完整的JSON到响应中！**

请直接输出上述JSON格式，不要包含任何其他文字说明或代码块标记！'''}

"""
    
    try:
        print("🤖 正在调用LLM进行智能预算规划...")
        
        # 🔧 修复：使用工厂函数调用LLM，避免连接池污染
        from langchain_core.messages import HumanMessage
        from tools import get_thinking_llm
        import json
        import re
        
        try:
            # 创建新的LLM实例，避免连接池污染
            print("🤖 正在创建新的LLM实例...")
            llm_instance = get_thinking_llm()
            print(f"✅ LLM实例创建成功，类型: {type(llm_instance)}")
            
            # 📊 调试：检查提示词长度
            print(f"📊 提示词长度: {len(prompt_template)} 字符")
            print(f"📊 提示词预览（前200字符）: {prompt_template[:200]}...")
            
            # 调用LLM
            print("🚀 正在调用LLM...")
            response = llm_instance.invoke([HumanMessage(content=prompt_template)])
            print(f"✅ LLM调用完成，响应类型: {type(response)}")
            
            # 🔍 详细检查响应内容 - 增强版调试
            actual_content = None
            
            # 首先显示完整的响应对象信息用于诊断
            print("=" * 80)
            print("🔍 LLM完整响应对象调试信息:")
            print(f"📋 响应类型: {type(response)}")
            print(f"📋 响应字符串表示: {str(response)}")
            print(f"📋 响应repr: {repr(response)}")
            
            # 显示主要属性
            if hasattr(response, 'content'):
                content_length = len(response.content) if response.content else 0
                print(f"📊 content字段长度: {content_length}")
                print(f"📊 content字段内容: '{response.content}'")
                if content_length > 0:
                    actual_content = response.content
                else:
                    print("⚠️ content字段为空")
            else:
                print("❌ 没有content属性")
            
            # 详细检查additional_kwargs
            if hasattr(response, 'additional_kwargs'):
                print(f"📋 additional_kwargs keys: {list(response.additional_kwargs.keys())}")
                for key, value in response.additional_kwargs.items():
                    print(f"  - {key}: {value}")
                    
            # 详细检查response_metadata  
            if hasattr(response, 'response_metadata'):
                print(f"📋 response_metadata keys: {list(response.response_metadata.keys())}")
                for key, value in response.response_metadata.items():
                    if key == 'token_usage':
                        print(f"  - {key}: {value}")
                    else:
                        print(f"  - {key}: {str(value)[:200]}...")  # 限制长度避免过长
                        
            # 检查usage_metadata
            if hasattr(response, 'usage_metadata'):
                print(f"📋 usage_metadata: {response.usage_metadata}")
            
            print("=" * 80)
                
            # 🔧 增强：如果content为空，尝试从其他字段获取内容
            if not actual_content or not actual_content.strip():
                print("🔧 开始诊断和修复空响应问题...")
                
                # 🚨 关键检查：refusal字段 - 这可能是API拒绝的原因
                if hasattr(response, 'additional_kwargs') and response.additional_kwargs.get('refusal'):
                    refusal_content = response.additional_kwargs['refusal']
                    print(f"🚨 检测到API拒绝响应！")
                    print(f"🚨 拒绝原因: {refusal_content}")
                    print(f"🚨 这可能是由于以下原因:")
                    print(f"   1. 提示词内容触发了安全过滤")  
                    print(f"   2. thinking模型的特定限制")
                    print(f"   3. API配置问题")
                    
                    # 如果是拒绝，我们需要调整策略
                    if refusal_content:
                        print("🔧 尝试使用简化的提示词重新生成...")
                        # 创建一个简化的、不容易触发过滤的提示词
                        simplified_prompt = f"""
你是一位预算分配专家，需要为电脑配置分配预算。

总预算: {budget}元
需要分配的组件: {required_components}

请按以下JSON格式输出预算分配比例（总和必须为1.0）:
{{
  "discretionary_budgets_ratio": {{
    "cpu": 0.25,
    "gpu": 0.40,
    "motherboard": 0.12,
    "ram": 0.08,
    "storage": 0.06,
    "psu": 0.05,
    "cooler": 0.02,
    "case": 0.02
  }},
  "platform_recommendation": "DDR4",
  "reasoning": "基于预算合理分配各组件比例"
}}
"""
                        try:
                            retry_response = llm_instance.invoke([HumanMessage(content=simplified_prompt)])
                            if retry_response.content and retry_response.content.strip():
                                actual_content = retry_response.content
                                print("✅ 使用简化提示词成功获得响应")
                                response = retry_response
                            else:
                                print("❌ 即使使用简化提示词也被拒绝")
                        except Exception as e:
                            print(f"❌ 简化提示词重试失败: {e}")
                
                # 检查additional_kwargs的其他字段
                if not actual_content and hasattr(response, 'additional_kwargs') and response.additional_kwargs:
                    print(f"🔍 检查additional_kwargs其他字段: {response.additional_kwargs.keys()}")
                    # 一些thinking模型可能将内容放在这里
                    for key in ['content', 'text', 'output', 'result', 'message']:
                        if key in response.additional_kwargs and response.additional_kwargs[key]:
                            actual_content = response.additional_kwargs[key]
                            print(f"✅ 在additional_kwargs['{key}']中找到内容")
                            break
                
                # 检查response_metadata
                if not actual_content and hasattr(response, 'response_metadata') and response.response_metadata:
                    print(f"🔍 检查response_metadata: {response.response_metadata.keys()}")
                    for key in ['content', 'text', 'output', 'result', 'choices']:
                        if key in response.response_metadata:
                            meta_content = response.response_metadata[key]
                            if isinstance(meta_content, str) and meta_content.strip():
                                actual_content = meta_content
                                print(f"✅ 在response_metadata['{key}']中找到内容")
                                break
                            elif isinstance(meta_content, list) and meta_content:
                                # 处理choices格式
                                if key == 'choices' and len(meta_content) > 0:
                                    if isinstance(meta_content[0], dict) and 'message' in meta_content[0]:
                                        message_content = meta_content[0]['message'].get('content', '')
                                        if message_content and message_content.strip():
                                            actual_content = message_content
                                            print(f"✅ 在response_metadata['choices'][0]['message']['content']中找到内容")
                                            break
                
                # 检查其他可能的属性
                if not actual_content:
                    print(f"🔍 响应对象所有属性: {[attr for attr in dir(response) if not attr.startswith('_')]}")
                    for attr_name in ['text', 'output', 'result']:
                        if hasattr(response, attr_name):
                            attr_value = getattr(response, attr_name)
                            if isinstance(attr_value, str) and attr_value.strip():
                                actual_content = attr_value
                                print(f"✅ 在response.{attr_name}中找到内容")
                                break
                
            # 最终检查和诊断
            if not actual_content or not actual_content.strip():
                print("🔧 执行最终诊断...")
                
                # 检查是否有token生成但content为空
                output_tokens = 0
                if hasattr(response, 'usage_metadata') and response.usage_metadata.get('output_tokens'):
                    output_tokens = response.usage_metadata.get('output_tokens', 0)
                elif hasattr(response, 'response_metadata') and response.response_metadata.get('token_usage'):
                    output_tokens = response.response_metadata['token_usage'].get('completion_tokens', 0)
                
                if output_tokens > 0:
                    print(f"⚠️ 模型生成了{output_tokens}个token但content为空")
                    print("🔧 这是thinking模型的已知问题：输出都在内部思考中")
                    
                    # 检查finish_reason
                    finish_reason = None
                    if hasattr(response, 'response_metadata'):
                        finish_reason = response.response_metadata.get('finish_reason')
                        print(f"📋 finish_reason: {finish_reason}")
                    
                    # 最后尝试直接调用结构化LLM
                    print("🔄 尝试切换到结构化LLM获取响应...")
                    try:
                        from tools import get_structured_llm
                        structured_llm = get_structured_llm()
                        
                        # 使用极简化的提示词
                        minimal_prompt = f"""请为预算{budget}元的电脑配置分配各组件预算比例，需要组件：{required_components}

输出JSON格式：
{{
  "discretionary_budgets_ratio": {{"cpu": 0.25, "gpu": 0.40, "motherboard": 0.12, "ram": 0.08, "storage": 0.06, "psu": 0.05, "cooler": 0.02, "case": 0.02}},
  "platform_recommendation": "DDR4", 
  "reasoning": "基于预算分配"
}}"""
                        
                        structured_response = structured_llm.invoke([HumanMessage(content=minimal_prompt)])
                        if structured_response.content and structured_response.content.strip():
                            actual_content = structured_response.content
                            print("✅ 结构化LLM成功获得响应")
                            response = structured_response
                        else:
                            print("❌ 结构化LLM也返回空响应")
                    except Exception as e:
                        print(f"❌ 结构化LLM调用失败: {e}")
                
                # 如果仍然没有内容，抛出详细的错误
                if not actual_content or not actual_content.strip():
                    error_details = {
                        'output_tokens': output_tokens,
                        'finish_reason': finish_reason,
                        'response_type': str(type(response)),
                        'has_refusal': bool(hasattr(response, 'additional_kwargs') and response.additional_kwargs.get('refusal'))
                    }
                    raise ValueError(f"LLM thinking模型返回空响应，详细信息: {error_details}")
            else:
                # 更新response.content确保后续处理正常
                if actual_content != response.content:
                    print(f"🔧 从其他字段获取到内容，更新response.content")
                    response.content = actual_content
            
        except Exception as llm_error:
            print(f"❌ LLM调用过程中发生错误: {type(llm_error).__name__}: {llm_error}")
            print(f"🔍 错误详情: {str(llm_error)}")
            raise llm_error
        
        # 解析JSON响应
        try:
            # 🔧 改进JSON提取逻辑，优先使用更可靠的方法
            json_string = None
            content = response.content
            
            print(f"🔍 LLM完整响应内容: {content}")
            
            # 方法1: 尝试markdown代码块格式（最可靠）
            json_match = re.search(r'```json\s*\n([\s\S]*?)\n\s*```', content, re.DOTALL)
            if json_match:
                json_string = json_match.group(1).strip()
                print("📊 使用方法1（markdown代码块）提取JSON")
            
            # 方法2: 寻找第一个{，然后平衡括号匹配到对应的}
            if not json_string:
                first_brace = content.find('{')
                if first_brace != -1:
                    brace_count = 0
                    start_pos = first_brace
                    
                    for i, char in enumerate(content[first_brace:], start=first_brace):
                        if char == '{':
                            brace_count += 1
                        elif char == '}':
                            brace_count -= 1
                            if brace_count == 0:  # 找到匹配的结束括号
                                json_string = content[start_pos:i+1]
                                print("📊 使用方法2（平衡括号匹配）提取JSON")
                                break
            
            # 方法3: 如果前面都失败，尝试贪婪正则匹配
            if not json_string:
                json_match = re.search(r'\{[\s\S]*\}', content, re.DOTALL)
                if json_match:
                    json_string = json_match.group(0)
                    print("📊 使用方法3（贪婪正则匹配）提取JSON")
            
            # 方法4: 尝试寻找多个可能的JSON块，选择最大的一个
            if not json_string:
                all_json_matches = re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', content)
                if all_json_matches:
                    # 选择最长的匹配项
                    json_string = max(all_json_matches, key=len)
                    print("📊 使用方法4（多JSON块选择）提取JSON")
            
            if not json_string:
                raise ValueError(f"LLM返回的响应中未找到有效的JSON格式。完整响应内容: {content}")
            
            print(f"📊 提取的JSON字符串长度: {len(json_string)} 字符")
            print(f"📊 JSON预览（前500字符）: {json_string[:500]}...")
            
            ai_budget_plan = json.loads(json_string)
            print("✅ JSON解析成功")
            
        except json.JSONDecodeError as json_error:
            print(f"❌ JSON解析失败: {json_error}")
            print(f"🔍 完整响应内容: {response.content}")
            print(f"🔍 提取的JSON字符串: {json_string}")
            print(f"🔍 JSON字符串长度: {len(json_string) if json_string else 0}")
            
            # 尝试修复常见的JSON问题
            if json_string:
                print("🔧 尝试修复JSON...")
                # 尝试修复缺少闭合括号的问题
                fixed_json = json_string.strip()
                
                # 检查是否缺少闭合的大括号
                open_braces = fixed_json.count('{')
                close_braces = fixed_json.count('}')
                
                if open_braces > close_braces:
                    # 添加缺少的闭合括号
                    missing_braces = open_braces - close_braces
                    fixed_json += '}' * missing_braces
                    print(f"🔧 添加了 {missing_braces} 个缺少的闭合括号")
                
                # 尝试处理不完整的JSON（比如只有部分字段的情况）
                # 如果JSON以逗号结尾但没有下一个字段，尝试补全
                if fixed_json.endswith(','):
                    fixed_json = fixed_json.rstrip(',')
                    print("🔧 移除了末尾的多余逗号")
                
                # 智能补全不完整的JSON
                needs_completion = False
                completion_fields = []
                
                if '"discretionary_budgets_ratio"' in fixed_json:
                    if '"reasoning"' not in fixed_json:
                        completion_fields.append('"reasoning": "AI预算分配完成（自动补全）"')
                        needs_completion = True
                    if '"platform_recommendation"' not in fixed_json:
                        completion_fields.append('"platform_recommendation": "DDR4"')
                        needs_completion = True
                        
                elif '"component_budgets_ratio"' in fixed_json:
                    if '"reasoning"' not in fixed_json:
                        completion_fields.append('"reasoning": "AI预算分配完成（自动补全）"')
                        needs_completion = True
                    if '"platform_recommendation"' not in fixed_json:
                        completion_fields.append('"platform_recommendation": "DDR4"')
                        needs_completion = True
                
                if needs_completion:
                    print(f"🔧 检测到不完整的JSON，需要补全: {completion_fields}")
                    
                    # 查找最后一个}的位置，这应该是discretionary_budgets_ratio对象的结束
                    last_inner_brace = fixed_json.rfind('}', 0, -1)  # 查找倒数第二个}
                    if last_inner_brace != -1:
                        # 在最后的}之前插入缺少的字段
                        additional_fields = ',\n  ' + ',\n  '.join(completion_fields)
                        # 插入到倒数第二个}之后
                        insertion_point = last_inner_brace + 1
                        fixed_json = fixed_json[:insertion_point] + additional_fields + fixed_json[insertion_point:]
                        print("🔧 成功补全了缺少的JSON字段")
                
                # 检查是否需要添加缺少的字段
                try:
                    test_json = json.loads(fixed_json)
                    modified = False
                    
                    # 如果JSON只包含discretionary_budgets_ratio，尝试添加必需的字段
                    if "discretionary_budgets_ratio" in test_json and "reasoning" not in test_json:
                        test_json["reasoning"] = "AI预算分配完成，已自动补全缺失字段"
                        modified = True
                        
                    if "discretionary_budgets_ratio" in test_json and "platform_recommendation" not in test_json:
                        test_json["platform_recommendation"] = "DDR4"  # 默认值
                        modified = True
                        
                    # 同样处理传统模式的字段
                    if "component_budgets_ratio" in test_json and "reasoning" not in test_json:
                        test_json["reasoning"] = "AI预算分配完成，已自动补全缺失字段"
                        modified = True
                        
                    if "component_budgets_ratio" in test_json and "platform_recommendation" not in test_json:
                        test_json["platform_recommendation"] = "DDR4"  # 默认值
                        modified = True
                    
                    if modified:
                        fixed_json = json.dumps(test_json, ensure_ascii=False)
                        print("🔧 添加了缺少的必需字段")
                    
                    # 重新尝试解析修复后的JSON
                    ai_budget_plan = json.loads(fixed_json)
                    print("✅ JSON修复成功")
                    
                except json.JSONDecodeError as fix_error:
                    print(f"❌ JSON修复失败: {fix_error}")
                    raise ValueError(f"JSON解析失败: {json_error}. 修复也失败: {fix_error}. 原始内容: {json_string[:200]}")
            else:
                raise ValueError(f"JSON解析失败: {json_error}. 未提取到JSON字符串")
                
        except Exception as parse_error:
            print(f"❌ 响应解析过程中发生其他错误: {parse_error}")
            raise parse_error
        
        # 验证返回数据的完整性
        if bedrock_costs and discretionary_budget > 0:
            # 新模式：期望discretionary_budgets_ratio字段
            required_fields = ["discretionary_budgets_ratio", "reasoning"]
            budget_field = "discretionary_budgets_ratio"
        else:
            # 传统模式：期望component_budgets_ratio字段
            required_fields = ["component_budgets_ratio", "reasoning"]
            budget_field = "component_budgets_ratio"
            
        # 🔧 修复兼容性：如果LLM返回了component_budgets_ratio但期望discretionary_budgets_ratio
        if budget_field == "discretionary_budgets_ratio" and "component_budgets_ratio" in ai_budget_plan and "discretionary_budgets_ratio" not in ai_budget_plan:
            print("🔧 兼容性修复：将component_budgets_ratio转换为discretionary_budgets_ratio")
            ai_budget_plan["discretionary_budgets_ratio"] = ai_budget_plan["component_budgets_ratio"]
        
        for field in required_fields:
            if field not in ai_budget_plan:
                raise ValueError(f"AI预算策略师返回的数据缺少必需字段: {field}")
        
        # 验证返回的组件是否符合用户选择
        returned_components = set(ai_budget_plan[budget_field].keys())
        expected_components = set(selected_components)
        
        if returned_components != expected_components:
            print(f"⚠️ AI返回的组件 {returned_components} 与期望的 {expected_components} 不匹配")
            # 过滤掉用户未选择的组件，补齐缺失的组件
            filtered_ratios = {}
            for comp in selected_components:
                if comp in ai_budget_plan[budget_field]:
                    filtered_ratios[comp] = ai_budget_plan[budget_field][comp]
                else:
                    # 为缺失组件分配默认比例
                    filtered_ratios[comp] = 1.0 / len(selected_components)
            ai_budget_plan[budget_field] = filtered_ratios
        
        # 验证预算比例总和
        total_ratio = sum(ai_budget_plan[budget_field].values())
        if abs(total_ratio - 1.0) > 0.01:
            print(f"⚠️ AI预算分配比例总和为 {total_ratio:.3f}，自动标准化为1.0")
            # 标准化比例
            for component in ai_budget_plan[budget_field]:
                ai_budget_plan[budget_field][component] /= total_ratio
        
        # 为了保持兼容性，如果是新模式，同时生成传统的component_budgets_ratio字段
        if budget_field == "discretionary_budgets_ratio":
            ai_budget_plan["component_budgets_ratio"] = ai_budget_plan["discretionary_budgets_ratio"].copy()
        
        print("✅ AI预算策略师规划完成")
        print(f"📊 平台推荐: {ai_budget_plan.get('platform_recommendation', '未指定')}")
        print(f"💡 核心理由: {ai_budget_plan.get('reasoning', 'N/A')}")
        
        return ai_budget_plan
        
    except Exception as e:
        print(f"❌ AI预算策略师调用失败: {e}")
        raise e


class OptimizedConfig(BaseModel):
    """最终优化后的电脑配置单的格式，支持动态组件选择"""
    cpu: Optional[dict] = Field(default=None, description="处理器组件的详细信息")
    motherboard: Optional[dict] = Field(default=None, description="主板组件的详细信息")
    ram: Optional[dict] = Field(default=None, description="内存组件的详细信息")
    storage: Optional[dict] = Field(default=None, description="存储组件的详细信息")
    psu: Optional[dict] = Field(default=None, description="电源组件的详细信息")
    cooler: Optional[dict] = Field(default=None, description="散热器组件的详细信息")
    case: Optional[dict] = Field(default=None, description="机箱组件的详细信息")
    gpu: Optional[dict] = Field(default=None, description="显卡组件的详细信息")
    reasoning: str = Field(default="基于可用升级选项和剩余预算进行优化", description="进行如此优化的核心理由和权衡过程的简要说明")

class UpgradeSelection(BaseModel):
    """升级选择的格式，用于约束LLM只选择升级项而不重建配置"""
    selected_upgrades: dict = Field(description="选择的升级项，格式为 {component_type: upgrade_info_or_null}")
    total_upgrade_cost: float = Field(description="所选升级项的总花费")
    reasoning: str = Field(description="升级选择的理由和权衡说明")


def merge_personalization_data(llm_analyzed: dict, frontend_data: dict) -> dict:
    """
    智能合并LLM分析的个性化数据和前端传入的数据
    LLM分析优先，只有在LLM完全没有识别相关信息时才使用前端数据补充
    """
    print("[MERGE] 执行个性化数据智能合并...")
    
    # 以LLM分析为基础
    merged = llm_analyzed.copy()
    
    # 🔥 关键修改：优先检查LLM是否已经正确识别了组件特定需求
    has_component_specific_color = False
    if merged.get('component_preferences'):
        for comp_name, comp_prefs in merged['component_preferences'].items():
            if comp_prefs.get('color'):
                has_component_specific_color = True
                print(f"  - 检测到组件特定颜色需求: {comp_name} -> {comp_prefs['color']}")
    
    # 颜色偏好合并 - 只有在LLM完全没有识别任何颜色需求时才补充
    if not has_component_specific_color and not merged.get('color_preferences') and frontend_data.get('color'):
        frontend_color = frontend_data['color']
        
        # 🔥 新增：过滤掉表示"无限制"的颜色值
        no_limit_terms = ['不限', '不限制', '任意颜色', '无所谓', '随意', '任意', '无限制', '不指定']
        if frontend_color in no_limit_terms:
            print(f"  - 前端颜色偏好'{frontend_color}'表示无限制，跳过颜色约束设置")
        else:
            merged['color_preferences'] = [frontend_color] if isinstance(frontend_color, str) else frontend_color
            print(f"  - 补充全局颜色偏好: {merged['color_preferences']}")
    elif has_component_specific_color:
        print(f"  - LLM已识别组件特定颜色需求，跳过全局颜色补充")
    
    # 品牌偏好合并
    if not merged.get('brand_preferences') and frontend_data.get('brand_requirements'):
        merged['brand_preferences'] = frontend_data['brand_requirements']
        print(f"  - 补充品牌偏好: {merged['brand_preferences']}")
    
    # 风格要求合并
    if not merged.get('style_requirements') and frontend_data.get('style'):
        merged['style_requirements'] = frontend_data['style']
        print(f"  - 补充风格要求: {merged['style_requirements']}")
    
    # 特殊功能合并
    if not merged.get('special_features') and frontend_data.get('special_features'):
        merged['special_features'] = frontend_data['special_features']
        print(f"  - 补充特殊功能: {merged['special_features']}")
    
    # 冲突预防已在上方处理，无需额外清理
    
    if frontend_data.get('form_factor_preferences'):
        merged_ff = merged.get('form_factor_preferences', {}).copy() if merged.get('form_factor_preferences') else {}
        frontend_ff = frontend_data['form_factor_preferences']
        if isinstance(frontend_ff, dict):
            for comp, value in frontend_ff.items():
                if not isinstance(value, str):
                    print(f"  - 跳过无法识别的版型需求: {comp} -> {value}")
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
            print(f"  - 合并版型偏好: {merged_ff}")

    print("[MERGE] 个性化数据合并完成")
    return merged


def execute_l3_diagnosis(failed_component: str, state: GraphState) -> dict:
    """
    L3级别诊断机制：执行无价格限制搜索，判断问题根源
    
    Returns:
        dict: {
            "action": "select_component" | "impossible_constraints" | "failed",
            "component": component_data (if action == "select_component"),
            "reason": error_reason (if action == "impossible_constraints")
        }
    """
    print(f"=== 🔍 L3诊断开始：无价格限制搜索 {failed_component} ===")
    
    try:
        # 构建无价格限制的兼容性查询
        from enhanced_personalization import build_personalization_base_filters
        from tools import execute_query
        
        # 获取组件标签
        label = LABEL_MAPPING.get(failed_component)
        if not label:
            return {"action": "failed", "reason": f"未知的组件类型: {failed_component}"}
        
        # 构建基础兼容性过滤器（不包含价格限制）
        compatibility_filters = []
        
        # 添加兼容性约束
        locked_components = state.get("locked_components", {})
        
        # CPU-主板插槽兼容性
        if failed_component == "motherboard" and "cpu" in locked_components:
            cpu_socket = locked_components["cpu"].get("socket")
            if cpu_socket:
                compatibility_filters.append(f"n.socket = '{cpu_socket}'")
        elif failed_component == "cpu" and "motherboard" in locked_components:
            mb_socket = locked_components["motherboard"].get("socket")
            if mb_socket:
                compatibility_filters.append(f"n.socket = '{mb_socket}'")
        
        # CPU-散热器兼容性
        elif failed_component == "cooler" and "cpu" in locked_components:
            cpu_socket = locked_components["cpu"].get("socket")
            if cpu_socket:
                compatibility_filters.append(f"n.supported_sockets CONTAINS '{cpu_socket}'")
        
        # 内存类型兼容性
        elif failed_component == "ram":
            if "motherboard" in locked_components:
                mb_ram_type = locked_components["motherboard"].get("ram_type_supported")
                if mb_ram_type:
                    compatibility_filters.append(f"n.ram_type = '{mb_ram_type}'")
        
        # 电源功率兼容性
        elif failed_component == "psu":
            if "cpu" in locked_components and "gpu" in locked_components:
                cpu_tdp_str = locked_components["cpu"].get("tdp_watt", "0")
                gpu_tdp_str = locked_components["gpu"].get("tdp_watt", "0")
                cpu_match = re.search(r'(\d+)', cpu_tdp_str)
                gpu_match = re.search(r'(\d+)', gpu_tdp_str)
                cpu_tdp = int(cpu_match.group(1)) if cpu_match else 0
                gpu_tdp = int(gpu_match.group(1)) if gpu_match else 0
                min_power = cpu_tdp + gpu_tdp + 100  # 保守的最小功率需求
                compatibility_filters.append(f"CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= {min_power}")
        
        # 添加个性化过滤器
        personalization_data = state.get("personalization_data", {})
        personalization_filters = build_personalization_base_filters(label, personalization_data)
        if personalization_filters:
            compatibility_filters.append(personalization_filters)
        
        # 构建查询
        base_query = f"MATCH (n:{label})"
        if compatibility_filters:
            base_query += f" WHERE {' AND '.join(compatibility_filters)}"
        
        # 执行搜索，按价格排序
        search_query = base_query + " RETURN n ORDER BY n.price ASC LIMIT 20"
        
        print(f"🔍 L3诊断查询: {search_query}")
        
        results = execute_query(search_query, {})
        
        if not results or (len(results) == 1 and results[0].get('error')):
            # 情况B：无结果，用户需求无法满足
            print(f"❌ L3诊断：无法找到满足功能/个性化需求的{failed_component}")
            return {
                "action": "impossible_constraints",
                "reason": "数据库中不存在同时满足功能兼容性和个性化需求的硬件"
            }
        
        # 🔧 修复：转换Neo4j查询结果格式
        if results and isinstance(results[0], dict) and 'n' in results[0]:
            print(f"[FORMAT] L3诊断查询格式转换: {len(results)} 条记录")
            results = [item['n'] for item in results if 'n' in item and item['n']]
            print(f"[DEBUG] 格式转换后的结果数量: {len(results)}")
            if results:
                print(f"[DEBUG] 第一个结果示例: {list(results[0].keys()) if results[0] else 'None'}")
        
        # 分析结果，寻找可接受的选项
        ideal_budget = state["component_budgets"][failed_component]["ideal"]
        acceptable_threshold = ideal_budget * 1.15  # 115%阈值
        
        print(f"📊 L3诊断结果：找到{len(results)}个兼容选项")
        print(f"💰 预算参考：理想预算¥{ideal_budget:.0f}，可接受上限¥{acceptable_threshold:.0f}")
        
        best_option = None
        closest_price = float('inf')
        
        print(f"[DEBUG] 开始分析结果，结果类型: {type(results[0]) if results else 'None'}")
        
        for i, result in enumerate(results):
            # 经过格式转换后，result已经是component_data，不再需要访问'n'键
            component = result if isinstance(result, dict) else result.get('n') if hasattr(result, 'get') else None
            if not component:
                print(f"[DEBUG] 跳过第{i}个结果：无效的组件数据")
                continue
                
            print(f"[DEBUG] 处理第{i}个结果：价格={component.get('price', 'N/A')}")
                
            price = component.get('price', 0)
            if price <= acceptable_threshold:
                # 情况A：找到可接受的选项
                if abs(price - ideal_budget) < closest_price:
                    best_option = component
                    closest_price = abs(price - ideal_budget)
        
        if best_option:
            price_ratio = best_option.get('price', 0) / ideal_budget
            print(f"✅ L3诊断成功：找到可接受选项 {best_option.get('brand', '')} {best_option.get('name', '')}")
            print(f"   价格：¥{best_option.get('price', 0):.0f} ({price_ratio:.1%}预算)")
            return {
                "action": "select_component",
                "component": best_option
            }
        else:
            # 有兼容选项，但都超出可接受范围
            # 修复：经过格式转换后，results中的元素已经是component_data
            valid_prices = [r.get('price', 0) for r in results if r and isinstance(r, dict) and r.get('price') is not None and r.get('price', 0) > 0]
            if not valid_prices:
                print("❌ L3诊断：无法从结果中提取有效价格信息")
                return {"action": "failed", "reason": "无法获取有效的价格信息"}
            min_available_price = min(valid_prices)
            price_gap = min_available_price - acceptable_threshold
            
            print(f"⚠️ L3诊断：找到兼容选项，但最低价格¥{min_available_price:.0f}超出可接受范围")
            print(f"   超出金额：¥{price_gap:.0f} ({price_gap/ideal_budget:.1%}预算)")
            
            return {
                "action": "impossible_constraints", 
                "reason": f"兼容的{failed_component}最低价格¥{min_available_price:.0f}，超出可接受预算范围{price_gap:.0f}元"
            }
            
    except Exception as e:
        print(f"❌ L3诊断执行失败: {e}")
        return {"action": "failed", "reason": f"诊断执行异常: {str(e)}"}


def plan_node(state: GraphState):
    print("--- Running Enhanced Planner Node (V3: Personalization-Aware) ---")
    
    # 初始化变量
    constraints = []
    
    # 优先使用结构化数据
    if "budget" in state and "purpose" in state:
        budget = state["budget"]
        purpose = state["purpose"]
        preferences = state.get("preferences", [])
        detailed_use_case = state.get("detailed_use_case", "")
        
        # 🔥 新增：智能个性化需求分析
        print(f"Using structured input: budget={budget}, purpose={purpose}, preferences={preferences}")
        
        # 检查是否已有前端传入的个性化数据
        existing_personalization = state.get("personalization_data", {})
        
        if preferences or detailed_use_case or existing_personalization:
            print("🧠 启动智能个性化需求分析...")
            
            # 使用SmartPersonalizationAnalyzer分析用户需求
            from smart_personalization_analyzer import SmartPersonalizationAnalyzer
            analyzer = SmartPersonalizationAnalyzer()
            
            # 合并所有用户表达的个性化信息
            all_preferences = preferences.copy() if preferences else []
            if detailed_use_case:
                all_preferences.append(detailed_use_case)
            
            # 获取用户选择的组件列表
            required_components = state.get("required_components", None)
            if required_components is None:
                required_components = ["gpu", "cpu", "motherboard", "ram", "storage", "psu", "cooler", "case"]
            
            # 执行智能分析
            analyzed_personalization = analyzer.analyze_preferences(all_preferences, detailed_use_case, required_components)
            
            # 如果前端已有个性化数据，进行智能合并
            if existing_personalization:
                print(f"🔄 检测到前端个性化数据: {existing_personalization}")
                print(f"🔍 LLM分析结果: {analyzed_personalization}")
                
                # 智能合并：LLM分析优先，前端数据作为补充
                personalization_data = merge_personalization_data(analyzed_personalization, existing_personalization)
                print(f"🎯 合并后个性化需求: {personalization_data}")
            else:
                personalization_data = analyzed_personalization
                print(f"🎨 LLM分析的个性化需求: {personalization_data}")
        else:
            personalization_data = existing_personalization
            print(f"🎨 使用前端个性化需求: {personalization_data}")
        
        constraints = []
    else:
        user_request = state["user_request"]
        analysis = analyze_user_request(user_request)
        budget = analysis['total_budget']
        purpose = analysis['use_case']
        constraints = analysis['constraints']
        
        # 对文本模式也使用智能个性化分析
        print("🧠 文本模式：启动智能个性化需求分析...")
        from smart_personalization_analyzer import SmartPersonalizationAnalyzer
        analyzer = SmartPersonalizationAnalyzer()
        # 文本模式默认使用所有组件
        personalization_data = analyzer.analyze_preferences([user_request], "", ["gpu", "cpu", "motherboard", "ram", "storage", "psu", "cooler", "case"])
        print(f"🎨 文本分析的个性化需求: {personalization_data}")
        print(f"Using text analysis: {analysis}")
    
    required_components = state.get("required_components", None)
    
    # --- 步骤 1: 获取所有组件的最低市场价格（基石） ---
    print("🔍 步骤 1/4: 获取市场基石价格...")
    all_components = ["cpu", "motherboard", "gpu", "ram", "storage", "psu", "cooler", "case"]
    if required_components is None:
        required_components = all_components
    
    price_info = get_real_time_component_prices(required_components)
    bedrock_costs = {comp: price_info[comp]['min_price'] for comp in required_components if comp in price_info and price_info[comp]['count'] > 0}
    
    # 🔥 新增步骤1.5: 获取个性化市场价格（在LLM规划前执行）
    if personalization_data and any(personalization_data.values()):
        print("🔍 步骤 1.5/5: 获取个性化市场价格...")
        try:
            from enhanced_personalization import get_enhanced_personalized_snapshot, merge_personalized_prices
            personalized_snapshot = get_enhanced_personalized_snapshot(required_components, personalization_data)
            
            # 将个性化价格信息合并到市场快照中
            # 首先获取基础market_snapshot
            base_market_snapshot = get_database_snapshot(required_components)
            merged_market_snapshot = merge_personalized_prices(base_market_snapshot, personalized_snapshot)
            
            state["market_snapshot"] = merged_market_snapshot
            state["has_personalization"] = True
            
            print("✅ 个性化市场价格获取完成，已合并到市场快照中")
        except Exception as e:
            print(f"⚠️ 个性化市场价格获取失败: {e}，将使用标准市场价格")
            state["has_personalization"] = False
    else:
        state["has_personalization"] = False
    
    # --- 步骤 2: 计算基石总价与可优化预算，并进行可行性检查 ---
    print("🔍 步骤 2/5: 计算基石与可优化预算...")
    
    # 🔥 关键修复：如果有个性化需求，使用个性化基石价格而非通用价格
    if state.get("has_personalization") and personalized_snapshot:
        print("🎨 使用个性化基石价格计算（包含白色税等个性化溢价）")
        personalized_bedrock_costs = {}
        
        for comp in required_components:
            if comp in personalized_snapshot and personalized_snapshot[comp]:
                # 如果有个性化价格数据，使用个性化的最低价格
                if "personalized_basic_price" in personalized_snapshot[comp]:
                    personalized_price = personalized_snapshot[comp]["personalized_basic_price"]["min_price"]
                    personalized_bedrock_costs[comp] = personalized_price
                    print(f"   - {comp} 个性化基石价格: ¥{personalized_price:.0f} (普通基石价格: ¥{bedrock_costs.get(comp, 0):.0f})")
                else:
                    # 如果没有个性化价格数据，使用通用价格
                    personalized_bedrock_costs[comp] = bedrock_costs.get(comp, 0)
            else:
                # 如果该组件无个性化需求，使用通用价格
                personalized_bedrock_costs[comp] = bedrock_costs.get(comp, 0)
        
        # 使用个性化基石价格计算总成本
        bedrock_total_cost = sum(personalized_bedrock_costs.values())
        print(f"✅ 个性化基石总价 (考虑白色税等溢价): ¥{bedrock_total_cost:,.0f}")
        
        # 更新bedrock_costs为个性化版本，供后续使用
        bedrock_costs = personalized_bedrock_costs
    else:
        # 无个性化需求，使用通用基石价格
        bedrock_total_cost = sum(bedrock_costs.values())
        print(f"✅ 标准基石总价 (无个性化溢价): ¥{bedrock_total_cost:,.0f}")
    
    discretionary_budget = budget - bedrock_total_cost
    
    print(f"   - 总预算: ¥{budget:,.0f}")
    print(f"   - 基石总价 (最低配成本): ¥{bedrock_total_cost:,.0f}")
    print(f"   - 可优化预算 (用于性能提升): ¥{discretionary_budget:,.0f}")

    # 🔥 增强的预算可行性预检机制
    if discretionary_budget < 0:
        shortage = abs(discretionary_budget)
        
        if state.get("has_personalization"):
            # 如果是个性化需求导致的预算不足，提供更详细的解释
            print(f"❌ 个性化需求超出预算！")
            print(f"   总预算: ¥{budget:,.0f}")
            print(f"   个性化基石成本: ¥{bedrock_total_cost:,.0f}")
            print(f"   预算缺口: ¥{shortage:,.0f}")
            
            # 生成详细的个性化成本说明
            personalization_desc = []
            if personalization_data.get('color'):
                personalization_desc.append(f"'{personalization_data['color']}'颜色")
            if personalization_data.get('brand_requirements'):
                for comp, brand in personalization_data['brand_requirements'].items():
                    if brand:
                        personalization_desc.append(f"{comp.upper()}指定'{brand}'品牌")
            
            personalization_text = "、".join(personalization_desc)
            
            state["final_explanation"] = f"抱歉，您的个性化需求（{personalization_text}）导致硬件成本较高，预算 ¥{budget:,.0f} 不足以购买满足您要求的完整配置。个性化硬件的最低成本为 ¥{bedrock_total_cost:,.0f}，还需要增加 ¥{shortage:,.0f} 预算。\n\n建议：\n1. 增加预算至 ¥{bedrock_total_cost + 500:,.0f} 以上\n2. 或者放宽部分个性化要求（如颜色、品牌限制）"
        else:
            # 标准预算不足情况
            print(f"❌ 预算根本性不足！总预算 ¥{budget:,.0f} 低于购买最基础全套配件所需的 ¥{bedrock_total_cost:,.0f}。")
            state["final_explanation"] = f"抱歉，您的预算 ¥{budget:,.0f} 不足以购买一套完整的电脑。根据当前市场行情，最基础的配置也需要约 ¥{bedrock_total_cost:,.0f}。建议您适当增加预算或减少一些非核心组件。"
        
        state["next_step"] = "finish"
        # 清空locked_components以表示失败
        state["locked_components"] = {}
        return state
    
    # --- 步骤 3: 调用AI预算策略师分配"可优化预算" ---
    print("🔍 步骤 3/5: 调用AI预算策略师分配优化预算...")
    ai_discretionary_plan = None
    try:
        platform_costs = get_platform_entry_costs()
        ai_discretionary_plan = get_ai_budget_plan(
            state["user_request"], 
            budget, 
            purpose, 
            preferences, 
            required_components, 
            state.get("detailed_use_case", ""),
            state.get("replan_constraints", None),
            # --- 传入新的预算参数 ---
            platform_costs=platform_costs,
            bedrock_costs=bedrock_costs,
            discretionary_budget=discretionary_budget,
            # 🔥 新增：传递个性化市场信息
            market_snapshot=state.get("market_snapshot"),
            has_personalization=state.get("has_personalization", False)
        )
    except Exception as e:
        print(f"⚠️ AI预算策略师规划失败: {e}。将回退到基于基石预算的平均分配。")
        # Fallback: 如果AI失败，则将优化预算平均分配
        num_components = len(required_components)
        avg_ratio = 1.0 / num_components if num_components > 0 else 0
        ai_discretionary_plan = {
            "discretionary_budgets_ratio": {comp: avg_ratio for comp in required_components},
            "reasoning": "[系统回退] AI规划失败，已采用平均优化策略。",
            "platform_recommendation": "DDR4" # 保守选择
        }

    # --- 步骤 4: 合成最终的组件预算（基于AI规划）---
    print("🔍 步骤 4/5: 合成最终预算方案...")
    
    # 🔧 兼容性修复：确保ai_discretionary_plan使用正确的字段名
    if "component_budgets_ratio" in ai_discretionary_plan and "discretionary_budgets_ratio" not in ai_discretionary_plan:
        print("🔧 兼容性修复：在ai_discretionary_plan中将component_budgets_ratio转换为discretionary_budgets_ratio")
        ai_discretionary_plan["discretionary_budgets_ratio"] = ai_discretionary_plan["component_budgets_ratio"]
    
    # 基于AI预算策略师的规划结果构建组件预算
    print("📊 基于AI智能规划构建组件预算...")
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
    print("🔍 步骤 5/5: 执行前置预算可行性验证与自动重平衡...")
    
    shortfalls = {}
    surpluses = {}
    total_deficit = 0
    
    # 识别缺口和盈余
    for comp, budgets in component_budgets.items():
        min_price = bedrock_costs.get(comp, 0)
        if budgets['ideal'] < min_price:
            deficit = min_price - budgets['ideal']
            shortfalls[comp] = deficit
            total_deficit += deficit
            print(f"   ⚠️ {comp}: 预算不足 ¥{deficit:.0f} (预算 ¥{budgets['ideal']:.0f} < 最低价 ¥{min_price:.0f})")
        else:
            surplus = budgets['ideal'] - min_price
            surpluses[comp] = surplus
            print(f"   ✅ {comp}: 预算充足，盈余 ¥{surplus:.0f}")
    
    if total_deficit > 0:
        print(f"\n⚠️ 发现预算缺口，总计 ¥{total_deficit:.0f}。需要从盈余组件中重平衡。")
        total_surplus = sum(surpluses.values())
        print(f"📊 可用于重平衡的总盈余: ¥{total_surplus:.0f}")
        
        if total_deficit > total_surplus:
            print("❌ AI预算方案不可行！总缺口大于总盈余。")
            print(f"   缺口: ¥{total_deficit:.0f} > 盈余: ¥{total_surplus:.0f}")
            print(f"   不足金额: ¥{total_deficit - total_surplus:.0f}")
            state["final_explanation"] = f"抱歉，在预算 ¥{budget:,.0f} 内，无法生成满足所有组件最低市场价格的可行方案。建议增加预算至少 ¥{total_deficit - total_surplus:.0f}。"
            state["next_step"] = "finish"
            state["locked_components"] = {}
            return state
        
        print("🔧 开始执行预算重平衡...")
        
        # 执行重平衡：填补缺口
        for comp, deficit in shortfalls.items():
            old_budget = component_budgets[comp]['ideal']
            new_budget = bedrock_costs[comp]
            print(f"   - 修正 {comp}: 预算从 ¥{old_budget:.0f} 提升到最低价 ¥{new_budget:.0f}")
            component_budgets[comp]['ideal'] = new_budget
        
        # 执行重平衡：按比例扣除盈余
        for comp, surplus in surpluses.items():
            if total_surplus > 0:
                contribution = (surplus / total_surplus) * total_deficit
                old_budget = component_budgets[comp]['ideal']
                new_budget = old_budget - contribution
                print(f"   - 平衡 {comp}: 预算从 ¥{old_budget:.0f} 扣除 ¥{contribution:.0f} = ¥{new_budget:.0f}")
                component_budgets[comp]['ideal'] = new_budget
        
        # 更新所有组件的 min/max 预算
        for comp in component_budgets:
            ideal = component_budgets[comp]['ideal']
            component_budgets[comp]['min'] = ideal * 0.8
            component_budgets[comp]['max'] = ideal * 1.1
        
        print("✅ 预算方案已成功重平衡，确保所有组件预算不低于市场最低价。")
    else:
        print("✅ 所有组件预算分配均满足市场最低价要求，无需重平衡。")

    print("\n✅ === 最终可行性预算方案已生成 ===")
    for comp, budgets in component_budgets.items():
        print(f"   - {comp}: ¥{budgets['ideal']:,.0f} (基石 ¥{bedrock_costs.get(comp, 0):,.0f} + 优化 ¥{budgets['ideal'] - bedrock_costs.get(comp, 0):,.0f})")

    component_plan = [comp for comp, budget_info in component_budgets.items() if budget_info['ideal'] > 0]
    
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
        # 🔥 重要：保存分析后的个性化数据，替换原有前端数据
        "personalization_data": personalization_data
    })

    return state


def cypher_generation_node(state: GraphState):
    print("--- Running Cypher Generation Node ---")
    component_type = state["component_plan"][state["current_step_index"]]
    label = LABEL_MAPPING.get(component_type)
    
    # 使用新的预算结构
    budget_info = state["component_budgets"][component_type]
    retry_count = state.get("retry_attempts", 0)
    
    # 获取用途信息用于AI感知GPU选择
    purpose = state.get("purpose", "general")
    
    # 安全、分层的预算范围生成逻辑
    if retry_count == 0:
        # 第一次尝试：在理想预算附近寻找性价比高的选择
        # AI用途GPU特殊处理：允许向下扩展预算范围寻找高显存显卡
        if component_type == "gpu" and purpose == "ai":
            min_budget = budget_info['min'] * 0.6  # AI用途允许显著降低预算下限
            max_budget = budget_info['ideal'] * 1.1 
            range_desc = " [AI优化搜索-显存优先]"
        else:
            min_budget = budget_info['min']
            max_budget = budget_info['ideal'] * 1.1 
            range_desc = " [性价比优先]"
    elif retry_count == 1:
        # 第二次尝试：扩大到最大建议预算
        min_budget = budget_info['min'] * 0.8 if component_type == "gpu" and purpose == "ai" else budget_info['min']
        max_budget = budget_info['max']
        range_desc = " [扩大搜索]"
    else: # 第三次及以后
        # 第三次尝试：适度超出最大建议预算，提供最后的机会
        min_budget = budget_info['min'] * 0.6 if component_type == "gpu" and purpose == "ai" else budget_info['min'] * 0.8
        max_budget = budget_info['max'] * 1.1
        range_desc = " [极限宽容搜索]"

    # 根据预算模式和危机模式决定排序策略
    budget_mode = state.get("budget_mode", "normal")
    is_backtracking = state.get("is_backtracking", False)
    in_crisis = state.get("crisis_mode", False)
    
    if in_crisis:
        sort_order = "ASC"
        mode_desc = " [危机模式]"
    elif budget_mode in ["economy", "strict_economy"] or is_backtracking:
        sort_order = "ASC"
        mode_desc = f" [{budget_mode}模式]"
    else:
        sort_order = "DESC"
        mode_desc = " [性能优先]"
    
    print(f"--- Budget for {component_type.upper()}: Ideal Y{int(budget_info['ideal']):,} (Range: Y{int(min_budget):,} - Y{int(max_budget):,}){range_desc}{mode_desc} ---")
    
    # --- [新增] Pre-Query Budget Sanity Check & Recalibration ---
    print(f"--- 原始预算范围检查: {min_budget:.0f} - {max_budget:.0f} ---")
    min_compatible_price = get_minimum_compatible_price(component_type, state)
    
    if min_compatible_price is not None:
        # 检查预算是否过低 (最常见的问题)
        if max_budget < min_compatible_price:
            print(f"⚠️ 预算理智检查失败！预算上限({max_budget:.0f})低于市场最低兼容价({min_compatible_price:.0f})。")
            
            # 动态重校准
            new_min = min_compatible_price
            new_max = min_compatible_price * 2.5  # 给予一个宽容的搜索区间
            print(f"🔧 动态重校准预算范围为: {new_min:.0f} - {new_max:.0f}")
            
            min_budget = new_min
            max_budget = new_max
        else:
            # 检查预算是否过高的情况
            max_compatible_price = get_maximum_compatible_price(component_type, state)
            if max_compatible_price is not None and min_budget > max_compatible_price:
                print(f"⚠️ 预算理智检查失败！预算下限({min_budget:.0f})高于市场最高兼容价({max_compatible_price:.0f})。")
                
                # 动态重校准
                new_max = max_compatible_price
                new_min = max_compatible_price / 2.5  # 给予一个宽容的搜索区间
                print(f"🔧 动态重校准预算范围为: {new_min:.0f} - {new_max:.0f}")
                
                min_budget = new_min
                max_budget = new_max
            else:
                print("✅ 预算范围理智检查通过。")
    # --- [新增] 逻辑结束 ---
    
    # 上下文感知查询 (Context-Aware Query) 逻辑
    query = f"MATCH (n:{label}) WHERE n.price >= {min_budget} AND n.price <= {max_budget}"
    
    # 🔥 修复：恢复执行阶段的个性化约束应用
    # 步骤1.5负责价格获取，执行阶段负责约束应用，两者缺一不可
    personalization_filters = build_personalization_filters(state)
    if personalization_filters:
        print(f"🎯 应用个性化约束到 {component_type} 查询")
        query = apply_personalization_to_query(query, component_type, personalization_filters)
    else:
        print(f"📝 {component_type} 无个性化约束")
    
    # 初始化频率优先级变量（用于AMD平台内存排序）
    use_frequency_priority = False
    frequency_priority_order = ""
    
    # --- 此处为完整的上下文查询构建逻辑 ---
    if component_type == "ram":
        # 1. DDR类型兼容性约束
        if "motherboard" in state["locked_components"]:
            supported_ram_type = state["locked_components"]["motherboard"].get("ram_type_supported")
            if supported_ram_type:
                query += f" AND n.ram_type = '{supported_ram_type}'"
        
        # 2. 平台感知的内存频率限制（解决AMD平台7000MHz+问题）
        if "cpu" in state["locked_components"]:
            cpu_brand = state["locked_components"]["cpu"].get("brand", "").upper()
            cpu_socket = state["locked_components"]["cpu"].get("socket", "")
            
            # 判断CPU平台类型
            is_amd_platform = cpu_brand == "AMD" or cpu_socket in ["AM4", "AM5", "TR4", "sTRX4", "SP3"]
            is_intel_platform = cpu_brand == "INTEL" or cpu_socket in ["LGA1700", "LGA1200", "LGA1151", "LGA2066", "LGA1851"]
            
            if is_amd_platform:
                # AMD平台：限制内存频率在7000MHz以下，优先推荐3200-6400MHz范围
                query += " AND n.speed_mhz < 7000"
                
                # 添加排序逻辑：优先推荐3200-6400MHz的"甜点"频率范围
                # 使用CASE WHEN给推荐频率范围更高的排序权重
                original_order = "n.price DESC" if sort_order == "DESC" else "n.price ASC"
                frequency_priority_order = f"""
                CASE 
                    WHEN n.speed_mhz >= 3200 AND n.speed_mhz <= 6400 THEN 1
                    WHEN n.speed_mhz < 3200 THEN 2  
                    ELSE 3
                END, {original_order}"""
                
                print(f"🔧 AMD平台频率优化: 限制 < 7000MHz，优先3200-6400MHz甜点区")
                
                # 稍后会用到这个特殊排序
                use_frequency_priority = True
                
            elif is_intel_platform:
                # Intel平台：支持高频内存，但仍建议合理上限避免过度超频
                # Intel平台可以支持更高频率，但也要避免极端超频内存
                query += " AND n.speed_mhz <= 8000"  # 设置合理上限
                
                print(f"🔧 Intel平台频率支持: 内存频率 ≤ 8000MHz（支持高频）")
                
                use_frequency_priority = False
                
            else:
                print(f"⚠️ 未知CPU平台，使用通用内存频率策略（< 7000MHz安全策略）")
                # 对未知平台采用保守策略
                query += " AND n.speed_mhz < 7000"
                use_frequency_priority = False
        
        query += f" RETURN n"
    elif component_type == "storage":
        interface_filter = ""
        if "motherboard" in state["locked_components"]:
            mb = state["locked_components"]["motherboard"]
            if mb.get("pcie_5_m2_slots", 0) > 0: pass
            elif mb.get("pcie_4_m2_slots", 0) > 0: interface_filter = " AND n.interface IN ['PCIe 4.0', 'PCIe 3.0', 'SATA']"
            elif mb.get("pcie_3_m2_slots", 0) > 0: interface_filter = " AND n.interface IN ['PCIe 3.0', 'SATA']"
            else: interface_filter = " AND n.interface = 'SATA'"
        query += f"{interface_filter} RETURN n"
    elif component_type == "cpu":
        if state.get("gpu_dropped", False): query += " AND n.has_igpu = true"

        # AI感知平台选择：根据AI策略师的平台推荐过滤CPU插槽
        ai_platform = state.get("ai_platform_recommendation", "")
        if ai_platform == "DDR4":
            # DDR4平台：选择支持DDR4的CPU插槽（AM4, LGA1700, LGA1200等）
            query += " AND n.socket IN ['AM4', 'LGA1700', 'LGA1200']"
            print(f"🧠 AI平台强制约束：按DDR4平台筛选CPU插槽")
        elif ai_platform == "DDR5":
            # DDR5平台：选择支持DDR5的CPU插槽（AM5, LGA1700, LGA1851等）
            query += " AND n.socket IN ['AM5', 'LGA1700', 'LGA1851']"
            print(f"🧠 AI平台强制约束：按DDR5平台筛选CPU插槽")

        query += f" RETURN n"
    elif component_type == "motherboard":
        if "cpu" in state["locked_components"]:
            cpu_socket = state["locked_components"]["cpu"].get("socket")
            if cpu_socket: query += f" AND n.socket = '{cpu_socket}'"
        
        # AI感知平台选择：根据AI策略师的平台推荐过滤DDR4/DDR5主板
        ai_platform = state.get("ai_platform_recommendation", "")
        if ai_platform and ai_platform.upper() in ["DDR4", "DDR5"]:
            query += f" AND n.ram_type_supported = '{ai_platform.upper()}'"
            print(f"🧠 AI平台感知：按{ai_platform.upper()}平台筛选主板")
        
        query += " RETURN n"
    elif component_type == "gpu":
        query += f" RETURN n"
    elif component_type == "cooler":
        if "cpu" in state["locked_components"]:
            cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
            match = __import__("re").search(r'(\d+)', cpu_tdp_str)
            if match:
                cpu_tdp = int(match.group(1))
                query += f" AND n.tdp_rating_watt >= {cpu_tdp + 20}"
        query += f" RETURN n"
    elif component_type == "case":
        # 1. 主板版型约束 (已有)
        if "motherboard" in state["locked_components"]:
            mb_form = state["locked_components"]["motherboard"].get("form_factor")
            if mb_form == "ATX": 
                form_filter = "n.supported_form_factors = 'ATX'"
            elif mb_form == "MATX": 
                form_filter = "n.supported_form_factors IN ['ATX', 'MATX']"
            else: 
                form_filter = "n.supported_form_factors IN ['ATX', 'MATX', 'ITX']"
            query += f" AND {form_filter}"

        # 2. 散热器尺寸约束 (新增！)
        if "cooler" in state["locked_components"]:
            cooler = state["locked_components"]["cooler"]
            if cooler.get("type") == "Air":
                cooler_height = cooler.get("height_mm")
                if cooler_height and cooler_height != "null":
                    try:
                        height_value = float(cooler_height)
                        if height_value > 0:
                            query += f" AND n.max_cpu_cooler_height_mm >= {height_value}"
                            print(f"🔧 机箱约束: 散热器高度 >= {height_value}mm")
                    except (ValueError, TypeError):
                        pass
            elif cooler.get("type") == "AIO":
                radiator_size = cooler.get("radiator_size_mm")
                if radiator_size:
                    try:
                        radiator_value = float(radiator_size)
                        if radiator_value > 0:
                            query += f" AND n.AIO_support >= {radiator_value}"
                            print(f"🔧 机箱约束: AIO支持 >= {radiator_value}mm")
                    except (ValueError, TypeError):
                        pass

        # 3. 显卡长度约束 (新增！)
        if "gpu" in state["locked_components"]:
            gpu_length = state["locked_components"]["gpu"].get("length_mm")
            if gpu_length:
                try:
                    length_value = float(gpu_length)
                    if length_value > 0:
                        query += f" AND n.max_gpu_length_mm >= {length_value}"
                        print(f"🔧 机箱约束: 显卡长度 >= {length_value}mm")
                except (ValueError, TypeError):
                    pass
            
        # 4. 电源长度约束 (新增！)
        if "psu" in state["locked_components"]:
            psu_length = state["locked_components"]["psu"].get("length_mm")
            if psu_length:
                try:
                    psu_length_value = float(psu_length)
                    if psu_length_value > 0:
                        query += f" AND n.max_psu_length_mm >= {psu_length_value}"
                        print(f"🔧 机箱约束: 电源长度 >= {psu_length_value}mm")
                except (ValueError, TypeError):
                    pass
        
        # 记录详细的机箱约束信息到日志
        constraint_details = {
            "组件类型": "机箱",
            "主板版型": state.get("locked_components", {}).get("motherboard", {}).get("form_factor"),
            "散热器类型": state.get("locked_components", {}).get("cooler", {}).get("type"),
            "散热器尺寸": state.get("locked_components", {}).get("cooler", {}).get("radiator_size_mm") or state.get("locked_components", {}).get("cooler", {}).get("height_mm"),
            "显卡长度": state.get("locked_components", {}).get("gpu", {}).get("length_mm"),
            "电源长度": state.get("locked_components", {}).get("psu", {}).get("length_mm")
        }
            
        query += f" RETURN n"
    elif component_type == "psu":
        if "cpu" in state["locked_components"] and "gpu" in state["locked_components"]:
            cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
            gpu_tdp_str = state["locked_components"]["gpu"].get("tdp_watt", "0")
            cpu_match = __import__("re").search(r'(\d+)', cpu_tdp_str)
            gpu_match = __import__("re").search(r'(\d+)', gpu_tdp_str)
            cpu_tdp = int(cpu_match.group(1)) if cpu_match else 0
            gpu_tdp = int(gpu_match.group(1)) if gpu_match else 0
            # 更智能的功率计算：基础需求 + 动态安全边际
            base_wattage = cpu_tdp + gpu_tdp
            
            # 检查是否有电源功率降级请求
            if "psu_reduced_safety_margin" in state:
                safety_margin = state["psu_reduced_safety_margin"]
                print(f"🔽 使用降级安全边际: {safety_margin}W")
            else:
                # 根据总功率动态调整安全边际
                if base_wattage <= 300:
                    safety_margin = 100   # 低功耗系统：100W边际
                elif base_wattage <= 450:
                    safety_margin = 200  # 中功耗系统：200W边际  
                else:
                    safety_margin = 200  # 高功耗系统：200W边际
                
            required_wattage = base_wattage + safety_margin
            print(f"💡 智能功率计算: CPU({cpu_tdp}W) + GPU({gpu_tdp}W) + 安全边际({safety_margin}W) = {required_wattage}W")
            query += f" AND CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= {required_wattage}"
        query += f" RETURN n"
    else:
        query += f" RETURN n"

    # AI感知GPU选择算法：当用途为AI且组件为GPU时，优先显存容量而非价格
    if component_type == "gpu" and purpose == "ai":
        # 先移除价格限制，查询所有GPU让后端排序
        # Neo4j的字符串排序会自然地将16GB排在12GB之前（字典序）
        base_query = f"MATCH (n:{label})"
        vram_query = f"{base_query} RETURN n ORDER BY n.vram_size_gb DESC LIMIT 50"
        
        # 先查询显存最大的50个显卡（给Python排序留更多选择空间）
        print(f"--- AI感知GPU选择：显存容量优先策略 ---")
        print(f"第一步：查询显存容量最大的50个显卡")
        query = vram_query
    else:
        # 其他组件或非AI用途使用传统价格排序
        # 特殊处理：AMD平台内存需要频率优先级排序
        if component_type == "ram" and use_frequency_priority and frequency_priority_order:
            query += f" ORDER BY {frequency_priority_order} LIMIT 10"
            print(f"🎯 应用AMD平台内存频率优先排序策略")
        else:
            query += f" ORDER BY n.price {sort_order} LIMIT 10"
    
    print(f"Generated Query for {label}: {query}")
    tool_calls = [{"name": "execute_query", "args": {"query": query, "params": {}}, "id": f"call_{component_type}"}]
    state["messages"] = [AIMessage(content="", tool_calls=tool_calls)]
    return state

def results_processing_node(state: GraphState):
    print("--- Running Results Processing Node ---")
    last_message = state["messages"][-1]
    results = []
    if hasattr(last_message, 'content') and last_message.content:
        try:
            results = json.loads(last_message.content)
        except (json.JSONDecodeError, TypeError):
            print(f"Warning: Could not parse results from message content: {last_message.content}")
            results = []

    # 🔧 修复：转换Neo4j查询结果格式
    # 将 [{'n': {...}}, ...] 格式转换为 [{...}, ...] 格式
    if results and isinstance(results, list) and len(results) > 0:
        if isinstance(results[0], dict) and 'n' in results[0] and 'error' not in results[0]:
            print(f"[FORMAT] 检测到Neo4j节点格式，正在转换 {len(results)} 条记录")
            results = [item['n'] for item in results if 'n' in item and item['n']]
            print(f"[FORMAT] 格式转换完成，现有 {len(results)} 条有效记录")

    state["messages"] = []
    component_type = state["component_plan"][state["current_step_index"]]

    if not results:
        print(f"❌ Query for {component_type} returned no results.")
        state["next_step"] = "handle_query_failure"
        return state

    if isinstance(results, list) and len(results) > 0 and 'error' in results[0]:
        error_message = results[0]['error']
        print(f"❌ Query for {component_type} failed with a database error: {error_message}")
        state["error_logs"].append(f"DB Error for {component_type}: {error_message}")
        state["next_step"] = "handle_query_failure"
        return state
    
    # AI感知GPU选择的第二步：从高显存显卡中筛选符合预算的选项
    if component_type == "gpu" and state.get("purpose") == "ai":
        print(f"第二步：从{len(results)}个GPU中进行AI感知筛选和排序")
        budget_info = state["component_budgets"][component_type]
        min_budget = budget_info['min'] * 0.6  # 允许较大幅度降低预算下限
        max_budget = budget_info['max'] * 1.1  # 允许适度提高预算上限
        
        def extract_vram_gb(vram_str):
            """从显存字符串中提取数值"""
            try:
                if vram_str and 'GB' in str(vram_str):
                    return int(str(vram_str).replace('GB', '').strip())
                return 0
            except (ValueError, AttributeError):
                return 0
        
        def is_nvidia_gpu(gpu):
            """检查是否为NVIDIA显卡"""
            name = get_component_field(gpu, 'name') or ''
            chip = get_component_field(gpu, 'chip') or ''
            return 'GeForce' in name or 'RTX' in name or 'GTX' in name or 'RTX' in chip or 'GTX' in chip
        
        # AI用途优先筛选NVIDIA显卡
        nvidia_gpus = [gpu for gpu in results if is_nvidia_gpu(gpu)]
        amd_gpus = [gpu for gpu in results if not is_nvidia_gpu(gpu)]
        
        print(f"品牌筛选结果: NVIDIA显卡{len(nvidia_gpus)}个, AMD显卡{len(amd_gpus)}个")
        
        # 优先处理NVIDIA显卡
        if nvidia_gpus:
            print("🎯 AI模型部署优先选择NVIDIA显卡（更好的AI框架支持）")
            primary_gpus = nvidia_gpus
            fallback_gpus = amd_gpus
        else:
            print("⚠️ 未找到NVIDIA显卡，回退至AMD显卡")
            primary_gpus = amd_gpus
            fallback_gpus = []
        
        # 对主要选择的显卡按显存容量排序
        primary_gpus.sort(key=lambda x: (
            -extract_vram_gb(get_component_field(x, 'vram_size_gb') or '0GB'),  # 显存越大越优先
            get_component_field(x, 'price') or 0  # 相同显存时价格越低越优先
        ))
        
        print(f"NVIDIA显存容量排序结果（前10名）：")
        for i, gpu in enumerate(primary_gpus[:10]):
            vram = get_component_field(gpu, 'vram_size_gb') or '未知'
            price = get_component_field(gpu, 'price') or 0
            name = get_component_field(gpu, 'name') or '未知'
            in_budget = min_budget <= price <= max_budget
            budget_status = "✅符合预算" if in_budget else f"❌超预算(¥{min_budget:.0f}-¥{max_budget:.0f})"
            print(f"  {i+1:2d}. {name} - {vram}显存 - ¥{price} - {budget_status}")
        
        # 从NVIDIA显卡中筛选符合预算的
        budget_filtered = [gpu for gpu in primary_gpus if min_budget <= gpu.get('price', 0) <= max_budget]
        
        # 检查AMD显卡中是否有符合预算的选项
        amd_budget_filtered = [gpu for gpu in fallback_gpus if min_budget <= gpu.get('price', 0) <= max_budget]
        
        if budget_filtered:
            # 有符合预算的NVIDIA显卡
            if amd_budget_filtered:
                # 同时有符合预算的NVIDIA和AMD显卡，进行性价比比较
                print(f"💰 预算内选择：NVIDIA显卡{len(budget_filtered)}个, AMD显卡{len(amd_budget_filtered)}个")
                print("📊 进行AI用途的性价比分析...")
                
                # 比较最佳性价比
                best_nvidia = budget_filtered[0]
                best_amd = amd_budget_filtered[0]
                
                nvidia_vram = extract_vram_gb(best_nvidia.get('vram_size_gb', '0GB'))
                amd_vram = extract_vram_gb(best_amd.get('vram_size_gb', '0GB'))
                nvidia_price = best_nvidia.get('price', 0)
                amd_price = best_amd.get('price', 0)
                
                # 计算显存/价格比（AI用途的关键指标）
                nvidia_vram_per_yuan = nvidia_vram / nvidia_price if nvidia_price > 0 else 0
                amd_vram_per_yuan = amd_vram / amd_price if amd_price > 0 else 0
                
                print(f"  NVIDIA最佳: {best_nvidia.get('name', '未知')} - {nvidia_vram}GB/¥{nvidia_price} = {nvidia_vram_per_yuan:.4f}GB/元")
                print(f"  AMD最佳: {best_amd.get('name', '未知')} - {amd_vram}GB/¥{amd_price} = {amd_vram_per_yuan:.4f}GB/元")
                
                # 如果AMD的显存/价格比显著更好（超过15%），选择AMD
                if amd_vram_per_yuan > nvidia_vram_per_yuan * 1.15:
                    results = amd_budget_filtered[:5]
                    print(f"🔄 性价比优选：AMD显卡显存性价比更优（{amd_vram_per_yuan:.4f} vs {nvidia_vram_per_yuan:.4f}）")
                else:
                    results = budget_filtered[:10]
                    print(f"🎯 AI兼容性优选：NVIDIA显卡（生态优势+可接受性价比）")
            else:
                # 只有NVIDIA显卡符合预算
                results = budget_filtered[:10]
                print(f"✅ 最终选择：{len(results)}个符合预算的NVIDIA高显存显卡")
        else:
            # NVIDIA显卡超出预算范围，进行预算驱动的灵活选择
            print("⚠️ NVIDIA显卡超出预算范围，进行预算驱动的灵活选择...")
            
            if amd_budget_filtered:
                # 对AMD显卡按显存容量和性价比排序
                fallback_gpus.sort(key=lambda x: (
                    -extract_vram_gb(x.get('vram_size_gb', '0GB')),  # 显存越大越优先
                    x.get('price', 0)  # 相同显存时价格越低越优先
                ))
                
                print(f"💡 发现{len(amd_budget_filtered)}个符合预算的AMD显卡")
                for i, gpu in enumerate(amd_budget_filtered[:5]):
                    vram = gpu.get('vram_size_gb', '未知')
                    price = gpu.get('price', 0)
                    name = gpu.get('name') or gpu.get('model', '未知')
                    print(f"  {i+1}. {name} - {vram}显存 - ¥{price}")
                
                # 比较最好的NVIDIA显卡和AMD显卡的性价比
                best_nvidia = primary_gpus[0] if primary_gpus else None
                best_amd = amd_budget_filtered[0]
                
                nvidia_price = best_nvidia.get('price', 99999) if best_nvidia else 99999
                amd_price = best_amd.get('price', 0)
                
                # 如果最便宜的NVIDIA显卡比预算上限高出10%以上，则选择AMD
                if nvidia_price > max_budget * 1.1:
                    results = amd_budget_filtered[:5]
                    print(f"🔄 预算考虑：选择性价比更高的{len(results)}个AMD显卡（NVIDIA价格过高: ¥{nvidia_price} > ¥{max_budget * 1.1:.0f}）")
                else:
                    # 否则仍然优先NVIDIA（但会在后续预算检查中被拒绝）
                    results = primary_gpus[:5]
                    print(f"🎯 AI兼容性优先：选择{len(results)}个NVIDIA显卡（尽管超预算，但价差可接受）")
            else:
                # 如果AMD显卡也超预算，选择最便宜的NVIDIA显卡
                if primary_gpus:
                    results = primary_gpus[:5]  # 取显存最大的5个NVIDIA显卡
                    print(f"⚠️ 所有显卡都超预算，选择性能最佳的{len(results)}个NVIDIA显卡")
                else:
                    # 完全没有NVIDIA显卡时才选择AMD
                    fallback_gpus.sort(key=lambda x: (-extract_vram_gb(x.get('vram_size_gb', '0GB')), x.get('price', 0)))
                    results = fallback_gpus[:5]
                    print(f"⚠️ 回退选择：{len(results)}个AMD高显存显卡")
    
    state["candidate_lists"][component_type] = results.copy()
    
    # 如果处于回溯模式，过滤掉已排除的选项
    if state.get("is_backtracking", False):
        excluded_list = state.get("backtrack_excluded", {}).get(component_type, [])
        candidates = get_filtered_candidates(component_type, results, excluded_list)
    else:
        candidates = results

    selected_hardware = None
    for candidate in candidates:
        # 🔥 预检查0：平台可行性检查 (仅对CPU生效) - 解决"平台死胡同"问题
        if component_type == "cpu":
            if not check_platform_feasibility(candidate, state):
                print(f"  - Skipping CPU candidate {get_component_field(candidate, 'name') or 'N/A'}: Platform feasibility check failed.")
                continue
                
        # 🔥 预检查0.5：组件个性化约束检查 (所有组件) - 举一反三支持
        if not check_component_constraint_feasibility(component_type, candidate, state):
            print(f"  - Skipping candidate {get_component_field(candidate, 'name') or 'N/A'}: Component constraint check failed.")
            continue

        # 预检查1：预算是否足够
        if state["remaining_budget"] < candidate.get('price', 0):
            print(f"  - Skipping candidate {get_component_field(candidate, 'name') or 'N/A'} (¥{candidate.get('price', 0)}): Exceeds remaining budget (¥{state['remaining_budget']:.0f}).")
            continue

        # 预检查2：兼容性检查
        temp_locked = state["locked_components"].copy()
        temp_locked[component_type] = candidate
        compatibility_result = compatibility_checker.validate_compatibility(temp_locked, component_type)
        if not compatibility_result.is_compatible:
            print(f"  - Skipping candidate {get_component_field(candidate, 'name') or 'N/A'}: Incompatible -> {compatibility_result.error_message}")
            continue

        # 预检查3：全局合理性审查
        if not is_selection_sane(state, component_type, candidate):
            print(f"  - Skipping candidate {get_component_field(candidate, 'name') or 'N/A'}: Failed sanity check.")
            continue
        
        # 如果所有检查都通过，则选择此组件
        selected_hardware = candidate
        full_name = f"{selected_hardware.get('brand', '')} {selected_hardware.get('name', '') or selected_hardware.get('model', '')}"
        print(f"✅ Found suitable component: {full_name.strip()} at ¥{selected_hardware.get('price', 0)}")
        break

    if not selected_hardware:
        # 如果遍历完所有候选项都找不到合适的，则触发回溯或失败处理
        print(f"❌ No suitable candidate found for {component_type} after all checks.")
        state["next_step"] = "handle_query_failure" # 交给失败处理器决定是重试还是回溯
        return state

    # --- 成功锁定组件后的流程 ---
    state["locked_components"][component_type] = selected_hardware
    price = selected_hardware["price"]
    state["remaining_budget"] -= price
    state["current_spent"] += price
    
    # TDP感知散热器预算调整（当CPU被选中时触发）
    if component_type == "cpu" and "cooler" in state["component_plan"]:
        adjust_cooler_budget_for_cpu_tdp(state, selected_hardware)
    
    # 动态预算调控
    remaining_components_list = state["component_plan"][state["current_step_index"]+1:]
    if remaining_components_list:
        state["component_budgets"] = reallocate_budget_after_purchase(
            state["component_budgets"], component_type, price, remaining_components_list
        )
        print(f"--- Budgets reallocated for remaining components. ---")
    
    # 更新预算压力模式 (仅在非危机模式下)
    if not state.get("crisis_mode"):
        new_budget_mode = calculate_budget_pressure(
            state["current_spent"], state["total_budget"], len(remaining_components_list)
        )
        if new_budget_mode != state["budget_mode"]:
            state["budget_mode"] = new_budget_mode
            print(f"--- Budget mode switched to: {new_budget_mode} ---")

    # 如果之前处于回溯模式，现在成功一步，则解除
    if state.get("is_backtracking"):
        state["is_backtracking"] = False
        # 如果危机模式也开启了，一并解除
        if state.get("crisis_mode"):
            state["crisis_mode"] = False
            state["budget_mode"] = "normal"
            print("--- Crisis mode DEACTIVATED. System returning to normal operation. ---")

    state["retry_attempts"] = 0
    state["current_step_index"] += 1
    state["next_step"] = "continue"
    return state

def replan_node(state: GraphState):
    print("--- Running Re-plan Node ---")
    failed_component = state["component_plan"][state["current_step_index"]]
    state["error_logs"].append(f"Query failed for {failed_component}, skipping.")
    print(f"Query for {failed_component} failed, skipping.")
    
    # Also advance the index on failure
    state["current_step_index"] += 1
    return state

def should_trigger_unified_replan(state: GraphState) -> bool:
    """
    判断是否应该触发统一重规划
    避免死循环的关键逻辑
    """
    cumulative_constraints = state.get("cumulative_replan_constraints", {})
    replan_count = state.get("replan_trigger_count", 0)
    failed_log = state.get("failed_components_log", [])
    
    # 条件1：累积的约束组件超过2个
    if len(cumulative_constraints) >= 2:
        print(f"🎯 触发条件1: 累积约束组件数 >= 2 ({len(cumulative_constraints)}个)")
        return True
    
    # 条件2：单个组件重复失败
    if failed_log:
        component_counts = {}
        for log_entry in failed_log:
            comp = log_entry["component"]
            component_counts[comp] = component_counts.get(comp, 0) + 1
        
        for comp, count in component_counts.items():
            if count >= 2:
                print(f"🎯 触发条件2: {comp} 重复失败 {count} 次")
                return True
    
    # 条件3：重规划次数限制
    if replan_count >= 3:
        print(f"⚠️ 已达到最大重规划次数限制 ({replan_count})")
        return False  # 防止无限重规划
    
    # 条件4：累积约束的总价值过高
    if cumulative_constraints:
        total_constraints_value = sum(cumulative_constraints.values())
        total_budget = state.get("total_budget", 0)
        if total_constraints_value > total_budget * 0.4:  # 超过总预算40%
            print(f"🎯 触发条件4: 累积约束价值过高 (¥{total_constraints_value:.0f} > {total_budget * 0.4:.0f})")
            return True
    
    return False


def handle_query_failure_node(state: GraphState):
    """
    增强版查询失败处理：
    1. 前两次失败：扩大搜索范围重试
    2. 第三次失败：检查是否为"价格真空区"问题，若是则自动校正预算后重试
    3. 若不是"价格真空区"问题，则启动原有的"预算借贷"机制
    4. 预算借贷失败：触发回溯
    
    修复：添加死循环检测，强制回溯机制
    """
    print("=== 增强版查询失败处理 V4 (修复累积计数器) ===")
    
    failed_component = state["component_plan"][state["current_step_index"]]
    retry_count = state.get("retry_attempts", 0)
    max_retries = 2
    
    # 死循环检测：检查同一组件的累积失败次数 (修复持久化问题)
    component_failure_key = f"{failed_component}_total_failures"
    
    # 确保使用正确的状态字段名进行累积失败计数
    if state.get(component_failure_key) is None:
        state[component_failure_key] = 0
    
    # 累积失败次数递增
    state[component_failure_key] = state.get(component_failure_key, 0) + 1
    total_failures = state[component_failure_key]
    
    print(f"📊 {failed_component} 累积失败次数: {total_failures} (修正版)")
    print(f"🔍 当前状态中所有失败计数器: {[(k, v) for k, v in state.items() if k.endswith('_total_failures')]}")
    
    # 🔥 新增：L3级别触发机制 - 第3次失败时执行无价格限制诊断
    if total_failures == 3:
        print(f"🎯 L3级别触发机制: {failed_component} 累积失败3次，执行无价格限制诊断")
        l3_result = execute_l3_diagnosis(failed_component, state)
        
        if l3_result["action"] == "select_component":
            # 情况A：找到了可接受的组件，直接锁定
            component_data = l3_result["component"]
            print(f"✅ L3诊断成功：找到可接受的{failed_component}，直接锁定")
            print(f"   组件：{component_data.get('brand', '')} {component_data.get('name', '')}")
            print(f"   价格：¥{component_data.get('price', 0):.0f} (预算：¥{state['component_budgets'][failed_component]['ideal']:.0f})")
            
            # 直接锁定组件并更新状态
            state["locked_components"][failed_component] = component_data
            state["current_spent"] += component_data.get("price", 0)
            state["remaining_budget"] -= component_data.get("price", 0)
            
            # 移动到下一个组件
            state["current_step_index"] += 1
            state["retry_attempts"] = 0
            state["next_step"] = "continue"
            
            # 重置该组件的失败计数器
            state[component_failure_key] = 0
            return state
            
        elif l3_result["action"] == "impossible_constraints":
            # 情况B：用户需求无法满足，直接结束
            print(f"❌ L3诊断结果：{failed_component} 无法满足用户的功能/个性化需求")
            print(f"   原因：{l3_result.get('reason', '未知')}")
            state["error_logs"].append(f"L3诊断失败：{failed_component} - {l3_result.get('reason', '无法满足需求')}")
            state["next_step"] = "finish"
            state["final_explanation"] = f"很抱歉，无法找到满足您需求的{failed_component}硬件。{l3_result.get('reason', '')}"
            return state
        
        else:
            # L3诊断也失败了，继续原有流程
            print(f"⚠️ L3诊断未能解决问题，继续原有流程")
    
    # 强制回溯条件：任何组件累积失败超过5次 (更积极的阈值)
    if total_failures >= 5:
        print(f"🔴 DEADLOCK DETECTED: {failed_component} 累积失败{total_failures}次，强制触发回溯")
        state["next_step"] = "backtrack"
        return state
    
    # 智能回溯条件1：如果多个组件都在反复失败，说明配置方案有问题 (修改：避免与L3机制冲突)
    if total_failures >= 4:  # 从3改为4，让L3机制优先处理
        other_failing_components = sum(1 for key, value in state.items() 
                                     if key.endswith('_total_failures') and value >= 2)
        if other_failing_components >= 2:
            print(f"🔴 CONFIGURATION ISSUE DETECTED: 多个组件反复失败，触发智能回溯")
            state["next_step"] = "backtrack"
            return state
    
    # 新增：全局步数限制检查
    global_step_count = state.get("global_step_count", 0)
    if global_step_count >= 80:  # 在80步时主动触发回溯，避免达到100步限制
        print(f"🔴 STEP LIMIT PROTECTION: 已执行{global_step_count}步，预防性触发回溯")
        state["next_step"] = "backtrack"
        return state
    
    # 第一和第二次失败：扩大搜索范围
    if retry_count < max_retries:
        state["retry_attempts"] = retry_count + 1
        print(f"第{retry_count + 1}次重试，扩大搜索范围：{failed_component}")
        state["next_step"] = "retry_query"
        return state
    
    # 多次重试失败：启动高级诊断与修复
    print(f"--- 多次查询失败，启动对 {failed_component} 的高级诊断 --- ")
    
    # 诊断第一步：获取市场上该类兼容组件的真实价格范围
    min_compatible_price = get_minimum_compatible_price(failed_component, state)
    max_compatible_price = get_maximum_compatible_price(failed_component, state)
    current_min_budget_for_component = state["component_budgets"][failed_component]["min"]

    # 诊断第二步：判断是否为"价格真空区"问题
    if min_compatible_price and max_compatible_price and current_min_budget_for_component > max_compatible_price:
        print(f"⚠️ 诊断结果：价格真空区。预算下限 ¥{current_min_budget_for_component:.0f} > 最高市价 ¥{max_compatible_price:.0f}。")
        print(f"--- 正在自动校正 {failed_component} 的预算以匹配市场 --- ")

        # 解决方案：直接、精准地调整该组件的预算，使其落入实际存在的价格区间
        state["component_budgets"][failed_component]["ideal"] = (min_compatible_price + max_compatible_price) / 2
        state["component_budgets"][failed_component]["min"] = min_compatible_price * 0.9
        state["component_budgets"][failed_component]["max"] = max_compatible_price * 1.1
        
        # 重置重试计数器，并立即再次尝试查询
        state["retry_attempts"] = 0
        state["next_step"] = "retry_query"
        print(f"✅ 预算校正完成，将以新的预算范围重新查询 {failed_component}。")
        return state

    # 新增：电源功率需求降级机制
    if failed_component == "psu" and not min_compatible_price:
        print(f"🔋 电源诊断：尝试降低功率需求以匹配可用产品")
        
        # 检查是否是功率需求过高导致的问题
        if ("cpu" in state.get("locked_components", {}) and 
            "gpu" in state.get("locked_components", {})):
            
            # 尝试更激进的功率降级
            cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
            gpu_tdp_str = state["locked_components"]["gpu"].get("tdp_watt", "0")
            cpu_match = __import__("re").search(r'(\d+)', cpu_tdp_str)
            gpu_match = __import__("re").search(r'(\d+)', gpu_tdp_str)
            cpu_tdp = int(cpu_match.group(1)) if cpu_match else 0
            gpu_tdp = int(gpu_match.group(1)) if gpu_match else 0
            
            # 记录功率降级尝试次数
            psu_power_downgrade_key = "psu_power_downgrade_attempts"
            downgrade_attempts = state.get(psu_power_downgrade_key, 0)
            
            if downgrade_attempts < 2:  # 最多尝试2次功率降级
                state[psu_power_downgrade_key] = downgrade_attempts + 1
                
                # 逐步降低安全边际
                if downgrade_attempts == 0:
                    new_safety_margin = 50  # 第一次：降至50W
                else:
                    new_safety_margin = 30  # 第二次：降至30W（极限）
                
                print(f"🔽 电源功率降级 (第{downgrade_attempts+1}次): 安全边际降至{new_safety_margin}W")
                
                # 临时存储降级的功率需求，供查询使用
                state["psu_reduced_safety_margin"] = new_safety_margin
                
                # 重置重试计数器并重新查询
                state["retry_attempts"] = 0
                state["next_step"] = "retry_query"
                return state
            else:
                print(f"⚠️ 电源功率降级已达极限，继续常规处理流程")
                # 清除功率降级状态，避免影响后续流程
                if psu_power_downgrade_key in state:
                    del state[psu_power_downgrade_key]
                if "psu_reduced_safety_margin" in state:
                    del state["psu_reduced_safety_margin"]

    # 诊断第三步：如果不是价格真空区问题，则按原计划启动预算借贷（营救）
    print(f"--- 诊断结果：非价格真空区问题，启动预算营救程序 --- ")
    if not min_compatible_price:
        print(f"❌ 无法找到{failed_component}的任何兼容配件，必须回溯")
        state["next_step"] = "backtrack"
        return state
    
    borrowing_result = calculate_budget_borrowing(
        state, failed_component, min_compatible_price
    )
    
    if borrowing_result['success']:
        print(f"✅ 预算借贷分析完成，开始执行实际降级操作...")
        
        # === 核心改造：立即执行预算营救的降级操作 ===
        borrowing_plan = borrowing_result['borrowing_plan']
        total_actually_released = 0.0
        successful_downgrades = []
        
        for lender_info in borrowing_plan:
            lender_component = lender_info['lender']
            target_price = lender_info['new_target']
            expected_savings = lender_info['amount']
            
            print(f"🔄 正在为 {lender_component} 寻找 ¥{target_price:.0f} 以下的降级选择...")
            
            # 调用智能降级算法为出借组件寻找替代品，确保兼容性
            cheaper_component = find_cheaper_component(lender_component, target_price, state)
            
            if cheaper_component:
                old_component = state['locked_components'][lender_component]
                old_price = old_component.get('price', 0)
                new_price = cheaper_component.get('price', 0)
                actual_savings = old_price - new_price
                
                # 关键兼容性检查：确保降级后的组件不会破坏现有兼容性
                compatibility_check = validate_component_compatibility(lender_component, cheaper_component, state)
                if not compatibility_check['is_compatible']:
                    print(f"❌ {lender_component} 降级失败: {compatibility_check['reason']}")
                    continue
                
                # 立即更新状态：用新组件替换旧组件
                state['locked_components'][lender_component] = cheaper_component
                
                # 更新预算状态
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
                print(f"❌ {lender_component} 降级失败: 无法找到 ¥{target_price:.0f} 以下的合适替代品")
        
        # 检查是否有足够的实际节省来支撑失败组件
        budget_deficit = borrowing_result.get('budget_deficit', min_compatible_price - state["component_budgets"][failed_component]["ideal"])
        if total_actually_released >= budget_deficit * 0.8:  # 允许80%覆盖率
            # === 为失败组件注入新的预算 ===
            print(f"💰 实际释放预算 ¥{total_actually_released:.0f}，注入到 {failed_component} 预算中")
            
            # 将实际释放的预算加到失败组件的预算中
            state["component_budgets"][failed_component]["ideal"] += total_actually_released
            state["component_budgets"][failed_component]["min"] = state["component_budgets"][failed_component]["ideal"] * 0.8
            state["component_budgets"][failed_component]["max"] = state["component_budgets"][failed_component]["ideal"] * 1.1
            
            print(f"🎯 {failed_component} 新预算: ¥{state['component_budgets'][failed_component]['ideal']:.0f}")
            print(f"📊 成功执行的降级操作:")
            for downgrade in successful_downgrades:
                print(f"  • {downgrade['component']}: {downgrade['new_component']} (¥{downgrade['old_price']:.0f} → ¥{downgrade['new_price']:.0f})")
            
            # 重置重试计数器并继续查询
            state["retry_attempts"] = 0
            state["next_step"] = "retry_query"
            print(f"🚀 所有状态已更新完毕，准备为 {failed_component} 重新查询")
        else:
            print(f"❌ 实际释放预算不足 (¥{total_actually_released:.0f} < 需要¥{budget_deficit:.0f})")
            
            # 新增：强制预算注入机制（当预算营救失败时）
            if budget_deficit <= 200:  # 如果差额不大（≤200元），强制注入预算
                print(f"🔧 差额较小(¥{budget_deficit:.0f})，启动强制预算注入")
                state["component_budgets"][failed_component]["ideal"] += budget_deficit
                state["component_budgets"][failed_component]["min"] = state["component_budgets"][failed_component]["ideal"] * 0.8
                state["component_budgets"][failed_component]["max"] = state["component_budgets"][failed_component]["ideal"] * 1.1
                
                print(f"💰 强制注入预算 ¥{budget_deficit:.0f} 到 {failed_component}")
                print(f"🎯 {failed_component} 新预算: ¥{state['component_budgets'][failed_component]['ideal']:.0f}")
                
                # 重置重试计数器并继续查询
                state["retry_attempts"] = 0
                state["next_step"] = "retry_query"
                print(f"🚀 强制预算注入完成，准备为 {failed_component} 重新查询")
                return state
            
            # === 新增：累积约束逻辑，避免死循环 ===
            if not state.get("cumulative_replan_constraints"):
                state["cumulative_replan_constraints"] = {}
            if not state.get("failed_components_log"):
                state["failed_components_log"] = []
            if not state.get("replan_trigger_count"):
                state["replan_trigger_count"] = 0
            
            # 记录此组件的最低价格约束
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
            
            # 检查是否应该触发统一重规划
            if should_trigger_unified_replan(state):
                print("🚨 触发统一重规划，解决所有累积约束")
                state['next_step'] = "re_plan"
            else:
                print("🔄 尝试回溯处理当前约束")
                state["next_step"] = "backtrack"
    else:
        # 预算营救失败时，检查是否应该启动带约束的战略重规划
        if min_compatible_price and min_compatible_price > current_min_budget_for_component * 2:
            # 当最低兼容价格显著高于当前预算分配时，启动战略重规划
            print(f"--- 战略规划失败：{failed_component}的最低市场价(¥{min_compatible_price:.0f})显著高于分配预算(¥{current_min_budget_for_component:.0f})。---")
            print("--- 启动带约束的战略重规划... ---")
            
            state['replan_constraints'] = {
                "component": failed_component,
                "min_price": min_compatible_price,
                "reason": f"市场最低价¥{min_compatible_price:.0f}超出预算分配¥{current_min_budget_for_component:.0f}"
            }
            state['next_step'] = "re_plan"
            return state
        else:
            print(f"❌ 预算营救失败，无法为 {failed_component} 筹集足够资金，必须回溯。")
            state["next_step"] = "backtrack"
        
    return state


def handle_compatibility_failure_node(state: GraphState):
    """处理兼容性检查失败的重选节点（增强版）"""
    print("--- Running Compatibility Failure Handler ---")
    component_type = state["component_plan"][state["current_step_index"]]
    
    # 获取当前组件的候选列表，并移除已尝试失败的第一个
    candidate_list = state.get("candidate_lists", {}).get(component_type, [])
    remaining_candidates = candidate_list[1:]
    
    if remaining_candidates:
        print(f"--- Searching for a compatible alternative for {component_type.upper()} ---")
        # 尝试从剩余候选项中选择
        for i, candidate in enumerate(remaining_candidates, 1):
            print(f"--- Attempting candidate {i}: {candidate.get('brand', '')} {get_component_field(candidate, 'name') or ''} ---")
            
            # 临时添加到locked_components进行兼容性检查
            temp_locked = state["locked_components"].copy()
            temp_locked[component_type] = candidate
            
            compatibility_result = compatibility_checker.validate_compatibility(
                temp_locked, 
                component_type
            )
            
            if compatibility_result.is_compatible:
                # 找到兼容的候选项
                print(f"✅ Found a compatible alternative: {candidate.get('brand', '')} {get_component_field(candidate, 'name') or ''}")
                
                # 更新状态以锁定此新组件
                state["locked_components"][component_type] = candidate
                state["remaining_budget"] -= candidate["price"]
                state["current_spent"] += candidate["price"]
                
                # 重置计数器并继续
                state["retry_attempts"] = 0
                state["compatibility_failure_count"] = 0
                state["current_step_index"] += 1
                state["next_step"] = "continue"
                return state
            else:
                print(f"❌ Candidate is also incompatible: {compatibility_result.error_message}")
    
    # 如果所有候选项都试过或没有候选项，则识别冲突根源并触发回溯
    print(f"--- No compatible alternatives found for {component_type.upper()}. Identifying conflict source. ---")
    
    # 使用兼容性检查器来确定应该重选哪个组件
    error_message = state.get("error_logs", [""])[-1]
    reselection_priorities = compatibility_checker.get_reselection_priority(
        component_type, error_message
    )
    
    # 找到优先级最高的、且已存在的组件作为回溯的“罪魁祸首”
    backtrack_culprit = None
    for culprit in reselection_priorities:
        if culprit in state["locked_components"]:
            backtrack_culprit = culprit
            break
    
    if backtrack_culprit:
        print(f"--- Conflict source identified: {backtrack_culprit.upper()}. Triggering backtrack. ---")
        state["backtrack_culprit"] = backtrack_culprit
    else:
        # 如果没有找到明确的冲突源，则进行通用回溯
        print(f"--- Could not identify a specific conflict source. Triggering general backtrack. ---")
        state["backtrack_culprit"] = None # 清除可能存在的旧标记

    state["next_step"] = "backtrack"
    return state


def initiate_backtracking_node(state: GraphState):
    """
    回溯启动节点：当遇到死局时启动智能回溯流程
    """
    print("--- 运行回溯启动节点 ---")
    
    # 获取失败的组件类型
    failed_component_type = state["component_plan"][state["current_step_index"]]
    
    # 检查是否因为预算超支触发回溯
    budget_deficit = state.get("budget_deficit", 0.0)
    
    # 调用回溯处理函数
    state = initiate_backtracking(state, failed_component_type, budget_deficit)
    
    # 清除预算不足标记
    if "budget_deficit" in state:
        del state["budget_deficit"]
    
    return state

def should_continue_node(state: GraphState):
    """ 唯一的流程控制节点：推进索引，并决定是继续还是结束。"""
    print("--- Running Decision Node ---")
    current_index = state["current_step_index"]
    
    if current_index >= len(state["component_plan"]):
        print("Decision: Finish")
        state["next_step"] = "finish"
    else:
        print(f"Decision: Continue to step {current_index}")
        state["next_step"] = "continue"
    return state


def budget_crisis_node(state: GraphState):
    """
    预算危机决策节点：当标准流程失败时，决定是放弃GPU还是启动回溯。
    """
    print("--- Running Budget Crisis Node ---")
    
    # 条件：总预算极低（低于3000元），原始计划包含GPU，且尚未放弃过GPU
    if (state["total_budget"] < 3000 and 
        "gpu" in state["component_plan"] and 
        not state["gpu_dropped"]):
        
        print("--- Budget crisis detected. Attempting to drop GPU and re-plan. ---")
        
        # 1. 获取GPU的预算并从预算字典中移除
        gpu_budget = state["component_budgets"].pop("gpu", 0)
        
        # 2. 将GPU预算按比例重新分配给剩余组件
        remaining_components = state["component_budgets"].keys()
        total_remaining_budget = sum(state["component_budgets"].values())
        
        for comp in remaining_components:
            proportion = state["component_budgets"][comp] / total_remaining_budget
            state["component_budgets"][comp] += gpu_budget * proportion
            
        # 3. 更新组件计划，移除GPU
        state["component_plan"].remove("gpu")
        
        # 4. 重置整个流程状态
        state["locked_components"] = {}
        state["current_step_index"] = 0
        state["remaining_budget"] = state["total_budget"]
        state["current_spent"] = 0.0
        state["budget_mode"] = "strict_economy" # 强制设为最严格的节约模式
        state["retry_attempts"] = 0
        state["error_logs"] = []
        state["candidate_lists"] = {}
        state["is_backtracking"] = False
        state["backtrack_excluded"] = {}
        state["backtrack_depth"] = 0
        
        # 5. 标记GPU已放弃，并设置解释话术
        state["gpu_dropped"] = True
        state["final_explanation"] = "⚠️ 注意：您的预算非常紧张，为了确保核心组件（如CPU、内存）的性能和品质，我们推荐采用集成显卡（核显）方案。我们已将原显卡的预算智能地分配到其他硬件上，为您打造一套性能更均衡的无独立显卡配置。"
        
        # 6. 指示流程重新开始
        state["next_step"] = "re-plan_after_drop"
        return state
        
    else:
        # 如果不满足放弃GPU的条件，则按原计划进入回溯
        print("--- Budget crisis not applicable or GPU already dropped. Proceeding to backtrack. ---")
        state["next_step"] = "backtrack"
        return state



from langgraph.prebuilt import ToolNode
from tools import llm, get_component_info, find_all_possible_upgrades

# 创建工具执行器
tool_executor = ToolNode([get_component_info, find_all_possible_upgrades])

def re_plan_node(state: GraphState):
    """
    升级版战略重规划节点：支持多目标平衡，避免死循环
    能够同时处理多个组件的约束，避免"按下葫芦浮起瓢"的问题
    """
    print("--- 运行升级版战略重规划节点（多目标平衡）---")
    
    # 初始化重规划计数器
    if not state.get("replan_trigger_count"):
        state["replan_trigger_count"] = 0
    
    state["replan_trigger_count"] += 1
    
    # 检查重规划次数限制
    if state["replan_trigger_count"] > 3:
        print("⚠️ 已达到最大重规划次数限制，强制结束避免死循环")
        state["next_step"] = "finish"
        return state
    
    # 获取累积约束和单次约束
    cumulative_constraints = state.get("cumulative_replan_constraints", {})
    single_constraint = state.get("replan_constraints", {})
    
    # 合并所有约束
    all_constraints = cumulative_constraints.copy()
    if single_constraint and single_constraint.get("component"):
        comp = single_constraint["component"]
        price = single_constraint["min_price"]
        all_constraints[comp] = price
    
    if not all_constraints:
        print("❌ 未找到任何重规划约束，回退到回溯模式")
        state["next_step"] = "backtrack"
        return state
    
    print(f"=== 第{state['replan_trigger_count']}次战略重规划 ===")
    print(f"📋 需要同时满足的所有约束：")
    total_constraint_value = 0
    for comp, min_price in all_constraints.items():
        print(f"   • {comp}: 最低 ¥{min_price:.0f}")
        total_constraint_value += min_price
    
    # 简化的约束可行性检查（信任强化的AI预算策略师）
    total_budget = state.get("total_budget", 0)
    
    print(f"💰 约束总价值: ¥{total_constraint_value:.0f}")
    print(f"💰 总预算: ¥{total_budget:.0f}")
    
    if total_constraint_value > total_budget * 0.8:
        print("⚠️ 累积约束价值过高，可能超出预算承受能力")
        print("🔄 回退到回溯模式尝试替代方案")
        state["next_step"] = "backtrack"
        return state
    
    # 调用升级版的AI预算策略师，传入重规划约束
    try:
        print("🧠 === 启动多目标约束AI战略重规划 ===")
        
        # 获取实时平台成本数据
        print("🔍 === 查询实时平台成本数据 ===")
        platform_costs = get_platform_entry_costs()
        
        # 获取用户需求参数
        user_request = state.get("user_request", "")
        budget = state.get("total_budget", 0)
        purpose = state.get("purpose", "general")
        preferences = state.get("preferences", [])
        required_components = state.get("required_components", [])
        detailed_use_case = state.get("detailed_use_case", "")
        
        # 构建多目标约束信息
        multi_constraints = {
            "type": "multi_component",
            "constraints": all_constraints,
            "total_constraint_value": total_constraint_value,
            "replan_attempt": state["replan_trigger_count"],
            "reason": f"第{state['replan_trigger_count']}次重规划，同时满足{len(all_constraints)}个组件约束"
        }
        
        # 调用升级版AI预算策略师，传入多目标约束
        ai_replan_result = get_ai_budget_plan(
            user_request, budget, purpose, preferences, 
            required_components, detailed_use_case, multi_constraints, platform_costs
        )
        
        # 重新计算组件预算
        component_budgets = {}
        for component, ratio in ai_replan_result["component_budgets_ratio"].items():
            ideal_budget = budget * ratio
            component_budgets[component] = {
                "ideal": ideal_budget,
                "min": ideal_budget * 0.8,
                "max": ideal_budget * 1.1
            }
        
        # 关键：验证AI策略师的输出是否满足约束，如不满足则强制修正
        print("🔍 === 约束合规性验证 ===")
        constraint_violations = []
        total_budget = state.get("total_budget", 0)
        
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
        
        # 如果存在约束违反，强制修正
        if constraint_violations:
            print(f"⚠️ 发现{len(constraint_violations)}个约束违反，执行强制预算修正")
            
            # 计算总缺口
            total_shortage = sum(v["shortage"] for v in constraint_violations)
            print(f"总约束缺口: ¥{total_shortage:.0f}")
            
            # 强制修正：确保约束组件获得最低预算
            for violation in constraint_violations:
                comp = violation["component"]
                required = violation["required"]
                component_budgets[comp]["ideal"] = required
                component_budgets[comp]["min"] = required * 0.9  # 稍微宽松一点
                component_budgets[comp]["max"] = required * 1.3
                print(f"🔧 强制修正 {comp}: ¥{required:.0f}")
            
            # 重新分配剩余预算给非约束组件
            constraint_total = sum(all_constraints.values())
            remaining_budget = total_budget - constraint_total
            non_constraint_components = [c for c in component_budgets.keys() if c not in all_constraints]
            
            if non_constraint_components and remaining_budget > 0:
                # 按原有比例重新分配剩余预算
                original_non_constraint_total = sum(
                    component_budgets[c]["ideal"] for c in non_constraint_components
                )
                
                if original_non_constraint_total > 0:
                    for comp in non_constraint_components:
                        original_ratio = component_budgets[comp]["ideal"] / original_non_constraint_total
                        new_budget = remaining_budget * original_ratio
                        component_budgets[comp]["ideal"] = max(new_budget, 50)  # 最低50元
                        component_budgets[comp]["min"] = component_budgets[comp]["ideal"] * 0.8
                        component_budgets[comp]["max"] = component_budgets[comp]["ideal"] * 1.1
                        print(f"🔄 重新分配 {comp}: ¥{new_budget:.0f}")
        
        print("✅ 多目标约束战略重规划完成")
        print(f"📊 最终预算分配：")
        for comp, budget_info in component_budgets.items():
            if comp in all_constraints:
                print(f"   🎯 {comp}: ¥{budget_info.get('ideal', 0):.0f} (约束: ≥¥{all_constraints[comp]:.0f})")
            else:
                print(f"   • {comp}: ¥{budget_info.get('ideal', 0):.0f}")
        
        # 更新状态为修正后的预算方案
        state["component_budgets"] = component_budgets
        state["ai_budget_reasoning"] = ai_replan_result.get('reasoning', '')
        state["ai_platform_recommendation"] = ai_replan_result.get('platform_recommendation', '')
        
        # 重置整个流程状态，从头开始配置
        print("=== 重置流程状态，基于新战略方案重新开始 ===")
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
        
        # === 重要：清除累积约束，避免重复应用 ===
        state["cumulative_replan_constraints"] = {}
        state["failed_components_log"] = []
        state["replan_constraints"] = None
        
        # 指示开始新的配置流程
        state["next_step"] = "continue"
        
        print(f"🚀 基于多目标平衡战略方案重新开始组件选择流程")
        print(f"🔄 已清除所有累积约束，开始全新流程")
        
    except Exception as e:
        print(f"❌ 带约束的战略重规划失败: {e}")
        print("回退到传统回溯模式...")
        state["next_step"] = "backtrack"
    
    return state


# --- 修改：重构优化流程的节点 ---

def optimization_node(state: GraphState) -> GraphState:
    """优化流程的入口，只负责调用工具获取升级选项"""
    print("--- 运行优化流程入口：搜寻所有升级可能性... ---")
    
    all_upgrades = find_all_possible_upgrades.invoke({
        "current_config": state["locked_components"],
        "remaining_budget": state["remaining_budget"],
        "personalization_data": state.get("personalization_data", {})
    })
    
    # 将工具的输出结果（一个dict）转换为JSON字符串，存入messages
    upgrades_str = json.dumps(all_upgrades, indent=2, ensure_ascii=False) if all_upgrades else "null"
    state["messages"] = [AIMessage(content=upgrades_str)]
    
    return state

def optimizer_reasoning_node(state: GraphState) -> GraphState:
    """由LLM驱动的优化思考节点，只负责决策，输出自然语言"""
    print("--- 运行LLM专家优化节点 (第一步：思考与决策) ---")

    all_upgrades = state.get("messages")[-1].content
    if not all_upgrades or all_upgrades == "null":
        print("--- 未找到任何组件的可用升级，优化流程结束。 ---")
        state["final_explanation"] = "已在预算范围内为您选择了最佳基础配置。经过对市场上所有兼容硬件的探索，未发现当前剩余预算下有更具性价比的升级选项。"
        state["next_step"] = "finish"
        return state

    initial_config_json = json.dumps(state["locked_components"], indent=2, ensure_ascii=False)
    remaining_budget = state["remaining_budget"]
    
    # 提取用户的个性化颜色要求
    personalization_requirements = ""
    personalization_data = state.get('personalization_data', {})
    if personalization_data:
        # 组件特定颜色要求
        component_prefs = personalization_data.get('component_preferences', {})
        if component_prefs:
            color_requirements = []
            for comp, prefs in component_prefs.items():
                if prefs.get('color'):
                    comp_name = {'gpu': '显卡', 'case': '机箱', 'motherboard': '主板', 'ram': '内存', 'psu': '电源', 'cooler': '散热器'}.get(comp, comp)
                    color_requirements.append(f"{comp_name}要{prefs['color']}")
            if color_requirements:
                personalization_requirements = f"**用户个性化颜色要求:** {', '.join(color_requirements)}\n"
        
        # 全局颜色要求
        elif personalization_data.get('color_preferences'):
            colors = personalization_data['color_preferences']
            if isinstance(colors, list) and colors:
                personalization_requirements = f"**用户个性化颜色要求:** 所有组件尽可能选择{colors[0]}\n"
    
    prompt = f"""
⚠️ **关键决策原则**: 
1. 对于有颜色属性的组件：用户颜色要求 > 性能升级 > 预算最大化
2. 对于无颜色属性的组件（CPU、存储）：可正常按性能和预算考虑升级
3. 宁可不升级有颜色属性的组件，也不违反用户的颜色要求

你是一位顶级的DIY电脑配置专家，你的任务是在严格的预算约束下，分析并决定最优的升级方案。

**用户原始需求:** "{state['user_request']}"
{personalization_requirements}**当前剩余预算:** {remaining_budget}元 (这是你可以花费的最大金额！)
**系统已生成的基础配置:**
```json
{initial_config_json}
```
**可选的升级选项清单:**
```json
{all_upgrades}
```

**组件颜色属性分类:**
- 无颜色属性：CPU、存储设备（不受颜色约束，可正常升级）
- 有颜色属性：显卡、主板、内存、电源、散热器、机箱（必须符合颜色要求）

**重要约束条件:**
{f"- 必须严格遵循用户的个性化颜色要求，不得擅自更改用户指定的组件颜色" if personalization_requirements else ""}
- 只能升级对用户核心需求（{state['purpose']}）最有价值的组件
- 总花费不得超过剩余预算{remaining_budget}元
- 除非用户明确要求你自由搭配颜色，否则不要修改用户的个性化颜色偏好

**个性化约束处理规则:**
- 个性化颜色要求具有最高优先级，任何升级都不得违反用户的颜色偏好
- 注意：CPU和存储设备没有颜色属性，不受颜色约束影响
- 有颜色属性的组件（显卡、主板、内存、电源、散热器、机箱）必须严格遵循颜色要求
- 如果某个有颜色属性的高优先级组件没有符合颜色要求的升级选项，则跳过该组件的升级
- 优先在符合颜色要求的组件中寻找最佳升级组合

**升级优先级规则（重要）:**
- 第一优先级：在兼容性允许的条件下，优先考虑升级CPU和显卡（GPU），这两个组件对性能影响最大
- 第二优先级：考虑升级内存（RAM）和硬盘（存储），这些组件对用户体验有显著改善
- 第三优先级：其他组件（主板、电源、散热器、机箱）只有在前两级组件无法升级或预算充足时才考虑

**你的决策任务:**
请仔细分析以上信息，然后用自然语言清晰地阐述你的最终升级决策。你的思考过程应该包括：
1. 首先检查CPU和显卡是否有兼容的升级选项：
   - CPU：只需考虑兼容性和预算，无颜色限制
   - 显卡：必须同时满足兼容性、预算和颜色要求，如果没有符合颜色要求的选项则跳过
2. 如果CPU/显卡升级后还有剩余预算，再考虑内存和存储的升级
   - 存储：只需考虑兼容性和预算，无颜色限制
   - 内存：必须符合颜色要求，如果没有符合颜色的选项则跳过
3. 计算不同升级组合的总花费，并确保最终选择的组合总价不超过 {remaining_budget}元
4. 严格遵循用户的个性化颜色要求，不要擅自改变用户明确指定的组件颜色
5. 明确地、不含糊地说明你最终决定升级哪些组件，以及选择的具体型号。如果没有合适的升级，也请明确说明
6. **颜色约束冲突处理**: 当遇到以下情况时的处理方式：
   - 如果有颜色属性的高优先级组件没有符合颜色的选项 → 明确说明跳过，转向其他组件
   - 如果符合颜色的升级选项超出预算 → 在预算范围内选择最接近的选项或放弃升级
   - 如果低优先级组件有符合颜色的选项 → 可以考虑升级，但要说明理由

**输出要求:**
请直接输出你的分析和决策过程，以纯文本形式。
例如: "经过分析，我首先考虑CPU和显卡升级。CPU方面，由于CPU没有颜色属性，找到了AM5 CPU升级选项，价格在预算范围内，选择升级CPU。显卡方面，虽然找到了性能更好的选项，但都不是白色，不符合用户颜色要求，因此跳过显卡升级。剩余预算考虑其他组件，找到了白色散热器升级选项，符合颜色要求且在预算内，选择升级。因此最终决定升级CPU和散热器。"
"""
    
    print("--- 正在请求'思考模型'进行升级决策... ---")
    from tools import get_thinking_llm
    llm_instance = get_thinking_llm()
    response = llm_instance.invoke([HumanMessage(content=prompt)])
    
    # 将思考过程的文本存入state，传递给下一个节点
    state["messages"] = [AIMessage(content=response.content)]
    return state

def optimizer_formatter_node(state: GraphState) -> GraphState:
    """由LLM驱动的优化格式化节点，将思考结果转换为JSON"""
    print("--- 运行LLM专家优化节点 (第二步：提取与格式化) ---")
    
    reasoning_text = state["messages"][-1].content
    
    # 🔧 修复: 获取原始升级选项数据，以便正确提取完整的组件信息
    # 从state["messages"]的倒数第二个消息获取原始升级数据 (optimization_node存储的)
    original_upgrades_text = None
    if len(state["messages"]) >= 2:
        # optimizer_reasoning_node修改了messages[-1]，原始数据应该在之前
        # 需要重新获取原始升级数据
        pass
    
    # 重新调用find_all_possible_upgrades获取原始详细数据
    all_upgrades = find_all_possible_upgrades.invoke({
        "current_config": state["locked_components"],
        "remaining_budget": state["remaining_budget"],
        "personalization_data": state.get("personalization_data", {})
    })
    original_upgrades_json = json.dumps(all_upgrades, indent=2, ensure_ascii=False) if all_upgrades else "{}"
    
    # 提取用户个性化颜色要求
    personalization_requirements = ""
    personalization_data = state.get('personalization_data', {})
    if personalization_data:
        component_prefs = personalization_data.get('component_preferences', {})
        if component_prefs:
            color_requirements = []
            for comp, prefs in component_prefs.items():
                if prefs.get('color'):
                    comp_name = {'gpu': '显卡', 'case': '机箱', 'motherboard': '主板', 'ram': '内存', 'psu': '电源', 'cooler': '散热器'}.get(comp, comp)
                    color_requirements.append(f"{comp_name}必须是{prefs['color']}")
            if color_requirements:
                personalization_requirements = f"\n**用户个性化约束:** {', '.join(color_requirements)}"
    
    prompt = f"""
你需要根据专家的分析报告，从原始升级选项中提取出专家最终决定要升级的组件，并返回完整的组件信息。

**专家分析报告:**
"{reasoning_text}"
{personalization_requirements}
**原始可用升级选项（包含完整详细信息）:**
```json
{original_upgrades_json}
```

**任务说明:**
1. 仔细阅读专家的分析报告，理解他最终决定升级哪些组件
2. 对于每个决定升级的组件，从原始升级选项中找到对应的完整信息（包括准确的price, purchase_url, brand, model等所有字段）
3. 严格遵循用户的个性化颜色约束，不得选择与用户要求颜色不符的组件
4. 对于专家没有明确提到要升级的组件，请将其值设置为null

**输出要求:**
请严格按照以下JSON格式返回你的决策：

{{
  "selected_upgrades": {{
    "cpu": {{ /* 如果选择升级CPU，从原始数据中复制完整的CPU升级项信息，否则为null */ }},
    "gpu": {{ /* 如果选择升级GPU，从原始数据中复制完整的GPU升级项信息，否则为null */ }},
    "motherboard": null,
    "ram": null,
    "storage": null,
    "psu": null,
    "cooler": null,
    "case": null
  }},
  "total_upgrade_cost": 预计的总升级花费（必须 ≤ {state["remaining_budget"]}），
  "reasoning": "从报告中总结出一句核心的升级理由"
}}

注意：
- 务必从原始升级选项中复制完整的组件信息，确保价格、购买链接等所有字段都正确！
- 严格遵循用户的颜色要求，不得选择颜色不符合用户要求的组件！
"""

    print("--- 正在请求'结构化模型'提取决策并格式化为JSON... ---")
    try:
        # 使用新的、专门用于结构化的LLM实例
        from tools import get_structured_llm
        structured_llm_instance = get_structured_llm().with_structured_output(UpgradeSelection)
        upgrade_decision = structured_llm_instance.invoke([HumanMessage(content=prompt)])
        
        # 应用有效的升级到现有配置
        updated_components = state['locked_components'].copy()
        for component_type, upgrade_info in upgrade_decision.selected_upgrades.items():
            if upgrade_info and isinstance(upgrade_info, dict):
                updated_components[component_type] = upgrade_info
        
        state['locked_components'] = updated_components
        state['final_explanation'] = upgrade_decision.reasoning
        
        # 更新预算状态
        new_total_cost = sum(comp.get('price', 0) for comp in state['locked_components'].values() if comp)
        state['current_spent'] = new_total_cost
        state['remaining_budget'] = state['total_budget'] - new_total_cost
        
        print(f"✅ 优化与格式化成功！新总花费: ¥{new_total_cost:.0f}, 剩余预算: ¥{state['remaining_budget']:.0f}")

    except Exception as e:
        print(f"--- LLM格式化失败: {e}。将保留原始配置。 ---")
        state["error_logs"].append(f"LLM Formatter Error: {e}")

    state["next_step"] = "finish"
    return state

# 🚨 架构修复：移除后置个性化处理函数
# 个性化处理已前移到步骤1.5，通过enhanced_personalization.py实现
# 组件选择现在基于LLM预算分配自然筛选个性化产品，无需额外查询过滤

def build_personalization_filters(state: GraphState) -> dict:
    """构建执行阶段个性化过滤器 - 方案1: 支持组件级别约束"""
    
    print("Building execution stage personalization filters...")
    filters = {}
    
    # 从personalization_data中提取过滤条件
    personalization_data = state.get('personalization_data', {})
    if personalization_data and any(personalization_data.values()):
        print(f"Detected personalization data: {personalization_data}")
        
        # 🔥 方案1修复：检查是否有组件特定约束
        component_preferences = personalization_data.get('component_preferences', {})
        brand_preferences = personalization_data.get('brand_preferences', {})
        
        # 合并component_preferences和brand_preferences
        merged_preferences = {}
        if component_preferences:
            merged_preferences.update(component_preferences)
        
        # 将brand_preferences合并到component_preferences格式中
        if brand_preferences:
            for component, brand_list in brand_preferences.items():
                if component not in merged_preferences:
                    merged_preferences[component] = {}
                # 处理品牌约束（可能是列表或字符串）
                if isinstance(brand_list, list) and brand_list:
                    merged_preferences[component]['brand'] = brand_list[0]
                elif isinstance(brand_list, str):
                    merged_preferences[component]['brand'] = brand_list
        
        if merged_preferences:
            print(f"检测到组件级别个性化约束: {merged_preferences}")
            filters['component_preferences'] = merged_preferences
        else:
            # 向后兼容：使用全局约束
            print("使用传统全局约束模式")
            # 颜色过滤 - 修复：正确提取颜色偏好
            global_color_prefs = personalization_data.get('color_preferences', [])
            if isinstance(global_color_prefs, list) and global_color_prefs:
                filters['color'] = global_color_prefs[0]  # 使用第一个颜色
                print(f"   - 全局颜色约束: {filters['color']}")
            elif isinstance(global_color_prefs, str) and global_color_prefs:
                filters['color'] = global_color_prefs
                print(f"   - 全局颜色约束: {filters['color']}")
            
            # 品牌过滤
            if personalization_data.get('brand_requirements'):
                filters['brand_requirements'] = personalization_data['brand_requirements']
                print(f"   - 全局品牌约束: {filters['brand_requirements']}")
            
            # 风格过滤
            if personalization_data.get('style'):
                filters['style_tags'] = personalization_data['style']
                print(f"   - 全局风格约束: {filters['style_tags']}")
    
    print(f"Final filters: {filters}")
    return filters

def apply_personalization_to_query(query: str, component_type: str, filters: dict) -> str:
    """将个性化过滤器应用到组件查询 - 方案1: 支持组件级别约束"""
    
    if not filters:
        return query
    
    original_query = query
    
    # 🔥 方案1修复: 优先处理组件特定约束
    if filters.get('component_preferences'):
        component_prefs = filters['component_preferences']
        
        # 检查当前组件是否有特定约束
        if component_type in component_prefs:
            comp_constraints = component_prefs[component_type]
            print(f"应用组件特定约束到 {component_type}: {comp_constraints}")
            
            # 应用颜色约束
            if comp_constraints.get('color'):
                color = comp_constraints['color']
                print(f"   Applying component-specific color constraint: {color}")
                
                if component_type in ["case", "motherboard", "gpu", "psu", "cooler"]:
                    # 标准颜色字段
                    query += f" AND n.color IS NOT NULL AND n.color = '{color}'"
                    print(f"   Added component-specific color constraint for {component_type}")
                elif component_type == "ram":
                    # RAM颜色在style_tags字段中
                    query += f" AND n.style_tags IS NOT NULL AND n.style_tags CONTAINS '{color}'"
                    print(f"   Added component-specific style_tags color constraint for RAM")
                elif component_type in ["cpu", "storage"]:
                    # CPU和存储设备没有颜色属性，跳过颜色约束
                    print(f"   Skipping color constraint for {component_type}: no color attribute")
                else:
                    # 其他未明确处理的组件类型
                    print(f"   Warning: Unknown component type {component_type} for color constraint")
            
            # 应用品牌约束
            if comp_constraints.get('brand'):
                brand = comp_constraints['brand']
                print(f"   Applying component-specific brand constraint: {brand}")
                
                if component_type == "gpu":
                    if brand == 'NVIDIA':
                        query += f" AND (n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')"
                        print(f"   Added component-specific NVIDIA brand constraint for GPU")
                    elif brand == 'AMD':
                        query += f" AND n.chip CONTAINS 'RX'"
                        print(f"   Added component-specific AMD brand constraint for GPU")
                elif component_type == "cpu":
                    if brand in ['Intel', 'AMD']:
                        query += f" AND n.brand = '{brand.upper()}'"
                        print(f"   Added component-specific {brand} brand constraint for CPU")
        else:
            print(f"   当前组件 {component_type} 无特定约束，跳过")
            
    else:
        # 向后兼容: 使用全局约束（原有逻辑）
        print("使用传统全局约束应用")
        
        # 🔥 修复1: 统一颜色过滤处理（扩展到所有相关组件）
        if filters.get('color'):
            color = filters['color']
            print(f"   Applying global color constraint: {color}")
            
            if component_type in ["case", "motherboard", "gpu", "psu", "cooler"]:
                # 标准颜色字段
                query += f" AND n.color IS NOT NULL AND n.color = '{color}'"
                print(f"   Added global color constraint for {component_type}")
            elif component_type == "ram":
                # RAM颜色在style_tags字段中
                query += f" AND n.style_tags IS NOT NULL AND n.style_tags CONTAINS '{color}'"
                print(f"   Added global style_tags color constraint for RAM")
            elif component_type in ["cpu", "storage"]:
                # CPU和存储设备没有颜色属性，跳过颜色约束
                print(f"   Skipping color constraint for {component_type}: no color attribute")
            else:
                # 其他未明确处理的组件类型
                print(f"   Warning: Unknown component type {component_type} for color constraint")
        
        # 🔥 修复2: GPU品牌过滤修复
        if component_type == "gpu" and filters.get('brand_requirements'):
            gpu_brand = filters['brand_requirements'].get('gpu')
            if gpu_brand:
                print(f"   Applying global GPU brand constraint: {gpu_brand}")
                if gpu_brand == 'NVIDIA':
                    query += f" AND (n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')"
                    print(f"   Added global NVIDIA brand constraint for GPU")
                elif gpu_brand == 'AMD':
                    query += f" AND n.chip CONTAINS 'RX'"
                    print(f"   Added global AMD brand constraint for GPU")
        
        # 🔥 修复3: CPU品牌过滤
        if component_type == "cpu" and filters.get('brand_requirements'):
            cpu_brand = filters['brand_requirements'].get('cpu')
            if cpu_brand and cpu_brand in ['Intel', 'AMD']:
                query += f" AND n.brand = '{cpu_brand.upper()}'"
                print(f"   Added global {cpu_brand} brand constraint for CPU")
    
    # 日志输出
    if query != original_query:
        print(f"   Query updated: personalization constraints added")
    else:
        print(f"   Query not updated: no matching constraint conditions")
    
    return query

def smart_constraint_conflict_detection(state: GraphState) -> List[dict]:
    """使用思考模型检测约束冲突"""
    import json
    
    # 构建分析提示
    conflict_analysis_prompt = f"""
请分析以下配置需求中的潜在冲突：

预算信息：
- 总预算: ¥{state.get('budget', 0):,}
- 剩余预算: ¥{state.get('remaining_budget', 0):,}

个性化需求：
{json.dumps(state.get('personalization_requirements', {}), ensure_ascii=False, indent=2)}

已锁定组件：
{json.dumps({k: v.get('brand', 'N/A') + ' ' + str(v.get('price', 0)) for k, v in state.get('locked_components', {}).items()}, ensure_ascii=False, indent=2)}

分析是否存在：
1. 预算与品质需求冲突
2. 兼容性与偏好冲突  
3. 功能需求与预算限制冲突

输出冲突分析JSON格式：
{{
    "conflicts": [
        {{
            "type": "budget_preference",
            "severity": "high",
            "description": "白色机箱需求与低预算冲突",
            "suggestion": "考虑黑色机箱或增加预算200元",
            "affected_components": ["case"]
        }}
    ],
    "risk_score": 0.7,
    "analysis": "简要分析摘要"
}}
"""
    
    try:
        # 调用思考模型
        from tools import get_thinking_llm
        from langchain_core.messages import SystemMessage, HumanMessage
        
        llm_instance = get_thinking_llm()
        response = llm_instance.invoke([
            SystemMessage(content="你是专业的电脑配置冲突分析师，擅长发现预算、兼容性和个性化需求之间的矛盾。"),
            HumanMessage(content=conflict_analysis_prompt)
        ])
        
        # 提取JSON结果
        import re
        json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
        if json_match:
            conflict_result = json.loads(json_match.group(0))
            conflicts = conflict_result.get('conflicts', [])
            
            if conflicts:
                print(f"⚠️ 检测到{len(conflicts)}个潜在冲突")
                for conflict in conflicts:
                    print(f"   {conflict.get('type', 'Unknown')}: {conflict.get('description', 'N/A')}")
            
            return conflicts
        
    except Exception as e:
        print(f"⚠️ 智能冲突检测失败: {str(e)}")
    
    return []

def smart_downgrade_strategy(state: GraphState, component_type: str) -> dict:
    """基于思考模型的智能降级策略"""
    
    downgrade_prompt = f"""
当前{component_type}选择失败，需要设计降级策略。

原始需求: 
{json.dumps(state.get('personalization_requirements', {}), ensure_ascii=False, indent=2)}

预算约束: 
{json.dumps(state.get('component_budgets', {}).get(component_type, {}), ensure_ascii=False, indent=2)}

当前已选择组件：
{json.dumps({k: f"{v.get('brand', 'N/A')} ¥{v.get('price', 0)}" for k, v in state.get('locked_components', {}).items()}, ensure_ascii=False, indent=2)}

请设计智能降级方案，输出JSON格式：
{{
    "relaxation_steps": [
        {{
            "step": 1,
            "action": "放宽颜色限制",
            "reason": "白色{component_type}选择有限且价格偏高",
            "expected_success_rate": 0.8
        }}
    ],
    "user_explanation": "为了在预算内找到合适的{component_type}，我们需要适当调整颜色偏好...",
    "satisfaction_impact": 0.15,
    "fallback_plan": "如果仍无结果，将完全移除个性化限制"
}}
"""
    
    try:
        from tools import get_thinking_llm
        from langchain_core.messages import SystemMessage, HumanMessage
        
        llm_instance = get_thinking_llm()
        response = llm_instance.invoke([
            SystemMessage(content=f"你是专业的电脑配置优化师，擅长在约束条件下找到最佳妥协方案。"),
            HumanMessage(content=downgrade_prompt)
        ])
        
        # 提取JSON结果
        import re
        json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
        if json_match:
            downgrade_result = json.loads(json_match.group(0))
            
            print(f"🔄 智能降级策略生成完成")
            user_explanation = downgrade_result.get('user_explanation', '')
            if user_explanation:
                print(f"💬 用户解释: {user_explanation[:100]}...")
            
            return downgrade_result
    
    except Exception as e:
        print(f"⚠️ 智能降级策略生成失败: {str(e)}")
    
    # 回退到简单策略
    return {
        "relaxation_steps": [
            {
                "step": 1,
                "action": f"放宽{component_type}个性化限制",
                "reason": "智能分析失败，使用通用降级策略",
                "expected_success_rate": 0.6
            }
        ],
        "user_explanation": f"为了在预算内找到合适的{component_type}，我们适当调整了个性化要求。",
        "satisfaction_impact": 0.2,
        "fallback_plan": "移除所有个性化限制",
        "fallback_used": True
    }

def evaluate_conditional_requirements(state: GraphState, component_type: str) -> dict:
    """评估条件需求是否满足"""
    conditions = state.get('personalization_requirements', {}).get('conditions', [])
    if not conditions:
        return {}
    
    evaluated_conditions = {}
    remaining_budget = state.get('remaining_budget', 0)
    
    for i, condition in enumerate(conditions):
        condition_text = condition.get('condition', '')
        requirement = condition.get('requirement', '')
        
        # 使用思考模型评估条件
        evaluation_prompt = f"""
当前配置状态：
- 剩余预算: ¥{remaining_budget:,}
- 当前组件: {component_type}
- 条件: {condition_text}
- 需求: {requirement}

请判断这个条件是否满足，输出JSON:
{{
    "condition_met": true,
    "confidence": 0.8,
    "reason": "剩余预算¥{remaining_budget}足够支持RGB灯效需求"
}}
"""
        
        try:
            from tools import get_thinking_llm
            from langchain_core.messages import SystemMessage, HumanMessage
            
            llm_instance = get_thinking_llm()
            response = llm_instance.invoke([
                SystemMessage(content="你是预算评估专家，根据当前预算状态判断条件需求是否可行。"),
                HumanMessage(content=evaluation_prompt)
            ])
            
            # 提取评估结果
            import re
            json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
            if json_match:
                evaluation = json.loads(json_match.group(0))
                evaluated_conditions[f"condition_{i}"] = evaluation
                
                status = "✅ 满足" if evaluation.get('condition_met') else "❌ 不满足"
                print(f"{status} 条件需求: {condition_text} -> {requirement}")
        
        except Exception as e:
            print(f"⚠️ 条件评估失败: {str(e)}")
            evaluated_conditions[f"condition_{i}"] = {
                "condition_met": False,
                "confidence": 0.0,
                "reason": f"评估失败: {str(e)}"
            }
    
    return evaluated_conditions