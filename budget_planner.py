"""
AI预算规划引擎：根据用户需求智能分配硬件预算 (v2.0)
支持Redis缓存的市场快照功能
"""
from typing import Dict, List
from cache_manager import cache_manager

def get_budget_allocation_matrix() -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    核心预算分配矩阵 (v2.0)
    - ideal: 理想的预算占比
    - min: 建议的最低占比，用于保证基本品质
    - max: 建议的最高占比，用于防止某一组件占用过多预算
    """
    return {
        "gaming": {  # 游戏型
            "gpu":         {"ideal": 0.40, "min": 0.35, "max": 0.50},
            "cpu":         {"ideal": 0.20, "min": 0.15, "max": 0.25},
            "motherboard": {"ideal": 0.12, "min": 0.08, "max": 0.15},
            "ram":         {"ideal": 0.08, "min": 0.06, "max": 0.12},
            "storage":     {"ideal": 0.07, "min": 0.05, "max": 0.10},
            "psu":         {"ideal": 0.06, "min": 0.04, "max": 0.08},
            "cooler":      {"ideal": 0.04, "min": 0.02, "max": 0.06},
            "case":        {"ideal": 0.03, "min": 0.02, "max": 0.05}
        },
        "production": {  # 生产力型
            "gpu":         {"ideal": 0.30, "min": 0.25, "max": 0.40},
            "cpu":         {"ideal": 0.28, "min": 0.22, "max": 0.35},
            "motherboard": {"ideal": 0.12, "min": 0.09, "max": 0.16},
            "ram":         {"ideal": 0.15, "min": 0.12, "max": 0.20},
            "storage":     {"ideal": 0.08, "min": 0.06, "max": 0.12},
            "psu":         {"ideal": 0.04, "min": 0.03, "max": 0.06},
            "cooler":      {"ideal": 0.02, "min": 0.01, "max": 0.04},
            "case":        {"ideal": 0.01, "min": 0.01, "max": 0.03}
        },
        "ai": {  # AI/机器学习/深度学习专用
            "gpu":         {"ideal": 0.50, "min": 0.45, "max": 0.60},
            "cpu":         {"ideal": 0.15, "min": 0.12, "max": 0.20},
            "motherboard": {"ideal": 0.10, "min": 0.08, "max": 0.15},
            "ram":         {"ideal": 0.15, "min": 0.12, "max": 0.20},
            "storage":     {"ideal": 0.04, "min": 0.03, "max": 0.08},
            "psu":         {"ideal": 0.03, "min": 0.02, "max": 0.05},
            "cooler":      {"ideal": 0.02, "min": 0.01, "max": 0.04},
            "case":        {"ideal": 0.01, "min": 0.01, "max": 0.03}
        },
        "general": {  # 通用办公/家用
            "gpu":         {"ideal": 0.15, "min": 0.10, "max": 0.25},
            "cpu":         {"ideal": 0.25, "min": 0.20, "max": 0.30},
            "motherboard": {"ideal": 0.15, "min": 0.10, "max": 0.18},
            "ram":         {"ideal": 0.12, "min": 0.08, "max": 0.15},
            "storage":     {"ideal": 0.15, "min": 0.10, "max": 0.20},
            "psu":         {"ideal": 0.08, "min": 0.05, "max": 0.10},
            "cooler":      {"ideal": 0.05, "min": 0.03, "max": 0.07},
            "case":        {"ideal": 0.05, "min": 0.03, "max": 0.07}
        },
        "server": {  # 服务器/NAS
            "gpu":         {"ideal": 0.00, "min": 0.00, "max": 0.00},
            "cpu":         {"ideal": 0.30, "min": 0.25, "max": 0.35},
            "motherboard": {"ideal": 0.15, "min": 0.12, "max": 0.20},
            "ram":         {"ideal": 0.15, "min": 0.12, "max": 0.20},
            "storage":     {"ideal": 0.25, "min": 0.20, "max": 0.35},
            "psu":         {"ideal": 0.08, "min": 0.06, "max": 0.10},
            "cooler":      {"ideal": 0.03, "min": 0.02, "max": 0.05},
            "case":        {"ideal": 0.04, "min": 0.03, "max": 0.06}
        }
    }


def analyze_user_request(user_request: str) -> dict:
    """
    分析用户请求，提取核心信息
    返回：{
        'total_budget': int,
        'use_case': str,
        'constraints': list
    }
    """
    # 提取预算金额
    import re
    budget_patterns = [
        r'(\d+)万',
        r'(\d+)千',
        r'(\d+)元',
        r'预算.*?(\d+)',
        r'花.*?(\d+)'
    ]
    
    total_budget = 10000  # 默认预算
    for pattern in budget_patterns:
        match = re.search(pattern, user_request)
        if match:
            amount = int(match.group(1))
            if '万' in pattern:
                total_budget = amount * 10000
            elif '千' in pattern:
                total_budget = amount * 1000
            else:
                total_budget = amount
            break
    
    # 分析核心用途 - 优先检查英文purpose标识（来自LLM分类）
    use_case = "general"  # 默认用途
    if 'gaming' in user_request.lower():
        use_case = "gaming"
    elif 'production' in user_request.lower():
        use_case = "production"  
    elif 'ai' in user_request.lower():
        use_case = "ai"
    elif 'server' in user_request.lower():
        use_case = "server"
    elif any(keyword in user_request for keyword in ['AI', 'ai', '人工智能', '机器学习', '深度学习', '神经网络', 'TensorFlow', 'PyTorch', 'CUDA', '训练模型', '跑AI']):
        use_case = "ai"
    elif any(keyword in user_request for keyword in ['游戏', '玩', '赛博朋克', '吃鸡', '原神', 'LOL']):
        use_case = "gaming"
    elif any(keyword in user_request for keyword in ['视频', '剪辑', '渲染', '设计', '工作', '开发']):
        use_case = "production"
    elif any(keyword in user_request for keyword in ['服务器', 'NAS', '存储', '下载']):
        use_case = "server"
    
    # 分析约束条件
    constraints = []
    if any(keyword in user_request for keyword in ['不需要显卡', '不要显卡', '核显']):
        constraints.append('no_gpu')
    
    return {
        'total_budget': total_budget,
        'use_case': use_case,
        'constraints': constraints
    }


def calculate_component_budgets(total_budget: int, use_case: str, constraints: list = None, required_components: list = None) -> dict:
    """
    根据用途、约束和必需组件列表计算各组件预算。
    如果提供了必需组件列表，则被移除组件的预算将按比例分配给剩余组件。
    """
    if constraints is None:
        constraints = []

    matrix = get_budget_allocation_matrix()
    base_allocation = matrix[use_case].copy()

    # 如果提供了必需组件列表（即使是空列表），则以此为准。
    # 如果为 None，则使用完整的默认组件列表。
    if required_components is not None:
        active_components = required_components
    else:
        active_components = list(base_allocation.keys())

    # 1. 筛选出最终需要的组件及其原始比例
    final_allocation = {comp: base_allocation[comp] for comp in active_components if comp in base_allocation}

    # 2. 计算被移除组件的总理想预算比例
    removed_ideal_proportion = sum(base_allocation[comp]['ideal'] for comp in base_allocation if comp not in final_allocation)

    # 3. 如果有被移除的组件且有剩余组件来分配预算
    if removed_ideal_proportion > 0 and len(final_allocation) > 0:
        # 计算剩余组件的理想比例总和
        current_total_ideal = sum(alloc['ideal'] for alloc in final_allocation.values())
        if current_total_ideal > 0:
            # 4. 将移除的比例按剩余组件的理想比例进行加权分配
            for comp in final_allocation:
                # 计算该组件在剩余组件中的权重
                weight = final_allocation[comp]['ideal'] / current_total_ideal
                # 分配额外的比例
                bonus = removed_ideal_proportion * weight
                final_allocation[comp]['ideal'] += bonus
                # 同步调整min和max
                final_allocation[comp]['min'] += bonus
                final_allocation[comp]['max'] += bonus

    # 处理硬编码的约束条件（例如 'no_gpu'）
    if 'no_gpu' in constraints and 'gpu' in final_allocation:
        # 此处逻辑简化，因为上游已经通过 required_components 处理了
        # 如果需要更复杂的重新分配逻辑，可在此处添加
        pass

    # 计算最终的具体金额
    component_budgets = {}
    for component, alloc in final_allocation.items():
        component_budgets[component] = {
            "ideal": int(total_budget * alloc['ideal']),
            "min": int(total_budget * alloc['min']),
            "max": int(total_budget * alloc['max'])
        }

    # 动态散热器预算调整
    cpu_budget_ideal = component_budgets.get('cpu', {}).get('ideal', 0)
    if cpu_budget_ideal > 1500 and 'cooler' in component_budgets:
        cooler_boost = cpu_budget_ideal * 0.1
        
        # 从预算最充足的组件（主板或内存）借调预算
        if component_budgets.get('motherboard', {}).get('ideal', 0) > cooler_boost * 0.5 and \
           component_budgets.get('ram', {}).get('ideal', 0) > cooler_boost * 0.5:
            
            for key in ['ideal', 'min', 'max']:
                component_budgets['cooler'][key] += cooler_boost
                component_budgets['motherboard'][key] -= cooler_boost * 0.5
                component_budgets['ram'][key] -= cooler_boost * 0.5
            
            print(f"--- Dynamic Cooler Budget: CPU budget is high, boosting cooler budget by ¥{cooler_boost:.0f} ---")

    return component_budgets


def get_component_budget_range(budget: int, tolerance: float = 0.3) -> tuple:
    """
    获取组件预算范围，允许一定的浮动 (v1兼容, v2中被新的预算结构替代)
    """
    min_budget = int(budget * (1 - tolerance))
    max_budget = int(budget * (1 + tolerance))
    return min_budget, max_budget


def reallocate_budget_after_purchase(component_budgets: dict, selected_component: str, 
                                   actual_price: float, remaining_components: list) -> dict:
    """
    全局预算动态调控 V2 (更稳健的逻辑)：
    - 当产生盈余时，只增加全局剩余预算，不干扰后续计划。
    - 当产生赤字时，才从后续组件预算中按比例扣除。
    """
    if not remaining_components:
        return component_budgets
    
    planned_budget = component_budgets[selected_component]['ideal']
    budget_difference = planned_budget - actual_price
    
    # 只在超支（赤字）的情况下，才从后续组件预算中扣除
    if budget_difference < 0:
        deficit = abs(budget_difference)
        print(f"--- 预算超支 ¥{deficit:.0f}，正在从剩余组件中动态调控... ---")
        
        remaining_total_ideal_budget = sum(component_budgets[comp]['ideal'] for comp in remaining_components)
        
        if remaining_total_ideal_budget > 0:
            updated_budgets = component_budgets.copy()
            for component in remaining_components:
                proportion = component_budgets[component]['ideal'] / remaining_total_ideal_budget
                adjustment = deficit * proportion
                
                for key in ['ideal', 'min', 'max']:
                    updated_budgets[component][key] -= adjustment
                    # 确保预算不为负数
                    updated_budgets[component][key] = max(50, updated_budgets[component][key])
            
            return updated_budgets
    else:
        # 如果有盈余，则不进行再分配，让全局预算自然增加
        print(f"--- 预算产生盈余 ¥{budget_difference:.0f}，将增加全局可用预算，不干扰后续计划。 ---")

    return component_budgets


def calculate_budget_pressure(current_spent: float, total_budget: float, 
                            remaining_components: int) -> str:
    """
    计算预算压力，决定选择策略
    """
    if total_budget == 0:
        return "normal"
        
    spent_ratio = current_spent / total_budget
    
    # 假设总共8个组件来估算剩余组件比例
    # 注意：如果组件总数可变，此处的 '8' 可能需要动态调整
    total_component_count = 8 
    remaining_ratio = remaining_components / total_component_count
    
    # 如果已花费超过70%预算，但还有超过30%组件未选择，启用节约模式
    if spent_ratio > 0.7 and remaining_ratio > 0.3:
        return "economy"  # 节约模式
    elif spent_ratio > 0.9:
        return "strict_economy"  # 严格节约模式
    else:
        return "normal"  # 正常模式


def generate_budget_plan_summary(user_request: str, component_budgets: dict) -> str:
    """
    生成预算规划摘要
    """
    analysis = analyze_user_request(user_request)
    total_budget = analysis['total_budget']
    use_case = analysis['use_case']
    
    use_case_names = {
        'gaming': '游戏型',
        'production': '生产力型',
        'ai': 'AI/机器学习专用', 
        'general': '通用办公/家用',
        'server': '服务器/NAS'
    }
    
    summary = f"""
=== AI预算规划方案 ===
总预算: ¥{total_budget:,}
配置类型: {use_case_names.get(use_case, '通用型')}

各组件理想预算分配:
"""
    
    component_names = {
        'gpu': '显卡',
        'cpu': '处理器', 
        'motherboard': '主板',
        'ram': '内存',
        'storage': '存储',
        'psu': '电源',
        'cooler': '散热器',
        'case': '机箱'
    }
    
    # 按预算从高到低排序
    sorted_components = sorted(component_budgets.items(), key=lambda item: item[1]['ideal'], reverse=True)
    
    for component, budget_info in sorted_components:
        budget = budget_info['ideal']
        if budget > 0:
            percentage = (budget / total_budget) * 100
            summary += f"• {component_names.get(component, component)}: ¥{int(budget):,} ({percentage:.1f}%)\n"
    
    return summary


def get_database_snapshot(required_components: list) -> dict:
    """
    对数据库进行全面快照，获取各组件的价格分布和关键性能特性。
    增强版：支持详细的组件分类（AMD/Intel CPU、NVIDIA/AMD GPU等）
    支持Redis缓存，TTL 30分钟
    """
    from tools import execute_query
    
    # 尝试从缓存获取快照
    cached_snapshot = cache_manager.get_market_snapshot(required_components, "database_snapshot")
    if cached_snapshot is not None:
        return cached_snapshot
    
    print("=== 正在生成数据库实时快照... ===")
    
    snapshot = {}
    component_mapping = {
        "cpu": "CPU", "gpu": "GPU", "motherboard": "Motherboard", 
        "ram": "Ram", "storage": "Storage", "psu": "PowerSupply", 
        "cooler": "Cooler", "case": "Case"
    }
    
    for component in required_components:
        if component not in component_mapping:
            continue
            
        label = component_mapping[component]
        component_data = {}
        
        try:
            # 1. 整体价格分布统计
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
            price_result = execute_query(price_query, {})[0]
            component_data["price_dist"] = price_result
            
            # 2. 详细分类统计
            if label == "GPU":
                # GPU按品牌分类：NVIDIA vs AMD
                # 根据chip字段区分：RTX/GTX是NVIDIA，RX是AMD
                nvidia_query = f"""
                MATCH (n:GPU) 
                WHERE (n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')
                RETURN 
                    min(n.price) AS min, max(n.price) AS max, 
                    percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                amd_query = f"""
                MATCH (n:GPU) 
                WHERE (n.chip CONTAINS 'RX')
                RETURN 
                    min(n.price) AS min, max(n.price) AS max, 
                    percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                
                nvidia_result = execute_query(nvidia_query, {})
                amd_result = execute_query(amd_query, {})
                
                component_data["brands"] = {}
                if nvidia_result and nvidia_result[0]['count'] > 0:
                    component_data["brands"]["NVIDIA"] = nvidia_result[0]
                if amd_result and amd_result[0]['count'] > 0:
                    component_data["brands"]["AMD"] = amd_result[0]
                
                # 显存容量分布
                vram_query = "MATCH (n:GPU) WHERE n.vram_size_gb IS NOT NULL RETURN DISTINCT n.vram_size_gb AS feature ORDER BY feature"
                vram_result = execute_query(vram_query, {})
                component_data['features'] = {'显存容量': sorted([res['feature'] for res in vram_result if res['feature']])}
            
            elif label == "CPU":
                # CPU按品牌分类：Intel vs AMD
                intel_query = f"""
                MATCH (n:CPU) 
                WHERE n.brand = 'INTEL'
                RETURN 
                    min(n.price) AS min, max(n.price) AS max, 
                    percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                amd_query = f"""
                MATCH (n:CPU) 
                WHERE n.brand = 'AMD'
                RETURN 
                    min(n.price) AS min, max(n.price) AS max, 
                    percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                
                intel_result = execute_query(intel_query, {})
                amd_result = execute_query(amd_query, {})
                
                component_data["brands"] = {}
                if intel_result and intel_result[0]['count'] > 0:
                    component_data["brands"]["Intel"] = intel_result[0]
                if amd_result and amd_result[0]['count'] > 0:
                    component_data["brands"]["AMD"] = amd_result[0]
                
                # 核心数分布
                core_query = "MATCH (n:CPU) WHERE n.core_count IS NOT NULL RETURN DISTINCT n.core_count AS feature ORDER BY feature"
                core_result = execute_query(core_query, {})
                component_data['features'] = {'核心数': sorted([res['feature'] for res in core_result if res['feature']])}

            elif label == "Motherboard":
                # 主板按芯片组分类：Intel vs AMD
                intel_query = f"""
                MATCH (n:Motherboard) 
                WHERE (n.socket CONTAINS 'LGA' OR n.chipset CONTAINS 'Intel' OR n.chipset CONTAINS 'Z' OR n.chipset CONTAINS 'B' OR n.chipset CONTAINS 'H')
                RETURN 
                    min(n.price) AS min, max(n.price) AS max, 
                    percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                amd_query = f"""
                MATCH (n:Motherboard) 
                WHERE (n.socket = 'AM4' OR n.socket = 'AM5' OR n.chipset CONTAINS 'AMD' OR n.chipset CONTAINS 'X' OR n.chipset CONTAINS 'A' OR n.chipset CONTAINS 'B')
                RETURN 
                    min(n.price) AS min, max(n.price) AS max, 
                    percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                
                intel_result = execute_query(intel_query, {})
                amd_result = execute_query(amd_query, {})
                
                component_data["platforms"] = {}
                if intel_result and intel_result[0]['count'] > 0:
                    component_data["platforms"]["Intel"] = intel_result[0]
                if amd_result and amd_result[0]['count'] > 0:
                    component_data["platforms"]["AMD"] = amd_result[0]
                
                # 按内存类型分类
                ddr4_query = f"""
                MATCH (n:Motherboard) WHERE n.ram_type_supported = 'DDR4'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                ddr5_query = f"""
                MATCH (n:Motherboard) WHERE n.ram_type_supported = 'DDR5'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                
                ddr4_result = execute_query(ddr4_query, {})
                ddr5_result = execute_query(ddr5_query, {})
                
                component_data["memory_types"] = {}
                if ddr4_result and ddr4_result[0]['count'] > 0:
                    component_data["memory_types"]["DDR4"] = ddr4_result[0]
                if ddr5_result and ddr5_result[0]['count'] > 0:
                    component_data["memory_types"]["DDR5"] = ddr5_result[0]

            elif label == "Ram":
                # 内存按类型分类
                ddr4_query = f"""
                MATCH (n:Ram) WHERE n.ram_type = 'DDR4'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                ddr5_query = f"""
                MATCH (n:Ram) WHERE n.ram_type = 'DDR5'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                
                ddr4_result = execute_query(ddr4_query, {})
                ddr5_result = execute_query(ddr5_query, {})
                
                component_data["types"] = {}
                if ddr4_result and ddr4_result[0]['count'] > 0:
                    component_data["types"]["DDR4"] = ddr4_result[0]
                if ddr5_result and ddr5_result[0]['count'] > 0:
                    component_data["types"]["DDR5"] = ddr5_result[0]
                
                # 容量分布
                cap_query = "MATCH (n:Ram) WHERE n.capacity_gb IS NOT NULL RETURN DISTINCT n.capacity_gb AS feature ORDER BY feature"
                cap_result = execute_query(cap_query, {})
                component_data['features'] = {'容量(GB)': sorted([res['feature'] for res in cap_result if res['feature']])}

            elif label == "Storage":
                # 存储按接口分类
                pcie4_query = f"""
                MATCH (n:Storage) WHERE n.interface = 'PCIe 4.0'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                pcie3_query = f"""
                MATCH (n:Storage) WHERE n.interface = 'PCIe 3.0'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                sata_query = f"""
                MATCH (n:Storage) WHERE n.interface = 'SATA'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                
                pcie4_result = execute_query(pcie4_query, {})
                pcie3_result = execute_query(pcie3_query, {})
                sata_result = execute_query(sata_query, {})
                
                component_data["interfaces"] = {}
                if pcie4_result and pcie4_result[0]['count'] > 0:
                    component_data["interfaces"]["PCIe4.0"] = pcie4_result[0]
                if pcie3_result and pcie3_result[0]['count'] > 0:
                    component_data["interfaces"]["PCIe3.0"] = pcie3_result[0]
                if sata_result and sata_result[0]['count'] > 0:
                    component_data["interfaces"]["SATA"] = sata_result[0]
                
                # 容量分布
                cap_query = "MATCH (n:Storage) WHERE n.capacity_gb IS NOT NULL RETURN DISTINCT n.capacity_gb AS feature ORDER BY feature"
                cap_result = execute_query(cap_query, {})
                component_data['features'] = {'容量(GB)': sorted([res['feature'] for res in cap_result if res['feature']])}

            elif label == "PowerSupply":
                # 电源按功率分类
                power_ranges = [
                    ("550W以下", "toInteger(replace(toString(n.wattage), 'W', '')) < 550"),
                    ("550-750W", "toInteger(replace(toString(n.wattage), 'W', '')) >= 550 AND toInteger(replace(toString(n.wattage), 'W', '')) <= 750"),
                    ("750W以上", "toInteger(replace(toString(n.wattage), 'W', '')) > 750")
                ]
                
                component_data["power_ranges"] = {}
                for range_name, condition in power_ranges:
                    range_query = f"""
                    MATCH (n:PowerSupply) WHERE n.wattage IS NOT NULL AND {condition}
                    RETURN min(n.price) AS min, max(n.price) AS max, 
                           percentileCont(n.price, 0.5) AS median, count(n) AS count
                    """
                    range_result = execute_query(range_query, {})
                    if range_result and range_result[0]['count'] > 0:
                        component_data["power_ranges"][range_name] = range_result[0]
                
                # 功率分布
                power_query = "MATCH (n:PowerSupply) WHERE n.wattage IS NOT NULL RETURN DISTINCT toInteger(replace(toString(n.wattage), 'W', '')) AS feature ORDER BY feature"
                power_result = execute_query(power_query, {})
                component_data['features'] = {'功率(W)': sorted([res['feature'] for res in power_result if res['feature']])}

            elif label == "Cooler":
                # 散热器按类型分类：风冷 vs 水冷
                air_query = f"""
                MATCH (n:Cooler) WHERE n.type <> 'AIO' OR n.type IS NULL
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                aio_query = f"""
                MATCH (n:Cooler) WHERE n.type = 'AIO'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                
                air_result = execute_query(air_query, {})
                aio_result = execute_query(aio_query, {})
                
                component_data["types"] = {}
                if air_result and air_result[0]['count'] > 0:
                    component_data["types"]["风冷"] = air_result[0]
                if aio_result and aio_result[0]['count'] > 0:
                    component_data["types"]["水冷AIO"] = aio_result[0]

            elif label == "Case":
                # 机箱按版型分类
                atx_query = f"""
                MATCH (n:Case) WHERE n.supported_form_factors = 'ATX'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                matx_query = f"""
                MATCH (n:Case) WHERE n.supported_form_factors = 'MATX'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                itx_query = f"""
                MATCH (n:Case) WHERE n.supported_form_factors = 'ITX'
                RETURN min(n.price) AS min, max(n.price) AS max, 
                       percentileCont(n.price, 0.5) AS median, count(n) AS count
                """
                
                atx_result = execute_query(atx_query, {})
                matx_result = execute_query(matx_query, {})
                itx_result = execute_query(itx_query, {})
                
                component_data["form_factors"] = {}
                if atx_result and atx_result[0]['count'] > 0:
                    component_data["form_factors"]["ATX"] = atx_result[0]
                if matx_result and matx_result[0]['count'] > 0:
                    component_data["form_factors"]["MATX"] = matx_result[0]
                if itx_result and itx_result[0]['count'] > 0:
                    component_data["form_factors"]["ITX"] = itx_result[0]

            snapshot[component] = component_data
            print(f"  -> {component} 详细快照生成成功: 价格{price_result['min']:.0f}-{price_result['max']:.0f}, 中位价{price_result['median']:.0f}")

        except Exception as e:
            print(f"  -> 生成 {component} 快照失败: {e}")
    
    # 缓存生成的快照
    if snapshot:
        cache_manager.cache_market_snapshot(required_components, snapshot, "database_snapshot")
            
    return snapshot


def get_platform_entry_costs() -> dict:
    """
    获取DDR4和DDR5平台的入门成本（CPU + 主板最低价格）
    用于支持预算驱动的强制平台选择逻辑
    """
    from tools import execute_query
    
    platform_costs = {}
    
    try:
        # 查询DDR4平台最低成本
        print("🔍 正在查询DDR4平台入门成本...")
        
        # DDR4 CPU最低价
        ddr4_cpu_query = """
            MATCH (cpu:CPU), (mb:Motherboard)
            WHERE mb.ram_type_supported = 'DDR4' 
            AND cpu.socket = mb.socket
            RETURN min(cpu.price) as min_cpu_price
        """
        cpu_result = execute_query(ddr4_cpu_query, {})
        
        # DDR4 主板最低价
        ddr4_mb_query = """
            MATCH (mb:Motherboard)
            WHERE mb.ram_type_supported = 'DDR4'
            RETURN min(mb.price) as min_mb_price
        """
        mb_result = execute_query(ddr4_mb_query, {})
        
        if cpu_result and mb_result and cpu_result[0]['min_cpu_price'] and mb_result[0]['min_mb_price']:
            ddr4_cost = cpu_result[0]['min_cpu_price'] + mb_result[0]['min_mb_price']
            platform_costs['DDR4'] = ddr4_cost
            print(f"📊 DDR4平台最低成本: ¥{ddr4_cost:.0f} (CPU: ¥{cpu_result[0]['min_cpu_price']:.0f} + 主板: ¥{mb_result[0]['min_mb_price']:.0f})")
        
        # 查询DDR5平台最低成本
        print("🔍 正在查询DDR5平台入门成本...")
        
        # DDR5 CPU最低价（支持DDR5的CPU）
        ddr5_cpu_query = """
            MATCH (cpu:CPU), (mb:Motherboard)
            WHERE mb.ram_type_supported = 'DDR5' 
            AND cpu.socket = mb.socket
            RETURN min(cpu.price) as min_cpu_price
        """
        cpu_result = execute_query(ddr5_cpu_query, {})
        
        # DDR5 主板最低价
        ddr5_mb_query = """
            MATCH (mb:Motherboard)
            WHERE mb.ram_type_supported = 'DDR5'
            RETURN min(mb.price) as min_mb_price
        """
        mb_result = execute_query(ddr5_mb_query, {})
        
        if cpu_result and mb_result and cpu_result[0]['min_cpu_price'] and mb_result[0]['min_mb_price']:
            ddr5_cost = cpu_result[0]['min_cpu_price'] + mb_result[0]['min_mb_price']
            platform_costs['DDR5'] = ddr5_cost
            print(f"📊 DDR5平台最低成本: ¥{ddr5_cost:.0f} (CPU: ¥{cpu_result[0]['min_cpu_price']:.0f} + 主板: ¥{mb_result[0]['min_mb_price']:.0f})")
            
    except Exception as e:
        print(f"❌ 平台成本查询失败: {e}")
        # 使用fallback估算值
        platform_costs = {
            'DDR4': 1000,  # 估算值
            'DDR5': 1800   # 估算值
        }
        print("🔄 使用fallback估算值")
    
    return platform_costs


def get_personalized_market_snapshot(required_components: list, personalization_data: dict) -> dict:
    """
    获取个性化市场价格快照，支持颜色和品牌过滤
    
    Args:
        required_components: 需要的组件列表
        personalization_data: 个性化需求数据
    
    Returns:
        包含基础价格和个性化价格的市场快照
    """
    from tools import execute_query
    
    snapshot = {}
    component_mapping = {
        "cpu": "CPU", "gpu": "GPU", "motherboard": "Motherboard", 
        "ram": "Ram", "storage": "Storage", "psu": "PowerSupply", 
        "cooler": "Cooler", "case": "Case"
    }
    
    print("=== 正在生成个性化市场快照... ===")
    
    for component in required_components:
        if component not in component_mapping:
            continue
            
        label = component_mapping[component]
        component_data = {}
        
        try:
            # 1. 基础价格分布（无个性化过滤）
            base_query = f"""
            MATCH (n:{label})
            RETURN 
                min(n.price) AS min,
                max(n.price) AS max,
                percentileCont(n.price, 0.5) AS median,
                count(n) AS count
            """
            base_result = execute_query(base_query, {})[0]
            component_data["base_prices"] = base_result
            
            # 2. 个性化价格分布
            personalized_query = build_personalized_price_query(label, personalization_data)
            if personalized_query:
                try:
                    personalized_result = execute_query(personalized_query, {})
                    if personalized_result and len(personalized_result) > 0:
                        component_data["personalized_prices"] = personalized_result[0]
                        
                        # 3. 计算溢价率
                        base_median = base_result['median'] or 0
                        personalized_median = personalized_result[0].get('median', base_median) or base_median
                        
                        if base_median > 0:
                            premium_rate = (personalized_median - base_median) / base_median
                            component_data["premium_rate"] = premium_rate
                            
                            if premium_rate > 0.1:  # 溢价超过10%
                                print(f"🎨 {component} 个性化溢价: +{premium_rate:.1%} (¥{personalized_median - base_median:.0f})")
                        else:
                            component_data["premium_rate"] = 0.0
                    else:
                        # 个性化查询无结果，使用基础价格
                        print(f"ℹ️ {component} 无符合个性化需求的选项，使用基础价格")
                        component_data["personalized_prices"] = base_result
                        component_data["premium_rate"] = 0.0
                except Exception as query_error:
                    print(f"⚠️ {component} 个性化查询执行失败: {query_error}")
                    # 个性化查询失败，使用基础价格
                    component_data["personalized_prices"] = base_result
                    component_data["premium_rate"] = 0.0
            else:
                # 无个性化需求，使用基础价格
                component_data["personalized_prices"] = base_result
                component_data["premium_rate"] = 0.0
            
        except Exception as e:
            print(f"⚠️ 获取{component}价格快照失败: {e}")
            # 使用安全的默认值
            component_data = {
                "base_prices": {"min": 100, "max": 5000, "median": 1000, "count": 1},
                "personalized_prices": {"min": 100, "max": 5000, "median": 1000, "count": 1},
                "premium_rate": 0.0
            }
        
        snapshot[component] = component_data
    
    print("=== 个性化市场快照生成完成 ===")
    return snapshot

def build_personalized_price_query(label: str, personalization_data: dict) -> str:
    """构建个性化价格查询语句"""
    
    base_query = f"MATCH (n:{label}) WHERE 1=1"
    filters = []
    
    # 颜色过滤 - 根据数据库实际情况应用
    if personalization_data.get('color'):
        color = personalization_data['color']
        if color in ['黑色', '白色']:
            # 有color属性的组件：Case、GPU、PowerSupply、Cooler、Motherboard
            if label in ["Case", "GPU", "PowerSupply", "Cooler", "Motherboard"]:
                filters.append(f"n.color = '{color}'")
            elif label == "Ram":
                # Ram的颜色信息在style_tags字段中
                filters.append(f"n.style_tags = '{color}'")
            # CPU和Storage没有color属性，跳过颜色过滤
    
    # 品牌过滤
    brands = personalization_data.get('brands', {})
    
    if label == "GPU" and 'gpu' in brands:
        gpu_brand = brands['gpu']
        if gpu_brand == 'NVIDIA':
            filters.append("(n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')")
        elif gpu_brand == 'AMD':
            filters.append("n.chip CONTAINS 'RX'")
    
    elif label == "CPU" and 'cpu' in brands:
        cpu_brand = brands['cpu'] 
        if cpu_brand in ['Intel', 'AMD']:
            filters.append(f"n.brand = '{cpu_brand.upper()}'")
    
    elif label == "Cooler" and 'cooler_type' in personalization_data:
        cooler_type = personalization_data['cooler_type']
        if cooler_type == 'AIO':
            filters.append("n.type = 'AIO'")
        elif cooler_type == 'AIR':
            # 风冷散热器的type字段为null或不等于AIO
            filters.append("(n.type <> 'AIO' OR n.type IS NULL)")
    
    # 如果有过滤条件，构建完整查询
    if filters:
        query = base_query + " AND " + " AND ".join(filters)
        query += """
        RETURN 
            min(n.price) AS min,
            max(n.price) AS max,
            percentileCont(n.price, 0.5) AS median,
            count(n) AS count
        """
        return query
    
    return ""  # 无个性化需求


def calculate_personalized_budgets_v2(total_budget: int, use_case: str, 
                                    personalization_data: dict, 
                                    required_components: list = None) -> dict:
    """
    基于个性化市场价格的智能预算分配
    
    Args:
        total_budget: 总预算
        use_case: 使用场景
        personalization_data: 个性化需求数据
        required_components: 必需组件列表
    
    Returns:
        包含个性化调整的组件预算分配
    """
    if required_components is None:
        required_components = ["cpu", "motherboard", "gpu", "ram", "storage", "psu", "case", "cooler"]
    
    # 1. 获取标准预算分配作为基础
    standard_budgets = calculate_component_budgets(total_budget, use_case, [], required_components)
    
    # 2. 如果无个性化需求，直接返回标准预算
    if not personalization_data:
        return standard_budgets
    
    # 3. 获取个性化市场快照
    market_snapshot = get_personalized_market_snapshot(required_components, personalization_data)
    
    # 4. 计算总溢价成本
    total_premium_cost = 0
    premium_adjustments = {}
    
    for component in required_components:
        if component in market_snapshot:
            premium_rate = market_snapshot[component].get('premium_rate', 0)
            if premium_rate > 0:
                standard_budget = standard_budgets[component]['ideal']
                premium_cost = standard_budget * premium_rate
                total_premium_cost += premium_cost
                premium_adjustments[component] = {
                    'premium_rate': premium_rate,
                    'premium_cost': premium_cost,
                    'original_budget': standard_budget
                }
    
    print(f"🎨 个性化总溢价成本: ¥{total_premium_cost:.0f} ({total_premium_cost/total_budget:.1%})")
    
    # 5. 动态预算调整策略
    if total_premium_cost > total_budget * 0.05:  # 溢价超过5%
        print("🔄 启用个性化预算重分配算法...")
        
        # 策略A: 如果溢价适中(5%-15%)，从低优先级组件转移预算
        if total_premium_cost <= total_budget * 0.15:
            adjusted_budgets = apply_budget_reallocation(
                standard_budgets, premium_adjustments, total_budget, use_case
            )
        # 策略B: 如果溢价过高(>15%)，降级个性化需求
        else:
            print("⚠️ 个性化溢价过高，建议降级部分个性化需求")
            adjusted_budgets = apply_premium_reduction(
                standard_budgets, premium_adjustments, total_budget * 0.15
            )
    else:
        # 溢价可接受，直接应用
        adjusted_budgets = apply_premium_adjustments(standard_budgets, premium_adjustments)
    
    # 6. 添加个性化元数据
    for component in adjusted_budgets:
        if component in premium_adjustments:
            adjusted_budgets[component]['personalization'] = {
                'premium_rate': premium_adjustments[component]['premium_rate'],
                'premium_cost': premium_adjustments[component]['premium_cost'],
                'adjusted': True
            }
        else:
            adjusted_budgets[component]['personalization'] = {'adjusted': False}
    
    return adjusted_budgets

def apply_budget_reallocation(standard_budgets: dict, premium_adjustments: dict, 
                             total_budget: int, use_case: str) -> dict:
    """应用预算重分配算法"""
    
    # 预算转移优先级（从低到高）
    # 低优先级组件的预算可以被转移给有个性化需求的组件
    transfer_priority = {
        'gaming': ['case', 'cooler', 'storage', 'psu', 'ram', 'motherboard', 'cpu', 'gpu'],
        'production': ['case', 'cooler', 'psu', 'storage', 'gpu', 'ram', 'motherboard', 'cpu'],
        'general': ['case', 'cooler', 'psu', 'storage', 'gpu', 'ram', 'motherboard', 'cpu'],
        'ai': ['case', 'cooler', 'psu', 'storage', 'ram', 'motherboard', 'cpu', 'gpu']
    }
    
    priority_order = transfer_priority.get(use_case, transfer_priority['general'])
    adjusted_budgets = standard_budgets.copy()
    
    # 计算需要转移的总预算
    total_transfer_needed = sum(adj['premium_cost'] for adj in premium_adjustments.values())
    transferred_so_far = 0
    
    # 从低优先级组件转移预算
    for component in priority_order:
        if transferred_so_far >= total_transfer_needed:
            break
            
        if component not in premium_adjustments and component in adjusted_budgets:
            # 可以从此组件转移预算
            current_budget = adjusted_budgets[component]['ideal']
            min_budget = adjusted_budgets[component]['min']
            
            # 最多转移到最小预算
            max_transfer = current_budget - min_budget
            needed_transfer = total_transfer_needed - transferred_so_far
            actual_transfer = min(max_transfer, needed_transfer)
            
            if actual_transfer > 0:
                adjusted_budgets[component]['ideal'] -= actual_transfer
                transferred_so_far += actual_transfer
                
                print(f"💰 从{component}转移预算: -¥{actual_transfer:.0f}")
    
    # 应用个性化溢价到对应组件
    for component, adjustment in premium_adjustments.items():
        adjusted_budgets[component]['ideal'] += adjustment['premium_cost']
        print(f"🎨 {component}个性化预算调整: +¥{adjustment['premium_cost']:.0f}")
    
    return adjusted_budgets

def apply_premium_reduction(standard_budgets: dict, premium_adjustments: dict, 
                           max_premium_budget: float) -> dict:
    """应用溢价削减策略"""
    adjusted_budgets = standard_budgets.copy()
    
    # 计算削减因子
    total_premium_cost = sum(adj['premium_cost'] for adj in premium_adjustments.values())
    reduction_factor = max_premium_budget / total_premium_cost if total_premium_cost > 0 else 0
    
    print(f"📉 个性化溢价削减因子: {reduction_factor:.2f}")
    
    # 应用削减后的个性化溢价
    for component, adjustment in premium_adjustments.items():
        reduced_premium = adjustment['premium_cost'] * reduction_factor
        adjusted_budgets[component]['ideal'] += reduced_premium
        print(f"🎨 {component}个性化预算调整(削减): +¥{reduced_premium:.0f}")
    
    return adjusted_budgets

def apply_premium_adjustments(standard_budgets: dict, premium_adjustments: dict) -> dict:
    """直接应用个性化溢价"""
    adjusted_budgets = standard_budgets.copy()
    
    for component, adjustment in premium_adjustments.items():
        adjusted_budgets[component]['ideal'] += adjustment['premium_cost']
        print(f"🎨 {component}个性化预算调整: +¥{adjustment['premium_cost']:.0f}")
    
    return adjusted_budgets

def calculate_personalized_budgets_safe(total_budget: int, use_case: str, 
                                       personalization_data: dict = None, 
                                       required_components: list = None) -> dict:
    """
    安全的个性化预算计算，带完整回退机制
    """
    try:
        # 验证个性化需求
        if personalization_data:
            try:
                from personalization_validator import validate_and_normalize_personalization
                personalization_data = validate_and_normalize_personalization(personalization_data)
            except ImportError as import_error:
                print(f"⚠️ 无法导入个性化验证器: {import_error}, 跳过验证步骤")
                # 继续使用原始数据
            except Exception as validation_error:
                print(f"⚠️ 个性化需求验证失败: {validation_error}, 使用原始数据")
        
        # 尝试个性化预算计算
        if personalization_data:
            return calculate_personalized_budgets(
                total_budget, use_case, personalization_data, required_components
            )
        else:
            return calculate_component_budgets(total_budget, use_case, [], required_components)
    
    except Exception as e:
        print(f"⚠️ 个性化预算计算失败，回退到标准预算: {e}")
        # 回退到标准预算计算
        try:
            return calculate_component_budgets(total_budget, use_case, [], required_components)
        except Exception as fallback_error:
            print(f"❌ 标准预算计算也失败: {fallback_error}")
            # 最后的安全网：返回基本的预算分配
            if required_components is None:
                required_components = ["cpu", "motherboard", "gpu", "ram", "storage", "psu", "case", "cooler"]
            
            # 简单的平均分配作为最后的回退
            avg_budget = total_budget / len(required_components) if required_components else 1000
            return {
                comp: {
                    "ideal": avg_budget,
                    "min": avg_budget * 0.8,
                    "max": avg_budget * 1.2
                } for comp in required_components
            }


def calculate_personalized_budgets_v2_simple(total_budget: int, use_case: str, 
                                            personalization_data: dict, 
                                            required_components: list = None) -> dict:
    """
    简化版个性化预算计算（根据MODEL_UPGRADE_GUIDE.md实现）
    
    Args:
        total_budget: 总预算
        use_case: 使用场景
        personalization_data: 个性化需求数据
        required_components: 必需组件列表
    
    Returns:
        包含个性化调整的组件预算分配
    """
    if required_components is None:
        required_components = ["cpu", "motherboard", "gpu", "ram", "storage", "psu", "case", "cooler"]
    
    print(f"🎨 个性化预算计算开始 - 总预算: ¥{total_budget}, 需求: {personalization_data}")
    
    # 1. 获取标准预算作为基础
    try:
        standard_budgets = calculate_component_budgets(total_budget, use_case, [], required_components)
    except Exception as e:
        print(f"⚠️ 标准预算计算失败，使用默认预算: {e}")
        # 简化的默认预算分配
        base_budget_per_component = total_budget // len(required_components)
        standard_budgets = {}
        for component in required_components:
            standard_budgets[component] = {
                'ideal': base_budget_per_component,
                'min': base_budget_per_component * 0.7,
                'max': base_budget_per_component * 1.5
            }
    
    # 2. 如果无个性化需求，直接返回标准预算
    if not personalization_data or not any(personalization_data.values()):
        print("ℹ️ 无有效个性化需求，使用标准预算")
        return standard_budgets
    
    # 3. 获取个性化市场快照
    try:
        market_snapshot = get_personalized_market_snapshot_v2(required_components, personalization_data)
    except Exception as e:
        print(f"⚠️ 个性化市场快照获取失败，回退到标准预算: {e}")
        return standard_budgets
    
    # 4. 计算个性化调整
    adjusted_budgets = apply_personalization_premium_v2(standard_budgets, market_snapshot, personalization_data)
    
    print("✅ 个性化预算计算完成")
    return adjusted_budgets

def get_personalized_market_snapshot_v2(required_components: list, personalization_data: dict) -> dict:
    """获取个性化市场价格快照（根据MODEL_UPGRADE_GUIDE.md实现）"""
    from tools import execute_query
    
    print("=== 正在生成个性化市场快照... ===")
    snapshot = {}
    
    component_mapping = {
        "cpu": "CPU", "gpu": "GPU", "motherboard": "Motherboard", 
        "ram": "Ram", "storage": "Storage", "psu": "PowerSupply", 
        "cooler": "Cooler", "case": "Case"
    }
    
    for component in required_components:
        if component not in component_mapping:
            continue
            
        label = component_mapping[component]
        
        try:
            # 获取基础价格
            base_query = f"""
            MATCH (n:{label})
            RETURN min(n.price) AS min, max(n.price) AS max, 
                   percentileCont(n.price, 0.5) AS median, count(n) AS count
            """
            base_result = execute_query(base_query, {})[0]
            
            # 🔥 方案1修复：仅对需要个性化的组件查询个性化价格
            component_preferences = personalization_data.get('component_preferences', {})
            personalized_query = None
            needs_personalization = False
            
            if component_preferences:
                # 检查当前组件是否有特定约束
                if component in component_preferences:
                    comp_constraints = component_preferences[component]
                    print(f"🎯 {component} 需要个性化查询: {comp_constraints}")
                    personalized_query = build_personalized_price_query_v2_component_specific(label, comp_constraints)
                    needs_personalization = True
                else:
                    print(f"⏭️  {component} 无特定约束，跳过个性化查询，使用通用价格")
            else:
                # 向后兼容：使用全局个性化约束
                personalized_query = build_personalized_price_query_v2(label, personalization_data)
                needs_personalization = bool(personalized_query)
            
            if personalized_query and needs_personalization:
                print(f"🔍 查询{component}个性化价格...")
                personalized_result = execute_query(personalized_query, {})
                
                if personalized_result and personalized_result[0]['count'] > 0:
                    # 计算溢价率
                    base_median = base_result['median'] or 0
                    personalized_median = personalized_result[0]['median'] or base_median
                    
                    if base_median > 0:
                        premium_rate = (personalized_median - base_median) / base_median
                        
                        snapshot[component] = {
                            'base_median': base_median,
                            'personalized_median': personalized_median,
                            'premium_rate': premium_rate,
                            'available_count': personalized_result[0]['count']
                        }
                        
                        if premium_rate > 0.05:  # 溢价超过5%
                            print(f"🎨 {component} 个性化溢价: +{premium_rate:.1%} (¥{personalized_median - base_median:.0f})")
                    else:
                        snapshot[component] = {'premium_rate': 0.0, 'available_count': 0}
                else:
                    print(f"⚠️ {component} 个性化查询无结果")
                    snapshot[component] = {'premium_rate': 0.0, 'available_count': 0}
            else:
                # 🔥 方案1修复：无个性化需求的组件，使用基础价格，无溢价
                if component_preferences and component not in component_preferences:
                    print(f"✅ {component} 无个性化约束，使用通用市场价格")
                snapshot[component] = {'premium_rate': 0.0, 'available_count': base_result['count']}
        
        except Exception as e:
            print(f"⚠️ {component} 市场快照获取失败: {e}")
            snapshot[component] = {'premium_rate': 0.0, 'available_count': 1}
    
    print("=== 个性化市场快照生成完成 ===")
    return snapshot

def build_personalized_price_query_v2(label: str, personalization_data: dict) -> str:
    """构建个性化价格查询语句（根据MODEL_UPGRADE_GUIDE.md实现）"""
    
    base_query = f"MATCH (n:{label}) WHERE 1=1"
    filters = []
    
    # 颜色过滤 - 根据数据库实际情况应用
    if personalization_data.get('color'):
        color = personalization_data['color']
        if color in ['黑色', '白色']:
            # 有color属性的组件：Case、GPU、PowerSupply、Cooler、Motherboard
            if label in ["Case", "GPU", "PowerSupply", "Cooler", "Motherboard"]:
                filters.append(f"n.color = '{color}'")
            elif label == "Ram":
                # Ram的颜色信息在style_tags字段中
                filters.append(f"n.style_tags = '{color}'")
    
    # 品牌过滤
    if personalization_data.get('brand_requirements'):
        brands = personalization_data['brand_requirements']
        
        if label == "GPU" and 'gpu' in brands:
            gpu_brand = brands['gpu']
            if gpu_brand == 'NVIDIA':
                filters.append("(n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')")
            elif gpu_brand == 'AMD':
                filters.append("n.chip CONTAINS 'RX'")
        
        elif label == "CPU" and 'cpu' in brands:
            cpu_brand = brands['cpu']
            if cpu_brand in ['Intel', 'AMD']:
                filters.append(f"n.brand = '{cpu_brand.upper()}'")
    
    # 如果有过滤条件，构建完整查询
    if filters:
        query = base_query + " AND " + " AND ".join(filters)
        query += """
        RETURN min(n.price) AS min, max(n.price) AS max, 
               percentileCont(n.price, 0.5) AS median, count(n) AS count
        """
        return query
    
    return ""  # 无个性化过滤

def build_personalized_price_query_v2_component_specific(label: str, component_constraints: dict) -> str:
    """🔥 方案1新增：构建组件特定的个性化价格查询"""
    
    base_query = f"MATCH (n:{label}) WHERE 1=1"
    filters = []
    
    # 颜色过滤 
    if component_constraints.get('color'):
        color = component_constraints['color']
        if color in ['黑色', '白色']:
            # 有color属性的组件：Case、GPU、PowerSupply、Cooler、Motherboard
            if label in ["Case", "GPU", "PowerSupply", "Cooler", "Motherboard"]:
                filters.append(f"n.color = '{color}'")
                print(f"   添加颜色约束: {color}")
            elif label == "Ram":
                # Ram的颜色信息在style_tags字段中
                filters.append(f"n.style_tags = '{color}'")
                print(f"   添加RAM颜色约束: {color}")
    
    # 品牌过滤
    if component_constraints.get('brand'):
        brand = component_constraints['brand']
        
        if label == "GPU":
            if brand == 'NVIDIA':
                filters.append("(n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')")
                print(f"   添加GPU品牌约束: NVIDIA")
            elif brand == 'AMD':
                filters.append("n.chip CONTAINS 'RX'")
                print(f"   添加GPU品牌约束: AMD")
        
        elif label == "CPU":
            if brand in ['Intel', 'AMD']:
                filters.append(f"n.brand = '{brand.upper()}'")
                print(f"   添加CPU品牌约束: {brand}")
    
    # 如果有过滤条件，构建完整查询
    if filters:
        query = base_query + " AND " + " AND ".join(filters)
        query += """
        RETURN min(n.price) AS min, max(n.price) AS max, 
               percentileCont(n.price, 0.5) AS median, count(n) AS count
        """
        print(f"   🎯 构建组件特定查询: {query[:100]}...")
        return query
    
    return ""  # 无个性化过滤

def apply_personalization_premium_v2(standard_budgets: dict, market_snapshot: dict, 
                                   personalization_data: dict) -> dict:
    """应用个性化溢价到预算分配（根据MODEL_UPGRADE_GUIDE.md实现）"""
    
    adjusted_budgets = standard_budgets.copy()
    total_premium_needed = 0
    
    # 计算所需溢价
    for component, snapshot in market_snapshot.items():
        premium_rate = snapshot.get('premium_rate', 0)
        if premium_rate > 0 and component in adjusted_budgets:
            current_budget = adjusted_budgets[component]['ideal']
            premium_amount = current_budget * premium_rate
            total_premium_needed += premium_amount
    
    print(f"💰 总个性化溢价需求: ¥{total_premium_needed:.0f}")
    
    # 如果溢价合理（<10%），直接应用
    total_budget = sum(budget['ideal'] for budget in adjusted_budgets.values())
    if total_premium_needed <= total_budget * 0.1:
        print("✅ 个性化溢价在合理范围内，直接应用")
        
        for component, snapshot in market_snapshot.items():
            premium_rate = snapshot.get('premium_rate', 0)
            if premium_rate > 0 and component in adjusted_budgets:
                premium_amount = adjusted_budgets[component]['ideal'] * premium_rate
                adjusted_budgets[component]['ideal'] += premium_amount
                adjusted_budgets[component]['max'] += premium_amount  # 同步调整max值
                print(f"🎨 {component} 预算调整: +¥{premium_amount:.0f}")
    else:
        print("⚠️ 个性化溢价过高，建议用户考虑降级需求")
    
    return adjusted_budgets

def validate_personalization_data(personalization_data: dict) -> dict:
    """验证和标准化个性化需求数据（根据MODEL_UPGRADE_GUIDE.md实现）"""
    
    validated = {}
    
    # 颜色验证
    if personalization_data.get('color'):
        color = personalization_data['color']
        if color in ['黑色', '白色']:
            validated['color'] = color
            print(f"✅ 颜色需求验证通过: {color}")
        else:
            print(f"⚠️ 不支持的颜色需求: {color}")
    
    # 品牌需求验证
    if personalization_data.get('brand_requirements'):
        validated['brand_requirements'] = personalization_data['brand_requirements']
        print(f"✅ 品牌需求验证通过: {validated['brand_requirements']}")
    
    return validated
