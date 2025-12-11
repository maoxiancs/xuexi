# -*- coding: utf-8 -*-
"""
增强版个性化市场快照模块
根据 PERSONALIZATION_ARCHITECTURE_FIX.md 实现的完全对标市场基石查询的个性化价格获取
"""

def get_enhanced_personalized_snapshot(required_components: list, personalization_data: dict) -> dict:
    """
    获取增强版个性化市场快照，严格对标get_real_time_component_prices + get_database_snapshot
    确保个性化查询包含与市场基石价格相同的全部功能：
    1. 基础min/max/count三重查询（对标get_real_time_component_prices）
    2. 详细分类统计（对标get_database_snapshot的brands/types/form_factors等）
    3. 完整兼容性约束（DDR4/DDR5、ATX/MATX/ITX、品牌分类等）
    """
    from tools import execute_query
    
    print("=== 正在生成增强版个性化市场快照（完全对标模式）... ===")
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
            # 🚨 关键对标1: 基础三重查询（对标get_real_time_component_prices）
            base_filters = build_personalization_base_filters(label, personalization_data)
            
            if base_filters:  # 有个性化过滤条件
                # 构建基础查询语句
                base_query_template = f"MATCH (n:{label}) WHERE {base_filters}"
                
                # min查询
                min_query = base_query_template + " RETURN min(n.price) AS min_price"
                min_result = execute_query(min_query, {})
                min_price = min_result[0]['min_price'] if min_result and min_result[0]['min_price'] else 0
                
                # max查询
                max_query = base_query_template + " RETURN max(n.price) AS max_price"
                max_result = execute_query(max_query, {})
                max_price = max_result[0]['max_price'] if max_result and max_result[0]['max_price'] else 0
                
                # count查询
                count_query = base_query_template + " RETURN count(n) AS count"
                count_result = execute_query(count_query, {})
                count = count_result[0]['count'] if count_result else 0
                
                component_data["personalized_basic_price"] = {
                    "min_price": float(min_price) if min_price else 0,
                    "max_price": float(max_price) if max_price else 0,
                    "count": int(count) if count else 0
                }
                
                print(f"🎨 {component} 个性化基础价格: ¥{min_price:.0f} - ¥{max_price:.0f} ({count}个产品)")
                
                # 🚨 关键对标2: 详细统计查询（对标get_database_snapshot）
                # 完整统计信息查询（包含median/q1/q3等）
                if count > 0:
                    stats_query = base_query_template + """
                    RETURN 
                        min(n.price) AS min,
                        max(n.price) AS max,
                        avg(n.price) AS avg,
                        percentileCont(n.price, 0.5) AS median,
                        percentileCont(n.price, 0.25) AS q1,
                        percentileCont(n.price, 0.75) AS q3,
                        count(n) AS count
                    """
                    stats_result = execute_query(stats_query, {})[0]
                    component_data["personalized_price_dist"] = stats_result
            
            # 🚨 关键对标3: 详细分类统计（严格对标get_database_snapshot的分类逻辑）
            if label == "CPU":
                # CPU只有品牌个性化需求，无颜色需求
                cpu_brand_req = personalization_data.get('brand_requirements', {}).get('cpu')
                if cpu_brand_req in ["Intel", "AMD"]:
                    component_data["personalized_brands"] = {}
                    brand_filters = build_cpu_brand_filters(cpu_brand_req, personalization_data)
                    if brand_filters:
                        brand_query = f"MATCH (n:CPU) WHERE {brand_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count"
                        brand_result = execute_query(brand_query, {})
                        if brand_result and brand_result[0]['count'] > 0:
                            component_data["personalized_brands"][cpu_brand_req] = brand_result[0]
                            print(f"  -> {cpu_brand_req} CPU 个性化价格: ¥{brand_result[0]['min']:.0f}-¥{brand_result[0]['max']:.0f}")
                # 如果CPU没有品牌需求，这个组件就不会有个性化数据，跳过不处理
            
            elif label == "GPU":
                # GPU个性化查询：只有品牌或颜色需求时才执行
                has_brand_req = personalization_data.get('brand_requirements', {}).get('gpu')
                has_color_req = personalization_data.get('color')
                
                if has_brand_req or has_color_req:
                    # 个性化GPU品牌查询（对标get_database_snapshot的brands查询）
                    brands = ["NVIDIA", "AMD"]
                    if has_brand_req and has_brand_req in brands:
                        brands = [has_brand_req]
                    
                    component_data["personalized_brands"] = {}
                    for brand in brands:
                        brand_filters = build_gpu_brand_filters(brand, personalization_data)
                        if brand_filters:
                            brand_query = f"MATCH (n:GPU) WHERE {brand_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count"
                            brand_result = execute_query(brand_query, {})
                            if brand_result and brand_result[0]['count'] > 0:
                                component_data["personalized_brands"][brand] = brand_result[0]
                                print(f"  -> {brand} GPU 个性化价格: ¥{brand_result[0]['min']:.0f}-¥{brand_result[0]['max']:.0f}")
                # 如果GPU没有品牌或颜色需求，跳过个性化查询
            
            elif label == "Motherboard":
                # 主板个性化查询：只有颜色需求时才执行
                if personalization_data.get('color'):
                    # 🚨 严格对标：DDR4/DDR5分类查询（对标get_database_snapshot的memory_types）
                    component_data["personalized_memory_types"] = {}
                    for ram_type in ['DDR4', 'DDR5']:
                        mb_filters = build_motherboard_ram_filters(ram_type, personalization_data)
                        if mb_filters:
                            mb_query = f"MATCH (n:Motherboard) WHERE {mb_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count"
                            mb_result = execute_query(mb_query, {})
                            if mb_result and mb_result[0]['count'] > 0:
                                component_data["personalized_memory_types"][ram_type] = mb_result[0]
                                print(f"  -> {ram_type} 主板个性化价格: ¥{mb_result[0]['min']:.0f}-¥{mb_result[0]['max']:.0f}")
                    
                    # 平台分类（Intel/AMD）
                    component_data["personalized_platforms"] = {}
                    platforms = ["Intel", "AMD"] 
                    for platform in platforms:
                        platform_filters = build_motherboard_platform_filters(platform, personalization_data)
                        if platform_filters:
                            platform_query = f"MATCH (n:Motherboard) WHERE {platform_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count"
                            platform_result = execute_query(platform_query, {})
                            if platform_result and platform_result[0]['count'] > 0:
                                component_data["personalized_platforms"][platform] = platform_result[0]
                # 如果主板没有颜色需求，跳过个性化查询
            
            elif label == "Case":
                # 机箱个性化查询：只有颜色需求时才执行
                if personalization_data.get('color'):
                    # 🚨 严格对标：ATX/MATX/ITX分类查询（对标get_database_snapshot的form_factors）
                    component_data["personalized_form_factors"] = {}
                    for form_factor in ['ATX', 'MATX', 'ITX']:
                        case_filters = build_case_form_factor_filters(form_factor, personalization_data)
                        if case_filters:
                            case_query = f"MATCH (n:Case) WHERE {case_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count"
                            case_result = execute_query(case_query, {})
                            if case_result and case_result[0]['count'] > 0:
                                component_data["personalized_form_factors"][form_factor] = case_result[0]
                                print(f"  -> {form_factor} 机箱个性化价格: ¥{case_result[0]['min']:.0f}-¥{case_result[0]['max']:.0f}")
                # 如果机箱没有颜色需求，跳过个性化查询
            
            elif label == "Ram":
                # 内存个性化查询：只有颜色需求时才执行
                if personalization_data.get('color'):
                    # 🚨 严格对标：DDR4/DDR5分类查询（对标get_database_snapshot的types）
                    component_data["personalized_types"] = {}
                    for ram_type in ['DDR4', 'DDR5']:
                        ram_filters = build_ram_type_filters(ram_type, personalization_data)
                        if ram_filters:
                            ram_query = f"MATCH (n:Ram) WHERE {ram_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count"
                            ram_result = execute_query(ram_query, {})
                            if ram_result and ram_result[0]['count'] > 0:
                                component_data["personalized_types"][ram_type] = ram_result[0]
                                print(f"  -> {ram_type} 内存个性化价格: ¥{ram_result[0]['min']:.0f}-¥{ram_result[0]['max']:.0f}")
                # 如果内存没有颜色需求，跳过个性化查询
            
            elif label == "Storage":
                # 存储/硬盘无颜色个性化需求，通常也无品牌特殊需求
                # 如果有特殊存储性能需求（如PCIe 4.0），可在此扩展
                print(f"  -> 存储 无个性化需求，跳过详细查询")
            
            elif label == "PowerSupply":
                # 电源个性化查询：只有颜色需求时才执行
                if personalization_data.get('color'):
                    # 功率分类（对标get_database_snapshot的power_ranges）
                    component_data["personalized_power_ranges"] = {}
                    power_ranges = [
                        ("550W以下", "toInteger(replace(toString(n.wattage), 'W', '')) < 550"),
                        ("550-750W", "toInteger(replace(toString(n.wattage), 'W', '')) >= 550 AND toInteger(replace(toString(n.wattage), 'W', '')) <= 750"),
                        ("750W以上", "toInteger(replace(toString(n.wattage), 'W', '')) > 750")
                    ]
                    for range_name, power_condition in power_ranges:
                        psu_filters = build_psu_power_filters(power_condition, personalization_data)
                        if psu_filters:
                            psu_query = f"MATCH (n:PowerSupply) WHERE {psu_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count"
                            psu_result = execute_query(psu_query, {})
                            if psu_result and psu_result[0]['count'] > 0:
                                component_data["personalized_power_ranges"][range_name] = psu_result[0]
                # 如果电源没有颜色需求，跳过个性化查询
            
            elif label == "Cooler":
                # 散热器个性化查询：只有颜色需求时才执行
                if personalization_data.get('color'):
                    # 散热器类型分类（对标get_database_snapshot的types）
                    component_data["personalized_types"] = {}
                    cooler_types = [("风冷", "n.type <> 'AIO' OR n.type IS NULL"), ("水冷AIO", "n.type = 'AIO'")]
                    for type_name, type_condition in cooler_types:
                        cooler_filters = build_cooler_type_filters(type_condition, personalization_data)
                        if cooler_filters:
                            cooler_query = f"MATCH (n:Cooler) WHERE {cooler_filters} RETURN min(n.price) AS min, max(n.price) AS max, percentileCont(n.price, 0.5) AS median, count(n) AS count"
                            cooler_result = execute_query(cooler_query, {})
                            if cooler_result and cooler_result[0]['count'] > 0:
                                component_data["personalized_types"][type_name] = cooler_result[0]
                # 如果散热器没有颜色需求，跳过个性化查询
            
        except Exception as e:
            print(f"⚠️ {component} 个性化快照获取失败: {e}")
            component_data = {"error": str(e)}
        
        snapshot[component] = component_data
    
    print("=== 增强版个性化市场快照生成完成（完全对标模式）===")
    return snapshot

def build_personalization_base_filters(label: str, personalization_data: dict) -> str:
    """
    构建个性化基础过滤条件 (V3: 修复组件类型映射)
    优先处理组件特定约束，回退到全局约束
    """
    filters = []

    # 🔧 修复：正确映射数据库标签到配置键名
    label_to_component_mapping = {
        "CPU": "cpu",
        "GPU": "gpu",
        "Motherboard": "motherboard",
        "Ram": "ram",
        "Storage": "storage",
        "PowerSupply": "psu",  # 🚨 关键修复：PowerSupply标签映射到psu键
        "Case": "case",
        "Cooler": "cooler"
    }

    component_type = label_to_component_mapping.get(label, label.lower())

    # 🔥 优先检查组件特定约束
    component_preferences = personalization_data.get('component_preferences', {})
    has_component_specific = component_type in component_preferences
    
    # 颜色过滤 - 修复优先级逻辑
    color_filter = None

    def _normalize_form_factor(value: str):
        if not value:
            return None
        upper_value = str(value).upper()
        if 'ITX' in upper_value:
            return 'ITX'
        if 'MATX' in upper_value or 'MICRO' in upper_value or 'M-ATX' in upper_value:
            return 'MATX'
        if 'ATX' in upper_value:
            return 'ATX'
        return None

    # 🚨 第一优先级：组件特定颜色约束（最高优先级）
    if has_component_specific and component_preferences[component_type].get('color'):
        color = component_preferences[component_type]['color']
        print(f"应用组件特定颜色约束: {component_type} -> {color}")
        color_filter = color

    # 🚨 第二优先级：全局颜色约束（仅在无组件特定颜色约束时应用）
    elif not (has_component_specific and component_preferences[component_type].get('color')):
        # 检查是否有全局颜色约束
        if personalization_data.get('color') and label not in ["CPU", "Storage"]:
            color = personalization_data['color']
            print(f"应用全局颜色约束: {component_type} -> {color}")
            color_filter = color
        # 🚨 第三优先级：color_preferences列表（最低优先级）
        elif personalization_data.get('color_preferences') and label not in ["CPU", "Storage"]:
            colors = personalization_data['color_preferences']
            if isinstance(colors, list) and len(colors) > 0:
                color_filter = colors[0]  # 使用第一个颜色偏好
                print(f"应用全局颜色偏好: {component_type} -> {color_filter}")

    # 🔧 添加调试信息，显示组件特定约束检查结果
    if has_component_specific:
        comp_color = component_preferences[component_type].get('color')
        print(f"🔍 组件特定约束检查: {component_type} 有约束={has_component_specific}, 颜色={comp_color}")
    else:
        print(f"🔍 组件特定约束检查: {component_type} 无特定约束，检查全局偏好")
    
    # 应用颜色过滤器（只支持黑色和白色）
    if color_filter and color_filter in ['黑色', '白色']:
        # 根据组件类型调整颜色字段名
        if label == "Ram":
            filters.append(f"(n.style_tags IS NOT NULL AND n.style_tags CONTAINS '{color_filter}')")
        else:
            filters.append(f"(n.color IS NOT NULL AND n.color = '{color_filter}')")
    
    # 品牌过滤 - 支持新的brand_preferences格式
    brand_filter = None
    if has_component_specific and component_preferences[component_type].get('brand'):
        # 组件特定品牌约束
        brand_filter = component_preferences[component_type]['brand']
        print(f"应用组件特定品牌约束: {component_type} -> {brand_filter}")
    elif personalization_data.get('brand_requirements', {}).get(component_type):
        # 旧格式：brand_requirements
        brand_filter = personalization_data['brand_requirements'][component_type]
    elif personalization_data.get('brand_preferences', {}).get(component_type):
        # 新格式：brand_preferences
        brand_prefs = personalization_data['brand_preferences'][component_type]
        if isinstance(brand_prefs, list) and len(brand_prefs) > 0:
            brand_filter = brand_prefs[0]
        elif isinstance(brand_prefs, str):
            brand_filter = brand_prefs
    
    # 应用品牌过滤器
    if brand_filter:
        if label == "GPU":
            if brand_filter.upper() == 'NVIDIA':
                filters.append("(n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')")
            elif brand_filter.upper() == 'AMD':
                filters.append("n.chip CONTAINS 'RX'")
        elif label == "CPU":
            if brand_filter.upper() in ['INTEL', 'AMD']:
                filters.append(f"n.brand = '{brand_filter.upper()}'")
        else:
            # 其他组件的品牌过滤
            filters.append(f"n.brand = '{brand_filter}'")
    

    # 版型过滤
    form_factor_preference = None
    form_factor_map = personalization_data.get('form_factor_preferences', {})
    if label in ['Case', 'Motherboard']:
        if has_component_specific and component_preferences[component_type].get('form_factor'):
            form_factor_preference = component_preferences[component_type]['form_factor']
        elif component_type in form_factor_map:
            form_factor_preference = form_factor_map[component_type]
    if form_factor_preference:
        normalized_ff = _normalize_form_factor(form_factor_preference)
        if normalized_ff:
            print(f"[PERSONALIZATION] 版型约束: {component_type} -> {normalized_ff}")
            if label == 'Case':
                if normalized_ff == 'ITX':
                    filters.append("n.supported_form_factors = 'ITX'")
                elif normalized_ff == 'MATX':
                    filters.append("n.supported_form_factors IN ['ATX', 'MATX']")
                else:
                    filters.append("n.supported_form_factors = 'ATX'")
            else:  # Motherboard
                if normalized_ff == 'ITX':
                    filters.append("n.form_factor = 'ITX'")
                elif normalized_ff == 'MATX':
                    filters.append("n.form_factor IN ['MATX', 'MICRO-ATX', 'MICROATX', 'M-ATX']")
                else:
                    filters.append("n.form_factor IN ['ATX', 'E-ATX']")

    # 特殊功能过滤
    if has_component_specific:
        component_prefs = component_preferences[component_type]
        
        # WiFi功能（主要针对主板）
        if component_prefs.get('wifi') and label == "Motherboard":
            wifi_requirement = component_prefs.get('wifi')
            if wifi_requirement == 'WIFI6':
                # 精确匹配WIFI6
                filters.append("n.WIFI = 'WIFI6'")
            elif wifi_requirement == 'WIFI7':
                # 精确匹配WIFI7
                filters.append("n.WIFI = 'WIFI7'")
            else:
                # 通用WiFi需求，匹配所有以WIFI开头且不为"无"的值
                filters.append("(n.WIFI IS NOT NULL AND n.WIFI <> '无' AND n.WIFI STARTS WITH 'WIFI')")
        
        # 模组化功能（主要针对电源）
        if component_prefs.get('modularity') and label == "PowerSupply":
            filters.append("(n.modularity = 'Full' OR n.modularity = '全模组')")
    
    # 返回完整过滤条件
    if filters:
        return "1=1 AND " + " AND ".join(filters)
    return ""

def build_cpu_brand_filters(brand: str, personalization_data: dict) -> str:
    """构建CPU品牌个性化过滤条件（CPU无颜色属性）"""
    filters = [f"n.brand = '{brand.upper()}'"]
    
    # CPU无颜色属性，只按品牌过滤
    return " AND ".join(filters)

def build_gpu_brand_filters(brand: str, personalization_data: dict) -> str:
    """构建GPU品牌个性化过滤条件"""
    if brand == 'NVIDIA':
        filters = ["(n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')"]
    else:  # AMD
        filters = ["n.chip CONTAINS 'RX'"]
    
    # 添加颜色过滤
    if personalization_data.get('color'):
        color = personalization_data['color']
        if color in ['黑色', '白色']:
            filters.append(f"(n.color IS NOT NULL AND n.color = '{color}')")
    
    return " AND ".join(filters)

def build_motherboard_ram_filters(ram_type: str, personalization_data: dict) -> str:
    """构建主板RAM类型个性化过滤条件"""
    filters = [f"n.ram_type_supported = '{ram_type}'"]
    
    # 添加颜色过滤
    if personalization_data.get('color'):
        color = personalization_data['color']
        if color in ['黑色', '白色']:
            filters.append(f"(n.color IS NOT NULL AND n.color = '{color}')")
    
    return " AND ".join(filters)

def build_motherboard_platform_filters(platform: str, personalization_data: dict) -> str:
    """构建主板平台个性化过滤条件（严格对标get_database_snapshot逻辑）"""
    if platform == "Intel":
        filters = ["(n.socket CONTAINS 'LGA' OR n.chipset CONTAINS 'Intel' OR n.chipset CONTAINS 'Z' OR n.chipset CONTAINS 'B' OR n.chipset CONTAINS 'H')"]
    else:  # AMD
        filters = ["(n.socket = 'AM4' OR n.socket = 'AM5' OR n.chipset CONTAINS 'AMD' OR n.chipset CONTAINS 'X' OR n.chipset CONTAINS 'A' OR n.chipset CONTAINS 'B')"]
    
    # 添加颜色过滤
    if personalization_data.get('color'):
        color = personalization_data['color']
        if color in ['黑色', '白色']:
            filters.append(f"(n.color IS NOT NULL AND n.color = '{color}')")
    
    return " AND ".join(filters)

def build_case_form_factor_filters(form_factor: str, personalization_data: dict) -> str:
    """构建机箱版型个性化过滤条件"""
    filters = [f"n.supported_form_factors = '{form_factor}'"]
    
    # 添加颜色过滤
    if personalization_data.get('color'):
        color = personalization_data['color']
        if color in ['黑色', '白色']:
            filters.append(f"(n.color IS NOT NULL AND n.color = '{color}')")
    
    return " AND ".join(filters)

def build_motherboard_form_factor_filters(form_factor: str, personalization_data: dict) -> str:
    """构建主板版型个性化过滤条件（ITX/MATX/ATX），可选附加黑/白颜色过滤"""
    form = (form_factor or "").upper()
    filters = []
    if form == 'ITX':
        filters.append("n.form_factor = 'ITX'")
    elif form == 'MATX':
        filters.append("n.form_factor IN ['MATX', 'MICRO-ATX', 'MICROATX', 'M-ATX']")
    elif form == 'ATX':
        filters.append("n.form_factor IN ['ATX', 'E-ATX']")
    else:
        return ""

    # 仅当用户请求黑/白两色时附加颜色过滤
    color = personalization_data.get('color')
    if color in ['黑色', '白色']:
        filters.append(f"(n.color IS NOT NULL AND n.color = '{color}')")

    return " AND ".join(filters)

def build_ram_type_filters(ram_type: str, personalization_data: dict) -> str:
    """构建内存类型个性化过滤条件"""
    filters = [f"n.ram_type = '{ram_type}'"]
    
    # 添加颜色过滤
    if personalization_data.get('color'):
        color = personalization_data['color']
        if color in ['黑色', '白色']:
            filters.append(f"(n.style_tags IS NOT NULL AND n.style_tags CONTAINS '{color}')")
    
    return " AND ".join(filters)

def build_psu_power_filters(power_condition: str, personalization_data: dict) -> str:
    """构建电源功率个性化过滤条件"""
    filters = [f"n.wattage IS NOT NULL AND {power_condition}"]
    
    # 添加颜色过滤
    if personalization_data.get('color'):
        color = personalization_data['color']
        if color in ['黑色', '白色']:
            filters.append(f"(n.color IS NOT NULL AND n.color = '{color}')")
    
    return " AND ".join(filters)

def build_cooler_type_filters(type_condition: str, personalization_data: dict) -> str:
    """构建散热器类型个性化过滤条件"""
    filters = [f"({type_condition})"]
    
    # 添加颜色过滤
    if personalization_data.get('color'):
        color = personalization_data['color']
        if color in ['黑色', '白色']:
            filters.append(f"(n.color IS NOT NULL AND n.color = '{color}')")
    
    return " AND ".join(filters)

def merge_personalized_prices(base_snapshot: dict, personalized_snapshot: dict) -> dict:
    """将个性化价格信息合并到基础快照中"""
    
    merged_snapshot = base_snapshot.copy()
    
    for component, personalized_data in personalized_snapshot.items():
        if component in merged_snapshot and personalized_data:
            # 添加个性化价格信息到现有组件数据中
            merged_snapshot[component]["personalized_data"] = personalized_data
            
            # 如果有个性化价格分布，计算溢价率
            if "personalized_price_dist" in personalized_data:
                base_median = merged_snapshot[component].get("price_dist", {}).get("median", 0)
                personalized_median = personalized_data["personalized_price_dist"].get("median", 0)
                
                if base_median > 0 and personalized_median > 0:
                    premium_rate = (personalized_median - base_median) / base_median
                    merged_snapshot[component]["premium_rate"] = premium_rate
                    
                    if premium_rate > 0.05:
                        print(f"💰 {component} 个性化溢价: +{premium_rate:.1%}")
    
    return merged_snapshot
