"""
个性化需求验证和标准化模块
确保前端传递的个性化需求符合系统限制
"""

ALLOWED_COLORS = ['黑色', '白色']
ALLOWED_GPU_BRANDS = ['NVIDIA', 'AMD'] 
ALLOWED_CPU_BRANDS = ['Intel', 'AMD']
ALLOWED_COOLER_TYPES = ['AIO', 'AIR']  # AIR表示风冷（非AIO）
ALLOWED_FORM_FACTORS = ['ATX', 'MATX', 'ITX']

def validate_and_normalize_personalization(personalization_data: dict) -> dict:
    """
    验证和标准化个性化需求数据
    
    Args:
        personalization_data: 前端传递的个性化需求
    
    Returns:
        标准化和验证后的个性化需求
    """
    normalized = {}
    warnings = []
    
    # 颜色验证
    if 'color' in personalization_data:
        color = personalization_data['color']
        if color in ALLOWED_COLORS:
            normalized['color'] = color
        else:
            warnings.append(f"不支持的颜色 '{color}'，忽略颜色需求")
    
    # 品牌验证
    if 'brands' in personalization_data:
        brands = personalization_data['brands']
        normalized['brands'] = {}
        
        if 'gpu' in brands:
            gpu_brand = brands['gpu']
            if gpu_brand in ALLOWED_GPU_BRANDS:
                normalized['brands']['gpu'] = gpu_brand
            else:
                warnings.append(f"不支持的GPU品牌 '{gpu_brand}'，忽略GPU品牌需求")
        
        if 'cpu' in brands:
            cpu_brand = brands['cpu']
            if cpu_brand in ALLOWED_CPU_BRANDS:
                normalized['brands']['cpu'] = cpu_brand
            else:
                warnings.append(f"不支持的CPU品牌 '{cpu_brand}'，忽略CPU品牌需求")
    
    # 散热器类型验证
    if 'cooler_type' in personalization_data:
        cooler_type = personalization_data['cooler_type']
        if cooler_type in ALLOWED_COOLER_TYPES:
            normalized['cooler_type'] = cooler_type
        else:
            warnings.append(f"不支持的散热器类型 '{cooler_type}'，忽略散热器类型需求")

    # 机箱/主板版型验证
    if 'form_factor_preferences' in personalization_data:
        prefs = personalization_data['form_factor_preferences']
        if isinstance(prefs, dict):
            normalized_prefs = {}
            for comp, value in prefs.items():
                if not isinstance(value, str):
                    warnings.append(f"无法识别的版型需求 '{value}' (组件 {comp})，已忽略")
                    continue
                upper_value = value.upper()
                if upper_value in ALLOWED_FORM_FACTORS:
                    normalized_ff = upper_value
                elif 'ITX' in upper_value:
                    normalized_ff = 'ITX'
                elif 'MATX' in upper_value or 'MICRO' in upper_value or 'M-ATX' in upper_value:
                    normalized_ff = 'MATX'
                elif 'ATX' in upper_value:
                    normalized_ff = 'ATX'
                else:
                    warnings.append(f"不支持的版型 '{value}' (组件 {comp})，忽略版型需求")
                    continue
                normalized_prefs[comp] = normalized_ff
            if normalized_prefs:
                merged_existing = normalized.get('form_factor_preferences', {})
                merged_existing.update(normalized_prefs)
                normalized['form_factor_preferences'] = merged_existing

    # 输出验证警告
    for warning in warnings:
        print(f"⚠️ 个性化验证: {warning}")
    
    if normalized:
        print(f"✅ 个性化需求验证通过: {normalized}")
    else:
        print("ℹ️ 无有效个性化需求")
    
    return normalized