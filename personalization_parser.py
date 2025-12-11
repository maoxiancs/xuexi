# 🗑️ DEPRECATED: 此文件仅作为智能分析器的回退方案
# 主要解析逻辑已迁移到 smart_personalization_analyzer.py
# 删除时机：V2.0升级完全稳定后

from typing import Dict, List, Optional
import re

class PersonalizationParser:
    """个性化解析器"""
    
    # 颜色关键词映射（只支持黑色和白色）
    COLOR_KEYWORDS = {
        '白色': ['白色', '白', '纯白', 'white'],
        '黑色': ['黑色', '黑', '纯黑', 'black']
    }
    
    # 品牌关键词映射
    BRAND_KEYWORDS = {
        'NVIDIA': ['nvidia', 'n卡', '英伟达', 'geforce', 'rtx'],
        'AMD': ['amd', 'a卡', '超威', 'radeon', 'rx'],
        'Intel': ['intel', '英特尔', 'core', 'i3', 'i5', 'i7', 'i9'],
        '华硕': ['华硕', 'asus', 'rog'],
        '微星': ['微星', 'msi'],
        '技嘉': ['技嘉', 'gigabyte'],
        '海盗船': ['海盗船', 'corsair']
    }
    
    # 风格关键词映射
    STYLE_KEYWORDS = {
        'RGB': ['rgb', 'RGB', '灯效', '彩光', '灯光'],
        'LCD屏幕': ['lcd', 'LCD', '屏幕', '显示屏'],
        '简约': ['简约', '简洁', '低调'],
        '机械': ['机械', '工业', '硬朗']
    }
    
    @staticmethod
    def parse_preferences(preferences: List[str], detailed_use_case: str = "") -> Dict:
        """解析用户偏好需求"""
        result = {
            'color_preferences': [],
            'brand_preferences': {},
            'style_requirements': [],
            'special_features': {}
        }
        
        # 合并所有文本
        all_text = " ".join(preferences + [detailed_use_case])
        all_text_lower = all_text.lower()
        
        # 解析颜色偏好
        for color, keywords in PersonalizationParser.COLOR_KEYWORDS.items():
            if any(keyword in all_text_lower for keyword in keywords):
                result['color_preferences'].append(color)
        
        # 解析品牌偏好
        for brand, keywords in PersonalizationParser.BRAND_KEYWORDS.items():
            if any(keyword in all_text_lower for keyword in keywords):
                # 根据品牌分类到组件
                if brand in ['NVIDIA', 'AMD']:
                    if 'gpu' not in result['brand_preferences']:
                        result['brand_preferences']['gpu'] = []
                    result['brand_preferences']['gpu'].append(brand)
                elif brand in ['Intel', 'AMD']:  # AMD既做CPU又做GPU
                    if 'cpu' not in result['brand_preferences']:
                        result['brand_preferences']['cpu'] = []
                    result['brand_preferences']['cpu'].append(brand)
                else:  # 其他品牌
                    if 'general' not in result['brand_preferences']:
                        result['brand_preferences']['general'] = []
                    result['brand_preferences']['general'].append(brand)
        
        # 解析风格要求
        for style, keywords in PersonalizationParser.STYLE_KEYWORDS.items():
            if any(keyword in all_text_lower for keyword in keywords):
                result['style_requirements'].append(style)
        
        # 特殊功能要求
        if any(kw in all_text_lower for kw in ['wifi', '无线', 'wireless']):
            result['special_features']['wifi'] = True
        if any(kw in all_text_lower for kw in ['模组', '全模组', 'modular']):
            result['special_features']['modularity'] = 'Full'
        
        return result