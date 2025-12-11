"""
AI装机助手兼容性校验模块 (v2.0)
硬件兼容性校验的核心模块，确保所有硬件组合在多个维度上完全兼容
"""

import re
from typing import Dict, List, Tuple, Optional


def parse_tdp_value(tdp_str: str) -> float:
    """解析TDP字符串，提取数字值"""
    if not tdp_str or tdp_str == "null":
        return 0.0
    match = re.search(r'(\d+)', str(tdp_str))
    return float(match.group(1)) if match else 0.0


def parse_supported_sockets(socket_str: str) -> List[str]:
    """解析散热器支持的插槽字符串"""
    if not socket_str or socket_str == "null":
        return []
    # 移除引号并按逗号分割
    cleaned = socket_str.replace('"', '').replace("'", "")
    sockets = [s.strip() for s in cleaned.split(',')]
    return [s for s in sockets if s]  # 过滤空字符串


def parse_height_value(height_value) -> float:
    """解析散热器高度值"""
    if height_value is None or height_value == "null" or height_value == "":
        return 0.0
    try:
        return float(height_value)
    except (ValueError, TypeError):
        return 0.0


def get_form_factor_hierarchy() -> Dict[str, int]:
    """获取主板版型层级关系 ATX > MATX > ITX"""
    return {"ATX": 3, "MATX": 2, "ITX": 1}


class CompatibilityResult:
    """兼容性检查结果"""
    def __init__(self, is_compatible: bool, error_message: str = ""):
        self.is_compatible = is_compatible
        self.error_message = error_message


class CompatibilityChecker:
    """硬件兼容性校验器"""
    
    def __init__(self):
        self.form_factor_hierarchy = get_form_factor_hierarchy()
    
    def check_rule_set_a(self, locked_components: Dict) -> CompatibilityResult:
        """规则集A: 散热与CPU兼容性 (选择散热器后触发)"""
        if "cpu" not in locked_components or "cooler" not in locked_components:
            return CompatibilityResult(True)  # 组件未选择，跳过检查
        
        cpu = locked_components["cpu"]
        cooler = locked_components["cooler"]
        
        # A1: 插槽兼容性检查
        cpu_socket = cpu.get("socket", "")
        supported_sockets_str = cooler.get("supported_sockets", "")
        supported_sockets = parse_supported_sockets(supported_sockets_str)
        
        if cpu_socket not in supported_sockets:
            return CompatibilityResult(
                False, 
                f"散热器插槽不兼容: CPU使用{cpu_socket}插槽，但散热器只支持{supported_sockets}"
            )
        
        # A2: TDP兼容性检查 (硬规则)
        cpu_tdp = parse_tdp_value(cpu.get("tdp_watt", "0"))
        cooler_tdp = cooler.get("tdp_rating_watt", 0.0)
        
        if cooler_tdp < cpu_tdp:
            return CompatibilityResult(
                False,
                f"散热器TDP不足: CPU需要{cpu_tdp}W散热，散热器只能提供{cooler_tdp}W"
            )
        
        return CompatibilityResult(True)
    
    def check_rule_set_b(self, locked_components: Dict) -> CompatibilityResult:
        """规则集B: 平台核心兼容性 (选择主板后触发)"""
        if "motherboard" not in locked_components:
            return CompatibilityResult(True)  # 主板未选择，跳过检查
        
        motherboard = locked_components["motherboard"]
        
        # B1: CPU-主板插槽兼容性
        if "cpu" in locked_components:
            cpu = locked_components["cpu"]
            cpu_socket = cpu.get("socket", "")
            mb_socket = motherboard.get("socket", "")
            
            if cpu_socket != mb_socket:
                return CompatibilityResult(
                    False,
                    f"CPU与主板插槽不兼容: CPU使用{cpu_socket}，主板使用{mb_socket}"
                )
        
        # B2: 内存-主板类型兼容性
        if "ram" in locked_components:
            ram = locked_components["ram"]
            ram_type = ram.get("ram_type", "").strip().upper()
            mb_ram_supported = motherboard.get("ram_type_supported", "").strip().upper()
            
            # 标准化内存类型格式，处理可能的变体
            # DDR4 的变体：DDR4, DDR4-SDRAM, DDDR4
            # DDR5 的变体：DDR5, DDR5-SDRAM, DDDR5
            def normalize_ram_type(ram_type_str):
                if not ram_type_str:
                    return ""
                # 统一转换为大写并去除空格
                normalized = ram_type_str.upper().strip()
                # 提取主要的DDR类型
                if "DDR4" in normalized:
                    return "DDR4"
                elif "DDR5" in normalized:
                    return "DDR5"
                elif "DDR3" in normalized:
                    return "DDR3"
                return normalized
            
            normalized_ram_type = normalize_ram_type(ram_type)
            normalized_mb_supported = normalize_ram_type(mb_ram_supported)
            
            print(f"--- 内存类型兼容性检查 ---")
            print(f"内存类型: '{ram_type}' -> 标准化: '{normalized_ram_type}'")
            print(f"主板支持: '{mb_ram_supported}' -> 标准化: '{normalized_mb_supported}'")
            
            if normalized_ram_type != normalized_mb_supported:
                return CompatibilityResult(
                    False,
                    f"内存与主板类型不兼容: 内存是{normalized_ram_type}，主板支持{normalized_mb_supported}"
                )
        
        return CompatibilityResult(True)
    
    def check_rule_set_c(self, locked_components: Dict) -> CompatibilityResult:
        """规则集C: 物理尺寸兼容性 (选择机箱后触发)"""
        if "case" not in locked_components:
            return CompatibilityResult(True)  # 机箱未选择，跳过检查
        
        case = locked_components["case"]
        
        # C1: 主板版型兼容性
        if "motherboard" in locked_components:
            motherboard = locked_components["motherboard"]
            mb_form_factor = motherboard.get("form_factor", "")
            case_supported_factors = case.get("supported_form_factors", "")
            
            mb_level = self.form_factor_hierarchy.get(mb_form_factor, 0)
            case_level = self.form_factor_hierarchy.get(case_supported_factors, 0)
            
            if case_level < mb_level:
                return CompatibilityResult(
                    False,
                    f"机箱无法容纳主板: 主板是{mb_form_factor}，机箱只支持{case_supported_factors}"
                )
        
        # C2: 显卡长度兼容性
        if "gpu" in locked_components:
            gpu = locked_components["gpu"]
            gpu_length = gpu.get("length_mm", 0.0)
            case_max_gpu_length = case.get("max_gpu_length_mm", 0.0)
            
            if gpu_length > case_max_gpu_length:
                return CompatibilityResult(
                    False,
                    f"显卡太长无法装入机箱: 显卡长度{gpu_length}mm，机箱最大支持{case_max_gpu_length}mm"
                )
        
        # C3: 散热器尺寸兼容性
        if "cooler" in locked_components:
            cooler = locked_components["cooler"]
            cooler_type = cooler.get("type", "")
            
            if cooler_type == "Air":
                # 风冷散热器高度检查
                cooler_height = parse_height_value(cooler.get("height_mm"))
                case_max_height = case.get("max_cpu_cooler_height_mm", 0.0)
                
                if cooler_height > 0 and cooler_height > case_max_height:
                    return CompatibilityResult(
                        False,
                        f"风冷散热器太高: 散热器高度{cooler_height}mm，机箱最大支持{case_max_height}mm"
                    )
            
            elif cooler_type == "AIO":
                # 水冷散热器尺寸检查
                radiator_size = cooler.get("radiator_size_mm", 0.0)
                case_aio_support = case.get("AIO_support", 0.0)
                
                if radiator_size > case_aio_support:
                    return CompatibilityResult(
                        False,
                        f"水冷散热器太大: 冷排尺寸{radiator_size}mm，机箱最大支持{case_aio_support}mm"
                    )
        
        # C4: 电源长度兼容性
        if "psu" in locked_components:
            psu = locked_components["psu"]
            psu_length = psu.get("length_mm", 0.0)
            case_max_psu_length = case.get("max_psu_length_mm", 0.0)
            
            if psu_length > case_max_psu_length:
                return CompatibilityResult(
                    False,
                    f"电源太长无法装入机箱: 电源长度{psu_length}mm，机箱最大支持{case_max_psu_length}mm"
                )
        
        return CompatibilityResult(True)
    
    def check_rule_set_d(self, locked_components: Dict) -> CompatibilityResult:
        """规则集D: 存储接口兼容性 (选择存储后触发)"""
        if "storage" not in locked_components or "motherboard" not in locked_components:
            return CompatibilityResult(True)  # 组件未选择，跳过检查
        
        storage = locked_components["storage"]
        motherboard = locked_components["motherboard"]
        
        # D1: M.2 NVMe SSD 接口兼容性
        if storage.get("type") == "NVMe SSD":
            storage_interface = storage.get("interface", "")
            
            pcie5_slots = motherboard.get("pcie_5_m2_slots", 0.0)
            pcie4_slots = motherboard.get("pcie_4_m2_slots", 0.0)
            pcie3_slots = motherboard.get("pcie_3_m2_slots", 0.0)
            
            if storage_interface == "PCIe 5.0":
                if pcie5_slots <= 0:
                    return CompatibilityResult(
                        False,
                        f"主板没有PCIe 5.0 M.2插槽支持PCIe 5.0 NVMe SSD"
                    )
            
            elif storage_interface == "PCIe 4.0":
                if pcie5_slots <= 0 and pcie4_slots <= 0:
                    return CompatibilityResult(
                        False,
                        f"主板没有PCIe 4.0或更高版本的M.2插槽支持PCIe 4.0 NVMe SSD"
                    )
            
            elif storage_interface == "PCIe 3.0":
                if pcie5_slots <= 0 and pcie4_slots <= 0 and pcie3_slots <= 0:
                    return CompatibilityResult(
                        False,
                        f"主板没有任何M.2插槽支持NVMe SSD"
                    )
        
        return CompatibilityResult(True)
    
    def validate_compatibility(self, locked_components: Dict, trigger_component: str) -> CompatibilityResult:
        """
        根据触发组件执行相应的兼容性检查
        
        Args:
            locked_components: 已选择的组件字典
            trigger_component: 触发检查的组件类型
        
        Returns:
            CompatibilityResult: 兼容性检查结果
        """
        print(f"--- 执行兼容性检查，触发组件: {trigger_component} ---")
        
        # 根据触发组件执行相应的规则集
        if trigger_component == "cooler":
            return self.check_rule_set_a(locked_components)
        
        elif trigger_component == "motherboard":
            return self.check_rule_set_b(locked_components)
        
        elif trigger_component == "ram":
            # 内存选择后也需要检查与主板的兼容性
            return self.check_rule_set_b(locked_components)
        
        elif trigger_component == "case":
            return self.check_rule_set_c(locked_components)
        
        elif trigger_component == "storage":
            return self.check_rule_set_d(locked_components)
        
        else:
            # 其他组件不触发兼容性检查
            return CompatibilityResult(True)
    
    def get_reselection_priority(self, failed_component: str, error_message: str) -> List[str]:
        """
        根据具体的错误信息，确定重选的优先级 (V2.0)
        """
        print(f"--- Analyzing conflict source for error: '{error_message}' ---")
        
        # 规则：返回的列表代表了解决冲突的路径，越靠前的组件越应该被优先重选
        
        if "插槽不兼容" in error_message:
            # CPU/主板/散热器插槽不匹配，这是平台级硬冲突
            if "CPU" in error_message and "主板" in error_message:
                return ["motherboard", "cpu"]
            if "散热器" in error_message and "CPU" in error_message:
                return ["cooler", "cpu"]
        
        if "内存与主板类型不兼容" in error_message:
            # 内存类型（DDR4/DDR5）冲突，根源在主板和内存
            return ["ram", "motherboard"]
            
        if "主板没有PCIe" in error_message or "M.2插槽" in error_message:
            # M.2接口不兼容，根源是主板不支持该规格的SSD
            return ["motherboard", "storage"]

        if "机箱无法容纳主板" in error_message:
            # 主板太大，机箱太小
            return ["case", "motherboard"]
            
        if "显卡太长" in error_message:
            # 显卡太大，机箱太小
            return ["case", "gpu"]

        if "散热器太高" in error_message or "水冷散热器太大" in error_message:
            # 散热器太大，机箱太小
            return ["case", "cooler"]
            
        if "电源太长" in error_message:
            # 电源太大，机箱太小
            return ["case", "psu"]

        # 如果没有匹配到特定规则，默认优先重选导致检查失败的那个组件
        print(f"--- No specific rule matched. Defaulting to reselecting the failed component first. ---")
        return [failed_component, "motherboard", "cpu"]


# 创建全局兼容性检查器实例
compatibility_checker = CompatibilityChecker()