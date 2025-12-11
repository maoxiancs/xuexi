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

# 初始化日志记录配置
try:
    from logger_config import log_langgraph_step, get_session_logger, get_project_logger
    LOGGING_AVAILABLE = True
except ImportError:
    LOGGING_AVAILABLE = False

# Windows 控制台编码修复
import os
if os.name == 'nt':
    os.environ['PYTHONIOENCODING'] = 'utf-8'

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field
from langgraph.prebuilt import ToolNode
from state import GraphState

# 异步依赖
from async_node_operations import get_async_node_manager

# 异步工具导入
from async_tools import async_execute_query, async_get_component_info, async_find_all_possible_upgrades, get_async_thinking_llm

class UpgradeSelection(BaseModel):
    """升级选择的格式，用于约束LLM只选择升级项而不重建配置"""
    selected_upgrades: dict = Field(description="选择的升级项，格式为 {component_type: upgrade_info_or_null}")
    total_upgrade_cost: float = Field(description="所选升级项的总花费")
    reasoning: str = Field(description="升级选择的理由和权衡说明")

# 预算规划：本文件内提供异步实现，无外部强依赖


class AsyncEnhancedNodeProcessor:
    """异步增强节点处理器，负责在 LangGraph 中执行高阶节点逻辑。"""

    # 对齐 nodes.py:24-28 的标签映射
    LABEL_MAPPING = {
        'gpu': 'GPU', 'cpu': 'CPU', 'motherboard': 'Motherboard',
        'ram': 'Ram', 'storage': 'Storage', 'case': 'Case',
        'cooler': 'Cooler', 'psu': 'PowerSupply', 'ssd': 'Storage'
    }

    @staticmethod
    def get_component_field(component: Optional[dict], field_name: str):
        """鲁棒的组件字段访问函数，确保兼容不同的数据字段命名。"""
        if not component or not isinstance(component, dict):
            return None

        # 字段名映射表：逻辑字段名 -> 实际数据库字段名的候选列表
        field_mappings = {
            'name': ['name', 'model', 'series'],
            'wifi': ['WIFI', 'wifi'],
            'model': ['model', 'name'],
            'series': ['series'],
            'brand': ['brand'],
            'price': ['price'],
            'socket': ['socket'],
            'ram_type': ['ram_type'],
            'form_factor': ['form_factor'],
            'tdp_watt': ['tdp_watt'],
            'length_mm': ['length_mm'],
            'supported_sockets': ['supported_sockets'],
            'type': ['type'],
            'wattage': ['wattage'],
            'modularity': ['modularity'],
            'vram_size_gb': ['vram_size_gb'],
            'chip': ['chip'],
            'capacity_gb': ['capacity_gb'],
            'interface': ['interface'],
            'ram_type_supported': ['ram_type_supported'],
            'supported_form_factors': ['supported_form_factors'],
        }

        candidates = field_mappings.get(field_name, [field_name])
        for candidate in candidates:
            if candidate in component:
                value = component[candidate]
                if value is not None and value != '':
                    return value

        if field_name == 'wifi':
            return '未知'

        return None
    def _debug_log_method_presence(self, where: str):
        try:
            mod = sys.modules.get(self.__class__.__module__)
            mod_file = getattr(mod, '__file__', None)
        except Exception:
            mod_file = None
        print(f"[DEBUG] {where} | cls={self.__class__.__name__} module={self.__class__.__module__} file={mod_file}")
        for name in ['_build_snapshot_prompt_section_clean', '_build_snapshot_prompt_section', '_build_snapshot_prompt_section_fixed']:
            attr = getattr(self, name, None)
            try:
                lineno = getattr(attr, '__code__', None).co_firstlineno if attr else None
            except Exception:
                lineno = None
            print(f"[DEBUG] method {name}: exists={attr is not None} callable={callable(attr)} lineno={lineno}")


    def __init__(self):
        self.async_manager = get_async_node_manager()
        self.performance_stats: Dict[str, List[dict]] = {}
        self.budget_tolerance = 0.15

        # 机箱兼容性排序配置
        self._case_compatibility_config = {
            'enable_compatibility_sorting': True,
            'cooler_compatibility_weight': 0.5,
            'expansion_capability_weight': 0.3,
            'price_reasonableness_weight': 0.2,
            'debug_compatibility_scoring': False,
            'fallback_to_price_sorting': True,
        }

        # 初始化异步兼容性检查和回溯处理器
        try:
            from async_backtrack_handler import create_async_backtrack_handler
            from async_compatibility_checker import create_async_compatibility_checker
            self.backtrack_handler = create_async_backtrack_handler(self.async_manager)
            self.compatibility_checker = create_async_compatibility_checker(self.async_manager)
        except ImportError as e:
            print(f"警告 异步回溯/兼容性模块加载失败: {e}")
            self.backtrack_handler = None
            self.compatibility_checker = None

    def _safe_float(self, value, default: float = 0.0) -> float:
        """
        安全的浮点数转换，处理各种异常情况
        """
        if value is None or value == '':
            return default

        try:
            # 处理字符串中的数字提取
            if isinstance(value, str):
                # 提取数字部分 (如 "165mm" -> 165.0)
                import re
                match = re.search(r'(\d+(?:\.\d+)?)', value)
                if match:
                    return float(match.group(1))
                return default

            return float(value)
        except (ValueError, TypeError):
            return default

    def _normalize_compatibility_score(self, score: float) -> float:
        """
        规范化兼容性得分到合理范围
        """
        # 确保得分在0-100范围内
        return max(0.0, min(100.0, score))

    def _is_debug_mode(self) -> bool:
        """检查是否启用调试模式"""
        return self._case_compatibility_config.get('debug_compatibility_scoring', False)

    def _calculate_case_compatibility_score_data_driven(self, case_component: dict) -> float:
        """
        基于实际数据库数据优化的机箱兼容性评分算法
        去掉120水冷支持，起步240水冷
        """
        try:
            if not isinstance(case_component, dict):
                print(f"警告 机箱组件数据类型异常: {type(case_component)}")
                return 50.0  # 中等得分

            weights = self._case_compatibility_config

            # 1. 散热器兼容性评分 (基于实际数据分布优化)
            cooler_score = 0
            try:
                # 1.1 风冷散热器高度支持 (基于实际数据重新分级)
                max_cooler_height = self._safe_float(case_component.get('max_cpu_cooler_height_mm'), 0)

                if max_cooler_height >= 190:      # 顶级支持 (华硕GR701/GX601S级别)
                    cooler_score += 60
                elif max_cooler_height >= 180:   # 高级支持 (乔思伯D300, 瓦尔基里VK03级别)
                    cooler_score += 50
                elif max_cooler_height >= 170:   # 良好支持 (覆盖165mm双塔散热器)
                    cooler_score += 40
                elif max_cooler_height >= 165:   # 基础支持 (勉强支持165mm散热器)
                    cooler_score += 25
                elif max_cooler_height >= 160:   # 有限支持 (只支持160mm以下)
                    cooler_score += 15
                elif max_cooler_height > 0:      # 最低支持
                    cooler_score += 5

                # 1.2 AIO散热器支持 (去掉120水冷，240水冷起步)
                aio_support = self._safe_float(case_component.get('AIO_support'), 0)

                if aio_support >= 420:           # 顶级AIO支持 (华硕GR701级别)
                    cooler_score += 40
                elif aio_support >= 360:        # 高级AIO支持 (360mm主流)
                    cooler_score += 35
                elif aio_support >= 240:        # 基础AIO支持 (240mm起步，去掉120mm)
                    cooler_score += 25
                # 不支持AIO或小于240mm不扣分，风冷也是选择

                # 防止散热器得分过高
                cooler_score = min(cooler_score, 100)

            except Exception as e:
                print(f"警告 散热器兼容性评分计算异常: {e}")
                cooler_score = 30  # 保守得分

            # 2. 扩展性评分 (基于实际数据调整)
            expansion_score = 0
            try:
                # 2.1 显卡长度支持 (基于实际分布)
                max_gpu_length = self._safe_float(case_component.get('max_gpu_length_mm'), 0)

                if max_gpu_length >= 450:       # 超长显卡支持 (乔思伯D400级别)
                    expansion_score += 50
                elif max_gpu_length >= 400:     # 长显卡支持 (华硕GT502级别)
                    expansion_score += 40
                elif max_gpu_length >= 350:     # 标准显卡支持 (乔思伯Z20级别)
                    expansion_score += 30
                elif max_gpu_length >= 300:     # 基础显卡支持
                    expansion_score += 20
                elif max_gpu_length > 0:        # 最低支持
                    expansion_score += 10

                # 2.2 电源长度支持 (基于实际分布)
                max_psu_length = self._safe_float(case_component.get('max_psu_length_mm'), 0)

                if max_psu_length >= 240:       # 超长电源支持 (华硕GR701级别)
                    expansion_score += 50
                elif max_psu_length >= 200:     # 长电源支持 (乔思伯D400级别)
                    expansion_score += 35
                elif max_psu_length >= 160:     # 标准电源支持 (乔思伯D300级别)
                    expansion_score += 25
                elif max_psu_length >= 140:     # 基础电源支持 (乔思伯Z20级别)
                    expansion_score += 15
                elif max_psu_length > 0:        # 最低支持
                    expansion_score += 5

                expansion_score = min(expansion_score, 100)

            except Exception as e:
                print(f"警告 扩展性评分计算异常: {e}")
                expansion_score = 30

            # 3. 价格合理性评分 (基于实际价格分布)
            price_score = 50  # 默认中等得分
            try:
                price = self._safe_float(case_component.get('price'), 500)

                # 防止异常价格
                if price <= 0 or price > 5000:
                    print(f"警告 机箱价格异常: ¥{price}")
                    price_score = 30
                else:
                    # 价格评分曲线 (基于实际价格分布)
                    if price <= 300:              # 入门级性价比 (乔思伯D41级别)
                        price_score = 100
                    elif price <= 500:            # 主流性价比 (瓦尔基里VK03级别)
                        price_score = 85
                    elif price <= 800:            # 中端合理价位 (联力L217级别)
                        price_score = 70
                    elif price <= 1200:           # 中高端价位 (华硕GT502级别)
                        price_score = 55
                    elif price <= 2000:           # 高端价位 (华硕GX601S级别)
                        price_score = 40
                    else:                         # 超高端价位 (华硕GR701级别)
                        price_score = 25

            except Exception as e:
                print(f"警告 价格评分计算异常: {e}")
                price_score = 30

            # 4. 综合得分计算 (带权重规范化)
            try:
                total_weight = (weights['cooler_compatibility_weight'] +
                              weights['expansion_capability_weight'] +
                              weights['price_reasonableness_weight'])

                if total_weight <= 0:
                    print("警告 权重总和异常，使用默认权重")
                    total_weight = 1.0
                    weights = {
                        'cooler_compatibility_weight': 0.5,
                        'expansion_capability_weight': 0.3,
                        'price_reasonableness_weight': 0.2
                    }

                # 归一化权重
                normalized_weights = {k: v/total_weight for k, v in weights.items()}

                total_score = (cooler_score * normalized_weights['cooler_compatibility_weight'] +
                              expansion_score * normalized_weights['expansion_capability_weight'] +
                              price_score * normalized_weights['price_reasonableness_weight'])

                final_score = self._normalize_compatibility_score(total_score)

                # 调试输出 (可配置)
                if self._is_debug_mode():
                    case_name = case_component.get('name', 'Unknown')
                    height = max_cooler_height
                    aio = aio_support
                    print(f"🔧 兼容性评分 [{case_name}]: 散热器({cooler_score:.1f}, H{height}mm/AIO{aio}mm) + 扩展性({expansion_score:.1f}) + 价格({price_score:.1f}) = {final_score:.1f}")

                return final_score

            except Exception as e:
                print(f"警告 综合得分计算异常: {e}")
                return 50.0

        except Exception as e:
            print(f"❌ 机箱兼容性评分计算致命异常: {e}")
            return 50.0  # 兜底得分

    def _create_compatibility_matrix(self) -> dict:
        """
        创建散热器-机箱兼容性矩阵，用于预测兼容性成功率
        基于实际数据库数据优化
        """
        return {
            # 机箱高度 -> 可兼容的散热器TDP等级
            190: {'max_tdp': 300, 'cooler_types': ['顶级双塔', '360mm AIO'], 'success_rate': 0.95},
            180: {'max_tdp': 290, 'cooler_types': ['高端双塔', '360mm AIO'], 'success_rate': 0.90},
            175: {'max_tdp': 290, 'cooler_types': ['双塔', '240mm AIO'], 'success_rate': 0.85},
            170: {'max_tdp': 260, 'cooler_types': ['双塔', '240mm AIO'], 'success_rate': 0.80},
            165: {'max_tdp': 260, 'cooler_types': ['标准双塔', '240mm AIO'], 'success_rate': 0.70},
            164: {'max_tdp': 260, 'cooler_types': ['紧凑双塔', 'AIO'], 'success_rate': 0.60},  # 关键瓶颈
            160: {'max_tdp': 200, 'cooler_types': ['单塔', 'AIO'], 'success_rate': 0.80},
        }

    def _predict_cooler_compatibility_success_rate(self, case_component: dict) -> float:
        """
        基于机箱参数预测散热器选择成功率
        """
        try:
            compatibility_matrix = self._create_compatibility_matrix()

            max_height = self._safe_float(case_component.get('max_cpu_cooler_height_mm'), 0)
            aio_support = self._safe_float(case_component.get('AIO_support'), 0)

            # 找到最接近的兼容性等级
            success_rate = 0.5  # 默认成功率

            for height_threshold in sorted(compatibility_matrix.keys(), reverse=True):
                if max_height >= height_threshold:
                    success_rate = compatibility_matrix[height_threshold]['success_rate']
                    break

            # AIO支持加成 (只考虑240mm以上)
            if aio_support >= 240:
                success_rate += 0.1  # AIO提供备选方案

            return min(success_rate, 1.0)

        except Exception as e:
            print(f"警告 兼容性成功率预测失败: {e}")
            return 0.5

    def _sort_cases_by_compatibility_optimized(self, candidates: list, component_type: str) -> list:
        """
        优化版机箱兼容性排序，重点解决散热器兼容性问题
        去掉120水冷支持，240水冷起步评分
        """
        if component_type != 'case':
            # 非机箱组件保持原有价格排序
            return sorted(candidates, key=lambda x: self._safe_float(x.get('price', 0)))

        try:
            if not self._case_compatibility_config.get('enable_compatibility_sorting', True):
                print("ℹ️ 兼容性排序已禁用，使用价格排序")
                return sorted(candidates, key=lambda x: self._safe_float(x.get('price', 0)))

            print(f"🎯 开始优化版机箱兼容性排序，候选数量: {len(candidates)}")

            # 为每个机箱计算综合评分
            scored_candidates = []
            failed_count = 0

            for candidate in candidates:
                try:
                    if not isinstance(candidate, dict):
                        print(f"警告 候选项数据类型异常: {type(candidate)}")
                        continue

                    # 基础兼容性评分
                    base_score = self._calculate_case_compatibility_score_data_driven(candidate)

                    # 散热器兼容性成功率预测
                    success_rate = self._predict_cooler_compatibility_success_rate(candidate)

                    # 综合评分：基础分数 × 成功率权重
                    final_score = base_score * (0.7 + 0.3 * success_rate)

                    scored_candidates.append((candidate, final_score, success_rate))

                    if self._is_debug_mode():
                        name = candidate.get('name', 'Unknown')
                        height = self._safe_float(candidate.get('max_cpu_cooler_height_mm'), 0)
                        print(f"  📊 {name}: 基础{base_score:.1f} × 成功率{success_rate:.2f} = {final_score:.1f} (H{height}mm)")

                except Exception as e:
                    print(f"警告 候选项评分失败: {e}")
                    failed_count += 1
                    # 失败的候选也要保留，给予中等得分
                    scored_candidates.append((candidate, 50.0, 0.5))

            if failed_count > 0:
                print(f"⚠️ {failed_count}/{len(candidates)} 个候选项评分失败")

            # 验证评分结果
            if not scored_candidates:
                print("❌ 所有候选项评分失败，回退到价格排序")
                if self._case_compatibility_config.get('fallback_to_price_sorting', True):
                    return sorted(candidates, key=lambda x: self._safe_float(x.get('price', 0)))
                return candidates

            # 按综合评分降序排序 (得分高的优先)
            try:
                sorted_scored = sorted(scored_candidates, key=lambda x: x[1], reverse=True)

                # 输出排序结果
                if self._is_debug_mode() and len(sorted_scored) > 0:
                    print("🏆 优化版兼容性排序结果:")
                    for i, (candidate, score, success_rate) in enumerate(sorted_scored[:5], 1):
                        name = candidate.get('name', f'候选{i}')
                        price = self._safe_float(candidate.get('price', 0))
                        height = self._safe_float(candidate.get('max_cpu_cooler_height_mm'), 0)
                        print(f"  {i}. {name} - 评分:{score:.1f} - 成功率:{success_rate:.2f} - 价格:¥{price:.0f} - 高度:{height}mm")

                return [candidate for candidate, score, success_rate in sorted_scored]

            except Exception as e:
                print(f"❌ 排序过程失败: {e}")
                if self._case_compatibility_config.get('fallback_to_price_sorting', True):
                    print("回退到价格排序")
                    return sorted(candidates, key=lambda x: self._safe_float(x.get('price', 0)))
                return candidates

        except Exception as e:
            print(f"❌ 机箱兼容性排序致命异常: {e}")
            # 最后的兜底机制
            try:
                return sorted(candidates, key=lambda x: self._safe_float(x.get('price', 0)))
            except Exception as e2:
                print(f"❌ 价格排序也失败: {e2}")
                return candidates  # 原样返回

    def set_case_compatibility_config(self, **kwargs):
        """动态配置兼容性排序参数"""
        for key, value in kwargs.items():
            if key in self._case_compatibility_config:
                old_value = self._case_compatibility_config[key]
                self._case_compatibility_config[key] = value
                print(f"✅ 兼容性配置更新: {key} = {value} (旧值: {old_value})")
            else:
                print(f"⚠️ 未知配置项: {key}")

    def get_case_compatibility_config(self) -> dict:
        """获取当前兼容性配置"""
        return self._case_compatibility_config.copy()

    def enable_debug_mode(self, enable: bool = True):
        """快速开启/关闭调试模式"""
        self._case_compatibility_config['debug_compatibility_scoring'] = enable
        status = "开启" if enable else "关闭"
        print(f"🐛 调试模式已{status}")

    def disable_case_compatibility_sorting(self):
        """快速禁用兼容性排序（出现问题时使用）"""
        self._case_compatibility_config['enable_compatibility_sorting'] = False
        print("❌ 机箱兼容性排序已禁用，回退到价格排序")

    def enable_case_compatibility_sorting(self):
        """重新开启兼容性排序"""
        self._case_compatibility_config['enable_compatibility_sorting'] = True
        print("✅ 机箱兼容性排序已开启")

    def _compute_budget_window(self, component_type: str, state: GraphState, tolerance: Optional[float] = None):
        # Align allowed_max with sync logic: only constrain by remaining budget (no extra tolerance).
        budget_info = (state.get('component_budgets', {}) or {}).get(component_type, {}) or {}
        min_bound = budget_info.get('min')
        ideal = budget_info.get('ideal')
        numeric_values = [v for v in (ideal, min_bound) if isinstance(v, (int, float))]
        baseline = max(numeric_values) if numeric_values else None
        remaining_budget = state.get('remaining_budget')
        allowed_max = remaining_budget if isinstance(remaining_budget, (int, float)) else None
        if not isinstance(min_bound, (int, float)):
            min_bound = 0.0
        return float(min_bound or 0.0), (float(allowed_max) if allowed_max is not None else None), baseline

    def _normalize_form_factor(self, value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        normalized = str(value).upper()
        if 'ITX' in normalized:
            return 'ITX'
        if 'MATX' in normalized or 'MICRO' in normalized or 'M-ATX' in normalized:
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

    # 本地实现：合并个性化数据（对齐同步版逻辑），避免外部导入失败
    def merge_personalization_data(self, llm_analyzed: dict, frontend_data: dict) -> dict:
        try:
            print("[MERGE] 执行个性化数据智能合并...")
            merged = (llm_analyzed or {}).copy()
            # 检查 LLM 是否已有组件特定颜色需求
            has_component_specific_color = False
            comp_prefs = merged.get('component_preferences') or {}
            if isinstance(comp_prefs, dict):
                for comp_name, prefs in comp_prefs.items():
                    if isinstance(prefs, dict) and prefs.get('color'):
                        has_component_specific_color = True
                        print(f"  - 检测到组件特定颜色需求: {comp_name} -> {prefs.get('color')}")
            # 颜色补充
            if not has_component_specific_color and not merged.get('color_preferences'):
                frontend_color = None
                if isinstance(frontend_data, dict):
                    if isinstance(frontend_data.get('color'), str):
                        frontend_color = frontend_data.get('color')
                    elif isinstance(frontend_data.get('color_preferences'), list) and frontend_data['color_preferences']:
                        frontend_color = frontend_data['color_preferences'][0]
                if frontend_color:
                    no_limit_terms = {'不限', '任意颜色', '无所谓', '随意', '任意', '不指定'}
                    if frontend_color in no_limit_terms:
                        print(f"  - 前端颜色偏好 '{frontend_color}' 表示无限制，跳过颜色约束")
                    else:
                        merged['color_preferences'] = [frontend_color]
                        print(f"  - 补充全局颜色偏好: {merged['color_preferences']}")
            elif has_component_specific_color:
                print("  - LLM已识别组件特定颜色需求，跳过全局颜色补充")
            # 品牌
            if not merged.get('brand_preferences') and isinstance(frontend_data, dict):
                br = frontend_data.get('brand_requirements')
                if isinstance(br, dict) and br:
                    merged['brand_preferences'] = br
                    print(f"  - 补充品牌偏好: {merged['brand_preferences']}")
            # 风格
            if not merged.get('style_requirements') and isinstance(frontend_data, dict):
                st = frontend_data.get('style')
                if st:
                    merged['style_requirements'] = st
                    print(f"  - 补充风格要求: {merged['style_requirements']}")
            # 特殊功能
            if not merged.get('special_features') and isinstance(frontend_data, dict):
                sf = frontend_data.get('special_features')
                if sf:
                    merged['special_features'] = sf
                    print(f"  - 补充特殊功能: {merged['special_features']}")
            # 版型偏好合并
            if isinstance(frontend_data, dict) and frontend_data.get('form_factor_preferences'):
                merged_ff = (merged.get('form_factor_preferences') or {}).copy()
                prefs = frontend_data['form_factor_preferences']
                if isinstance(prefs, dict):
                    for comp, value in prefs.items():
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
            # 将样式中的“小机箱/ITX”偏好映射为板型偏好（case/motherboard）
                print(f"  - ITX样式到板型偏好映射出错: {_e_ff}")
            print("[MERGE] 个性化数据合并完成")
            return merged
        except Exception as e:
            print(f"警告 个性化数据合并异常: {e}")
            return llm_analyzed or {}
    async def _async_analyze_personalization(
            self,
            preferences: Optional[List[str]],
            detailed_use_case: str,
            existing_personalization: dict,
            state: GraphState
        ) -> dict:
            """异步分析用户个性化需求，对齐同步版 analyze_personalization"""
            try:
                from async_smart_personalization_analyzer import AsyncSmartPersonalizationAnalyzer
                # use local merge_personalization_data
            except ImportError as exc:
                print(f"警告 无法加载个性化分析依赖: {exc}")
                return existing_personalization or {}
    
            analyzer = AsyncSmartPersonalizationAnalyzer(self.async_manager)
            required_components = state.get("required_components")
            if required_components is None:
                required_components = ["gpu", "cpu", "motherboard", "ram", "storage", "psu", "cooler", "case"]
    
            # 将前端样式(style_requirements/style)纳入 LLM 偏好分析输入，确保 ITX/小机箱等能被分析到
            extra_tokens = []
            if isinstance(existing_personalization, dict):
                _styles = existing_personalization.get('style_requirements') or existing_personalization.get('style') or []
                if isinstance(_styles, list):
                    extra_tokens.extend([str(x) for x in _styles if x])
                elif isinstance(_styles, str) and _styles.strip():
                    extra_tokens.append(_styles.strip())
            all_preferences = list(preferences or []) + extra_tokens
            if detailed_use_case:
                all_preferences.append(detailed_use_case)
    
            print("--- 正在异步分析个性化需求 ---")
            try:
                analyzed = await analyzer.analyze_preferences(all_preferences, detailed_use_case or "", required_components)
            except Exception as exc:
                print(f"警告 个性化分析失败: {exc}")
                return existing_personalization or {}
    
            analyzed = analyzed or {}
    
            if existing_personalization:
                print(f"警告 检测到前端个性化数据: {existing_personalization}")
                print(f"警告 LLM分析结果: {analyzed}")
                merged = self.merge_personalization_data(analyzed, existing_personalization)
                print(f"警告 合并后个性化需求: {merged}")
                return merged
    
            print(f"警告 LLM分析的个性化需求: {analyzed}")
            return analyzed
    
    async def _async_initiate_backtracking(self, state: GraphState, failed_component: str, budget_deficit: float = 0) -> GraphState:
        """异步回溯调度，对齐同步 initiate_backtracking"""
        if not self.backtrack_handler:
            from async_backtrack_handler import create_safe_failure_state
            print("警告 异步回溯处理器未初始化，返回安全状态")
            return create_safe_failure_state(state, "回溯处理器不可用")

        try:
            return await self.backtrack_handler.async_initiate_backtracking(state, failed_component, budget_deficit)
        except Exception as exc:
            from async_backtrack_handler import create_safe_failure_state
            print(f"警告 异步回溯执行失败: {exc}")
            return create_safe_failure_state(state, f"Async backtracking failed: {exc}")

    def _start_timing(self, operation: str) -> float:
        """开始记录性能统计。"""
        return time.time()

    def _end_timing(self, operation: str, start_time: float, success: bool = True):
        """结束性能统计并记录结果。"""
        duration = time.time() - start_time
        self.performance_stats.setdefault(operation, []).append({
            'duration': duration,
            'success': success,
            'timestamp': datetime.now().isoformat()
        })

    def get_performance_summary(self) -> Dict:
        """返回每个操作的性能统计摘要。"""
        summary: Dict[str, dict] = {}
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
        ?(V3: ) - 
        nodes.py:2809plan_node?00%
        """
        start_time = self._start_timing('async_plan_node')

        # ?
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_plan_node:START", state, "INFO")

        try:
            print("--- 运行增强版规划节点（V3：个性化感知） ---")
            if LOGGING_AVAILABLE:
                logger = get_project_logger("LangGraphFlow")
                logger.info("--- 运行增强版规划节点（V3：个性化感知） ---")

            # 
            constraints = []

            # ===  A:  ===
            # ?
            if "budget" in state and "purpose" in state:
                budget = state["budget"]
                purpose = state["purpose"]
                preferences = state.get("preferences", [])
                detailed_use_case = state.get("detailed_use_case", "")

                print(f"使用结构化输入: budget={budget}, purpose={purpose}, preferences={preferences}")

                # 
                existing_personalization = state.get("personalization_data", {})

                if preferences or detailed_use_case or existing_personalization:
                        personalization_data = await self._async_analyze_personalization(
                        preferences, detailed_use_case, existing_personalization, state
                    )
                else:
                    personalization_data = existing_personalization
                    print(f"警告 合并后个性化需求: {personalization_data}")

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
                print(f"警告 合并后个性化需求: {personalization_data}")
                print(f": {analysis}")

            required_components = state.get("required_components", None)

            # ===  1: ?===
            all_components = ["cpu", "motherboard", "gpu", "ram", "storage", "psu", "cooler", "case"]
            if required_components is None:
                required_components = all_components

            price_info = await self._async_get_real_time_component_prices(required_components)
            bedrock_costs = {comp: price_info[comp]['min_price'] for comp in required_components if comp in price_info and price_info[comp]['count'] > 0}

            # ===  1.5: ?===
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
                    print(f"警告 L3诊断执行失败: {e}")
                    state["has_personalization"] = False
            else:
                state["has_personalization"] = False

            # ===  2: ?===
            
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
            print(f"   - 基石总价 (最低配成本): ¥{bedrock_total_cost:,.0f}")
            print(f"   - 可优化预算 (用于性能提升): ¥{discretionary_budget:,.0f}")
            print(f"   - 基石总价 (最低配成本): ¥{bedrock_total_cost:,.0f}")
            print(f"   - 可优化预算 (用于性能提升): ¥{discretionary_budget:,.0f}")

            # 
            if discretionary_budget < 0:
                shortage = abs(discretionary_budget)
                return await self._async_handle_budget_shortage(
                    state, budget, bedrock_total_cost, shortage, personalization_data
                )

            # ===  3: AI"" ===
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

                # AI预算师完成，无需记录reasoning
            except Exception as e:
                print(f"警告 AI预算策略师调用失败: {e}")
                # Fallback: AI
                num_components = len(required_components)
                avg_ratio = 1.0 / num_components if num_components > 0 else 0
                ai_discretionary_plan = {
                    "discretionary_budgets_ratio": {comp: avg_ratio for comp in required_components},
                    "platform_recommendation": "AUTO"  # 将由AI根据预算计算决定
                }

            # ===  4: AI?===
            
            # ai_discretionary_plan
            if "component_budgets_ratio" in ai_discretionary_plan and "discretionary_budgets_ratio" not in ai_discretionary_plan:
                ai_discretionary_plan["discretionary_budgets_ratio"] = ai_discretionary_plan["component_budgets_ratio"]

            # AI?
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

            # ===  5: ?===
            
            component_budgets = await self._async_validate_and_rebalance_budgets(
                component_budgets, bedrock_costs, required_components, budget
            )

            # ===  ===
            component_plan = [comp for comp, budget_info in component_budgets.items() if budget_info['ideal'] > 0]

            # 中文日志：组件预算规划
            print("\n=== 组件预算规划（ideal = 基石 + 可优化）===")
            if LOGGING_AVAILABLE:
                logger = get_project_logger("LangGraphFlow")
                logger.info("=== 组件预算规划（ideal = 基石 + 可优化）===")
            for comp, budgets in component_budgets.items():
                budget_line = f"   - {comp}: {budgets['ideal']:,.0f} ( {bedrock_costs.get(comp, 0):,.0f} +  {budgets['ideal'] - bedrock_costs.get(comp, 0):,.0f})"
                print(budget_line)
                if LOGGING_AVAILABLE:
                    logger.info(budget_line)

            state.update({
                "component_plan": component_plan,
                "component_budgets": component_budgets,
                "total_budget": budget,
                "remaining_budget": budget,
                "current_spent": 0.0,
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
            print(f"❌ 执行失败: {e}")
            print("警告 执行最终诊断...")
            self._end_timing('async_plan_node', start_time, False)


            # ?- ?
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
                    "error_logs": [f"plan_node? {str(e)}"],
                    "final_explanation": "?"
                })

                return state

            except Exception as recovery_error:
                print(f"警告 ? {recovery_error}")
                #
                state["component_plan"] = ["cpu", "gpu", "ram", "storage"]  #
                state["current_step_index"] = 0
                state["next_step"] = "finish"
                state["final_explanation"] = "?"
                return state
    
    async def async_cypher_generation_node(self, state: GraphState):
        """
        Cypher
        nodes.py:3141cypher_generation_node
        """
        start_time = self._start_timing('async_cypher_generation_node')

        # ?
        if LOGGING_AVAILABLE:
            component_type = state["component_plan"][state.get("current_step_index", 0)]
            log_langgraph_step(f"async_cypher_generation_node:START", {
                "component_type": component_type,
                "current_step_index": state.get("current_step_index", 0),
                "remaining_budget": state.get("remaining_budget", 0)
            }, "INFO")
            print("--- 生成 Cypher 查询 ---")
        try:
            print("--- 生成 Cypher ---")

            component_type = state["component_plan"][state["current_step_index"]]
            label = self.LABEL_MAPPING.get(component_type)

            # ?
            budget_info = state["component_budgets"][component_type]
            retry_count = state.get("retry_attempts", 0)

            # AIGPU
            purpose = state.get("purpose", "general")

            #
            min_budget, max_budget, range_desc = await self._async_calculate_budget_range(
                component_type, budget_info, retry_count, purpose
            )
            sort_order, mode_desc = self._determine_sort_strategy(state)

            #
            print(f"--- 预算信息 {component_type.upper()}: 理想 ¥{int(budget_info['ideal']):,} (范围: ¥{int(min_budget):,} - ¥{int(max_budget):,}){range_desc}{mode_desc} ---")

            # 添加logger输出到session日志
            if LOGGING_AVAILABLE:
                logger = get_project_logger("LangGraphFlow")
                logger.info(f"💰 预算规划 | {component_type.upper()} | 理想: ¥{int(budget_info['ideal']):,} | 范围: ¥{int(min_budget):,} - ¥{int(max_budget):,} | 策略: {range_desc}{mode_desc}")

            # ?
            min_budget, max_budget = await self._async_budget_sanity_check(
                component_type, min_budget, max_budget, state
            )

            # ?
            query = await self._async_build_context_aware_query(
                component_type, label, min_budget, max_budget, state, purpose, sort_order
            )

            print(f"查询 {label}: {query}")

            # 添加logger输出到session日志（查询语句）
            if LOGGING_AVAILABLE:
                logger = get_project_logger("LangGraphFlow")
                logger.info(f"🔍 Cypher查询生成 | {label}")
                logger.info(f"   查询语句: {query[:200]}{'...' if len(query) > 200 else ''}")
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
            print(f"警告 Cypher: {e}")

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
        Cypher
        ?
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
            ai_message = AIMessage(content="", tool_calls=tool_calls)
            state["messages"] = [ai_message]

            state["error_recovery"] = f"Cypher生成失败: {error_msg}"

            print(f"警告 使用回退查询（放宽预算范围）")
            return state

        except Exception as fallback_error:
            print(f"警告 回退查询执行异常: {fallback_error}")
            # ?
            state["query_results"] = []
            state["current_query"] = ""
            state["error_recovery"] = f"回退失败: {error_msg} -> {fallback_error}"
            return state

    async def async_results_processing_node(self, state: GraphState):
        """
        ?
        nodes.py:3467results_processing_node
        """
        start_time = self._start_timing('async_results_processing_node')

        # ?
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_results_processing_node:START", {
                "current_step_index": state.get("current_step_index"),
                "component_plan": state.get("component_plan"),
                "current_spent": state.get("current_spent"),
                "remaining_budget": state.get("remaining_budget"),
                "message_count": len(state.get("messages", []))
            }, "INFO")

        try:
            print("--- 结果处理开始 ---")
            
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
            # 将 [{'n': {...}}, ...] 格式转换为 [{...}, ...] 格式
            if results and isinstance(results, list) and len(results) > 0:
                if isinstance(results[0], dict) and 'n' in results[0] and 'error' not in results[0]:
                    print(f"[ASYNC FORMAT] 检测到Neo4j节点格式，正在转换 {len(results)} 条记录")
                    results = [item['n'] for item in results if 'n' in item and item['n']]
                    print(f"[ASYNC FORMAT] 格式转换完成，现有 {len(results)} 条有效记录")

            state["messages"] = []
            component_type = state["component_plan"][state["current_step_index"]]

            if not results:
                print(f"查询 {component_type} 选择失败")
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
                print(f"❌ 数据库查询错误 {component_type} : {error_message}")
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
            
            # ?
            compatibility_result = await self._async_compatibility_check(component_type, results, state)
            
            if not compatibility_result["compatible"]:
                print(f"警告 兼容性检查失败：{compatibility_result['reason']}")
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
                print(f"❌ 未找到合适的{component_type}")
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
                total_budget = state.get("total_budget", 0)
                print(f"警告 当前支出 ¥{state['current_spent']:.0f} 已超过总预算 ¥{total_budget:,.0f}")

            state["current_step_index"] += 1
            state["retry_attempts"] = 0
            state["candidate_lists"][component_type] = results[:5]

            total_budget = state.get("total_budget", 0)
            full_name = f"{selected_component.get('brand', '')} {selected_component.get('name', '') or selected_component.get('model', '')}".strip()
            print(f"成功 成功选定 {component_type.upper()}: {full_name} - ¥{price}")
            print(f"   剩余预算: ¥{state['remaining_budget']:.0f} / 总预算 ¥{total_budget:,.0f}")

            state["next_step"] = "continue"

            # 添加logger输出到session日志
            if LOGGING_AVAILABLE:
                logger = get_project_logger("LangGraphFlow")
                logger.info("=" * 80)
                logger.info(f"✅ 组件选择成功 | {component_type.upper()}")
                logger.info(f"   组件名称: {full_name}")
                logger.info(f"   组件价格: ¥{price:,.0f}")
                logger.info(f"   剩余预算: ¥{state['remaining_budget']:,.0f}")
                logger.info(f"   当前支出: ¥{state['current_spent']:,.0f} / 总预算 ¥{total_budget:,.0f}")
                logger.info(f"   预算使用率: {(state['current_spent']/total_budget*100):.1f}%")
                logger.info("=" * 80)

                log_langgraph_step("async_results_processing_node:COMPLETE", {
                    "result": "success",
                    "component_type": component_type,
                    "selected_component": full_name,
                    "price": price,
                    "next_step": state.get("next_step"),
                    "remaining_budget": state.get("remaining_budget"),
                    "current_spent": state.get("current_spent")
                }, "INFO")

            self._end_timing('async_results_processing_node', start_time, True)
            return state
            
        except Exception as e:
            print(f"❌ 执行失败: {e}")
            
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
        ?
        nodes.py:4195should_continue_node
        """
        start_time = self._start_timing('async_should_continue_node')

        # ?
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_should_continue_node:START", {
                "current_step_index": state.get("current_step_index"),
                "component_plan_length": len(state.get("component_plan", [])),
                "component_plan": state.get("component_plan"),
                "current_spent": state.get("current_spent"),
                "remaining_budget": state.get("remaining_budget")
            }, "INFO")

        try:
            print("--- 结果处理开始 ---")
            current_index = state["current_step_index"]

            # 检测同一步骤的重复执行次数，防止无限循环
            step_repeat_key = f"step_{current_index}_repeat_count"
            current_step_repeats = state.get(step_repeat_key, 0) + 1
            state[step_repeat_key] = current_step_repeats

            if current_step_repeats > 10:  # 同一步骤重复超过10次
                print(f"❌ 检测到步骤{current_index}重复执行{current_step_repeats}次，疑似无限循环，强制终止")
                state["next_step"] = "finish"
                state["final_explanation"] = f"流程异常终止: 步骤{current_index}重复执行{current_step_repeats}次，疑似无限循环"

                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_should_continue_node:INFINITE_LOOP_DETECTED", {
                        "current_step_index": current_index,
                        "repeat_count": current_step_repeats,
                        "action": "force_terminate"
                    }, "ERROR")

                self._end_timing('async_should_continue_node', start_time, False)
                return state

            if current_index >= len(state["component_plan"]):
                print("Decision: Finish")
                state["next_step"] = "optimize"

                # 添加logger输出到session日志
                if LOGGING_AVAILABLE:
                    logger = get_project_logger("LangGraphFlow")
                    logger.info("🎯 决策节点: Finish - 所有组件选择完成，进入优化流程")
                    log_langgraph_step("async_should_continue_node:COMPLETE", {
                        "result": "success",
                        "decision": "完成",
                        "next_step": "optimize",
                        "current_step_index": current_index,
                        "component_plan_length": len(state["component_plan"])
                    }, "INFO")
            else:
                component_name = state["component_plan"][current_index] if current_index < len(state["component_plan"]) else "unknown"
                print(f"Decision: Continue to step {current_index}")
                state["next_step"] = "continue"

                # 添加logger输出到session日志
                if LOGGING_AVAILABLE:
                    logger = get_project_logger("LangGraphFlow")
                    logger.info(f"🎯 决策节点: Continue to step {current_index} - 继续选择组件: {component_name}")
                    log_langgraph_step("async_should_continue_node:COMPLETE", {
                        "result": "success",
                        "decision": f"继续步骤 {current_index}",
                        "next_step": "continue",
                        "current_step_index": current_index,
                        "current_component": component_name,
                        "remaining_components": len(state["component_plan"]) - current_index
                    }, "INFO")

            self._end_timing('async_should_continue_node', start_time, True)
            return state

        except Exception as e:
            print(f"警告 L3诊断执行失败: {e}")
            
            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_should_continue_node:ERROR", {
                    "error": str(e),
                    "recovery_action": "",
                    "next_step": "continue"
                }, "ERROR")

            # ?
            state["next_step"] = "continue"
            self._end_timing('async_should_continue_node', start_time, False)
            return state
    
    async def async_budget_crisis_node(self, state: GraphState):
        """
        GPU
        nodes.py:4209budget_crisis_node
        """
        start_time = self._start_timing('async_budget_crisis_node')

        # ?
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_budget_crisis_node:START", {
                "total_budget": state.get("total_budget"),
                "component_plan": state.get("component_plan"),
                "gpu_dropped": state.get("gpu_dropped", False),
                "current_spent": state.get("current_spent"),
                "remaining_budget": state.get("remaining_budget")
            }, "INFO")

        try:
            print("--- 运行回溯启动节点 ---")
            
            # ?000GPUGPU
            if (state["total_budget"] < 3000 and 
                "gpu" in state["component_plan"] and 
                not state.get("gpu_dropped", False)):
                
                print("--- GPU筛选开始 ---")
                
                # 1. GPU?
                gpu_budget_info = state["component_budgets"].pop("gpu", {"ideal": 0})
                gpu_budget = gpu_budget_info.get("ideal", 0) if isinstance(gpu_budget_info, dict) else 0
                
                # 2. GPU?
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
                state["final_explanation"] = ""

                # 6. 重新规划
                state["next_step"] = "re-plan_after_drop"

                # GPU
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_budget_crisis_node:GPU_DROPPED", {
                        "result": "success",
                        "action": "GPU",
                        "gpu_budget_redistributed": gpu_budget,
                        "next_step": "re-plan_after_drop",
                        "new_component_plan": state["component_plan"],
                        "budget_mode": "strict_economy"
                    }, "INFO")

                self._end_timing('async_budget_crisis_node', start_time, True)
                return state

            else:
                # GPU
                print("--- GPU ---")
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
            print(f"❌ 执行失败: {e}")
            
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

        # ?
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

            # ?()
            component_failure_key = f"{failed_component}_total_failures"

            #
            if state.get(component_failure_key) is None:
                state[component_failure_key] = 0

            #
            state[component_failure_key] = state.get(component_failure_key, 0) + 1
            total_failures = state[component_failure_key]

            print(f"警告 {failed_component} 累积失败次数: {total_failures} (修正计数器)")
            print(f"警告 当前状态中所有失败计数器: {[(k, v) for k, v in state.items() if k.endswith('_total_failures')]}")

            # 添加logger输出到session日志
            if LOGGING_AVAILABLE:
                logger = get_project_logger("LangGraphFlow")
                logger.info("=" * 80)
                logger.info(f"⚠️  查询失败处理 | {failed_component.upper()}")
                logger.info(f"   累积失败次数: {total_failures}")
                logger.info(f"   当前重试次数: {retry_count}/{max_retries}")
                failure_summary = {k.replace('_total_failures', ''): v for k, v in state.items() if k.endswith('_total_failures') and v > 0}
                if failure_summary:
                    logger.info(f"   所有组件失败统计: {failure_summary}")
                logger.info("=" * 80)
            
            # 🔧 L3诊断：3次失败后的深度分析
            if total_failures == 3:
                try:
                    print(f"警告 L3级别触发机制: {failed_component} 累积失败3次，执行无价格限制诊断")
                    print(f"警告 L3级别触发机制: {failed_component} 累积失败3次，执行无价格限制诊断")
                    l3_result = await self._async_execute_l3_diagnosis(failed_component, state)

                    if l3_result.get("action") == "select_component":
                        # A
                        component_data = l3_result["component"]
                        print(f"成功 L3诊断成功：找到可接受的{failed_component}，直接锁定")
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
                        state["remaining_budget"] -= component_price

                        # 
                        state["current_step_index"] += 1
                        state["retry_attempts"] = 0
                        state["next_step"] = "continue"

                        # 
                        state[component_failure_key] = 0
                        self._end_timing('async_handle_query_failure_node', start_time, True)
                        return state

                    elif l3_result.get("action") == "impossible_constraints":
                        # L3诊断判定约束不可能满足，检查是否已经回溯过
                        print(f"⚠️ L3诊断结果: 约束条件无法满足 -> {failed_component}")

                        # 检查回溯历史，如果已经回溯过一次仍失败，则终止流程
                        backtrack_depth = state.get("backtrack_depth", 0)
                        component_backtrack_count = state.get(f"{failed_component}_backtrack_count", 0)

                        if backtrack_depth >= 1 or component_backtrack_count >= 1:
                            print(f"❌ {failed_component} 已回溯{backtrack_depth}次仍无法解决，流程终止")

                            if LOGGING_AVAILABLE:
                                log_langgraph_step("async_handle_query_failure_node:L3_TERMINATE", {
                                    "component": failed_component,
                                    "reason": "L3诊断impossible且已回溯过，终止流程",
                                    "backtrack_depth": backtrack_depth,
                                    "component_backtrack_count": component_backtrack_count,
                                    "action": "terminate"
                                }, "ERROR")

                            state["error_logs"].append(f"❌ 流程终止: {failed_component} L3诊断判定不可能且回溯失败")
                            state["next_step"] = "finish"
                            state["final_explanation"] = f"配置失败: {failed_component} 约束条件无法满足，已尝试回溯但仍无解。{l3_result.get('reason', '')}"
                            self._end_timing('async_handle_query_failure_node', start_time, True)
                            return state
                        else:
                            # 首次L3失败，允许一次回溯尝试
                            print(f"⚠️ {failed_component} L3诊断失败，尝试回溯修复（首次尝试）")

                            if LOGGING_AVAILABLE:
                                log_langgraph_step("async_handle_query_failure_node:L3_FIRST_BACKTRACK", {
                                    "component": failed_component,
                                    "reason": l3_result.get('reason', ''),
                                    "action": "backtrack_attempt"
                                }, "WARNING")

                            state["error_logs"].append(f"L3 {failed_component} - 首次回溯尝试: {l3_result.get('reason', '')}")
                            state[f"{failed_component}_backtrack_count"] = component_backtrack_count + 1
                            state["next_step"] = "backtrack"
                            self._end_timing('async_handle_query_failure_node', start_time, True)
                            return state

                    elif l3_result.get("action") == "failed":
                        # CL3
                        print(f"警告 L3诊断失败：{l3_result.get('reason', '')}")
                        print("警告 执行后续回退处理...")
                        print("警告 执行后续回退处理...")
                    else:
                        # 
                        print(f"   原因：{l3_result.get('reason', '未知')}")
                        print(f"   原因：{l3_result.get('reason', '未知')}")
                except Exception as l3_error:
                    print(f"警告 L3诊断执行异常: {l3_error}")
            
            # 增强版回溯深度检测 - 防止无限循环（降低阈值从3到1）
            backtrack_depth = state.get("backtrack_depth", 0)
            if backtrack_depth >= 1:
                print(f"❌ 回溯深度达到限制({backtrack_depth}次)，流程终止以防止无限循环")

                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_handle_query_failure_node:BACKTRACK_LIMIT", {
                        "backtrack_depth": backtrack_depth,
                        "component": failed_component,
                        "action": "terminate_to_prevent_infinite_loop"
                    }, "ERROR")

                state["backtrack_depth"] = 0
                state["next_step"] = "finish"
                state["final_explanation"] = f"配置失败: {failed_component} 回溯{backtrack_depth}次后仍无法解决，终止流程以防止无限循环"
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state

            # 5 ()
            if total_failures >= 5:
                print(f"警告 检测到死锁: {failed_component} 连续失败{total_failures}次，触发回退")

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
                    print(f"警告 配置异常检测: 多组件连续失败，触发回退")
                    state["next_step"] = "backtrack"
                    self._end_timing('async_handle_query_failure_node', start_time, True)
                return state
            
            # 
            global_step_count = state.get("global_step_count", 0)
            if global_step_count >= 80:  # 80?00
                print(f"警告 步数上限保护: 已执行{global_step_count}步，触发回退")
                state["next_step"] = "backtrack"
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state
            
            #
            if retry_count < max_retries:
                state["retry_attempts"] = retry_count + 1
                print(f"重试第{retry_count + 1}次: {failed_component}")

                # 添加logger输出到session日志
                if LOGGING_AVAILABLE:
                    logger = get_project_logger("LangGraphFlow")
                    logger.info(f"🔄 重试机制启动 | {failed_component.upper()} | 第 {retry_count + 1}/{max_retries} 次重试")

                    log_langgraph_step("async_handle_query_failure_node:RETRY", {
                        "component": failed_component,
                        "retry_attempt": retry_count + 1,
                        "max_retries": max_retries,
                        "action": "放宽预算范围重新查询"
                    }, "INFO")

                state["next_step"] = "retry_query"
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state
            
            # ?
            print(f"--- 回退诊断开始：{failed_component} ---")
            
            # ?
            min_compatible_price = await self._async_get_minimum_compatible_price(failed_component, state)
            max_compatible_price = await self._async_get_maximum_compatible_price(failed_component, state)
            current_min_budget_for_component = state["component_budgets"][failed_component]["min"]

            # ""
            if min_compatible_price and max_compatible_price and current_min_budget_for_component > max_compatible_price:
                print(f"警告 诊断结果：价格真空区。预算下限 ￥{current_min_budget_for_component:.0f} > 最高市价 ￥{max_compatible_price:.0f}。")
                print(f"--- 🔧 重新规划{failed_component}预算 ---")

                # ?
                state["component_budgets"][failed_component]["ideal"] = (min_compatible_price + max_compatible_price) / 2
                state["component_budgets"][failed_component]["min"] = min_compatible_price * 0.9
                state["component_budgets"][failed_component]["max"] = max_compatible_price * 1.1
                
                # 
                state["retry_attempts"] = 0
                state["next_step"] = "retry_query"
                print(f"警告 {failed_component}")
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state

            # ?
            if failed_component == "psu" and not min_compatible_price:
                print(f"警告 模组化约束通过")
                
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
                    
                    if downgrade_attempts < 2:  # ?
                        state[psu_power_downgrade_key] = downgrade_attempts + 1
                        
                        # 
                        if downgrade_attempts == 0:
                            new_safety_margin = 50  # 50W
                        else:
                            new_safety_margin = 30  # 30W
                        
                        print(f"警告 电源功率降级 (第{downgrade_attempts+1}次): 安全边际降至{new_safety_margin}W")
                        
                        # ?
                        state["psu_reduced_safety_margin"] = new_safety_margin
                        
                        # 
                        state["retry_attempts"] = 0
                        state["next_step"] = "retry_query"
                        self._end_timing('async_handle_query_failure_node', start_time, True)
                        return state
                    else:
                        print(f"警告 模组化约束通过")
                        # 
                        if psu_power_downgrade_key in state:
                            del state[psu_power_downgrade_key]
                        if "psu_reduced_safety_margin" in state:
                            del state["psu_reduced_safety_margin"]

            # 
            print(f"--- 预算回收开始 ---")
            if not min_compatible_price:
                print(f"警告 {failed_component}")
                state["next_step"] = "backtrack"
                self._end_timing('async_handle_query_failure_node', start_time, True)
                return state
            
            borrowing_result = await self._async_calculate_budget_borrowing(
                state, failed_component, min_compatible_price
            )
            
            if borrowing_result['success']:
                print(f"🔧 开始预算调节流程...")
                
                # ===  ===
                borrowing_plan = borrowing_result['borrowing_plan']
                total_actually_released = 0.0
                successful_downgrades = []
                
                for lender_info in borrowing_plan:
                    lender_component = lender_info['lender']
                    target_price = lender_info['new_target']
                    expected_savings = lender_info['amount']
                    
                    print(f"警告 正在为 {lender_component} 寻找 ￥{target_price:.0f} 以下的降级选择...")
                    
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
                        
                        # ?
                        compatibility_check = await self._async_validate_component_compatibility(lender_component, cheaper_component, state)
                        if not compatibility_check['is_compatible']:
                            print(f"警告 {lender_component} : {compatibility_check['reason']}")
                            continue
                        
                        # ?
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
                        
                        print(f"✅ {lender_component} 成功降级到 {new_component_name} ¥{new_price} (节省¥{actual_savings:.0f})")
                    else:
                        print(f"❌ {lender_component} 无法降级到目标价格 ¥{target_price:.0f}")
                
                # ?
                budget_deficit = borrowing_result.get('budget_deficit', min_compatible_price - state["component_budgets"][failed_component]["ideal"])
                if total_actually_released >= budget_deficit * 0.8:  # 80%
                    # ===  ===
                    print(f"警告 实际释放预算 ￥{total_actually_released:.0f}，注入到 {failed_component} 预算中")
                    
                    # 
                    state["component_budgets"][failed_component]["ideal"] += total_actually_released
                    state["component_budgets"][failed_component]["min"] = state["component_budgets"][failed_component]["ideal"] * 0.8
                    state["component_budgets"][failed_component]["max"] = state["component_budgets"][failed_component]["ideal"] * 1.1
                    
                    print(f"警告 {failed_component} 新预算: ￥{state['component_budgets'][failed_component]['ideal']:.0f}")
                    print(f"警告 成功执行的降级操作:")
                    for downgrade in successful_downgrades:
                        print(f"  ✅ {downgrade['component']}: {downgrade['new_component']} (￥{downgrade['old_price']:.0f} → ￥{downgrade['new_price']:.0f})")

                    # 重置重试计数器并继续查询
                    state["retry_attempts"] = 0
                    state["next_step"] = "retry_query"
                    print(f"警告 所有状态已更新完毕，准备为 {failed_component} 重新查询")
                    self._end_timing('async_handle_query_failure_node', start_time, True)
                    return state
                else:
                    print(f"警告 实际释放预算不足 (￥{total_actually_released:.0f} < 需要￥{budget_deficit:.0f})")

                    # 新增：强制预算注入机制（当预算营救失败时）
                    if budget_deficit <= 200:  # 如果差额不大（≤200元），强制注入预算
                        print(f"警告 差额较小(￥{budget_deficit:.0f})，启动强制预算注入")
                        state["component_budgets"][failed_component]["ideal"] += budget_deficit
                        state["component_budgets"][failed_component]["min"] = state["component_budgets"][failed_component]["ideal"] * 0.8
                        state["component_budgets"][failed_component]["max"] = state["component_budgets"][failed_component]["ideal"] * 1.1

                        print(f"警告 强制注入预算 ￥{budget_deficit:.0f} 到 {failed_component}")
                        print(f"警告 {failed_component} 新预算: ￥{state['component_budgets'][failed_component]['ideal']:.0f}")

                        # 重置重试计数器并继续查询
                        state["retry_attempts"] = 0
                        state["next_step"] = "retry_query"
                        print(f"警告 强制预算注入完成，准备为 {failed_component} 重新查询")
                        self._end_timing('async_handle_query_failure_node', start_time, True)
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

                    print(f"警告 记录累积约束: {failed_component} 最低需要 ￥{min_compatible_price:.0f}")
                    print(f"警告 当前累积约束: {state['cumulative_replan_constraints']}")

                    # 检查是否应该触发统一重规划
                    if await self._async_should_trigger_unified_replan(state):
                        print("警告 触发统一重规划，解决所有累积约束")
                        state['next_step'] = "re_plan"
                    else:
                        print("警告 尝试回溯处理当前约束")
                        state["next_step"] = "backtrack"
            else:
                # 预算借贷失败，检查是否可以通过重规划解决
                if min_compatible_price and min_compatible_price > current_min_budget_for_component * 2:
                    # 价格差距过大，需要重新规划
                    print(f"--- {failed_component} 价格需求(￥{min_compatible_price:.0f})远超预算(￥{current_min_budget_for_component:.0f})，启动重规划 ---")
                    print("--- 将通过全局重新分配预算来解决此问题 ---")

                    state['replan_constraints'] = {
                        "component": failed_component,
                        "min_price": min_compatible_price,
                        "reason": f"价格需求￥{min_compatible_price:.0f}远超预算￥{current_min_budget_for_component:.0f}"
                    }
                    state['next_step'] = "re_plan"
                    self._end_timing('async_handle_query_failure_node', start_time, True)
                    return state
                else:
                    print(f"警告 预算借贷失败，{failed_component} 无法解决，触发回溯")
                    state["next_step"] = "backtrack"

            self._end_timing('async_handle_query_failure_node', start_time, True)
            return state
            
        except Exception as e:
            print(f"查询失败处理异常: {e}")

            # 记录错误日志
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_handle_query_failure_node:ERROR", {
                    "error": str(e),
                    "component": failed_component if 'failed_component' in locals() else "unknown",
                    "recovery_action": "triggering_backtrack",
                    "next_step": "backtrack"
                }, "ERROR")

            self._end_timing('async_handle_query_failure_node', start_time, False)
            # 异常情况下触发回溯
            state["error_logs"].append(f"查询失败处理异常: {e}")
            state["next_step"] = "backtrack"
            return state
    
    async def async_handle_compatibility_failure_node(self, state: GraphState):
        """处理兼容性检查失败的重选节点（异步增强版）"""
        print("--- 运行兼容性失败处理节点 ---")
        start_time = self._start_timing('async_handle_compatibility_failure_node')
        # 规范化日志输出
        print("--- 运行兼容性失败处理节点 ---")

        # 记录开始日志
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_handle_compatibility_failure_node:START", {
                "current_step_index": state.get("current_step_index"),
                "component_plan": state.get("component_plan"),
                "locked_components": list(state.get("locked_components", {}).keys()),
                "compatibility_failure_count": state.get("compatibility_failure_count", 0)
            }, "INFO")

        try:
            # 检查兼容性检查器是否可用
            if not self.compatibility_checker:
                print("警告 兼容性检查器不可用，触发回溯")

                # 记录警告
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_handle_compatibility_failure_node:NO_CHECKER", {
                        "error": "兼容性检查器不可用",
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
            print(f"警告 正在为 {component_type.upper()} 寻找兼容的替代方案")

            # 获取当前组件的候选列表，并移除已尝试失败的第一个
            candidate_lists = state.get("candidate_lists", {})
            candidate_list = candidate_lists.get(component_type, [])
            remaining_candidates = candidate_list[1:]  # 移除第一个失败的候选项

            if remaining_candidates:
                print(f"--- 为 {component_type.upper()} 搜索兼容的替代方案 ---")
                # 尝试从剩余候选项中选择
                for i, candidate in enumerate(remaining_candidates, 1):
                    candidate_name = candidate.get('brand', '') + ' ' + (candidate.get('name') or candidate.get('model', ''))
                    print(f"--- 尝试候选项 {i}: {candidate_name} ---")

                    # 临时添加到locked_components进行兼容性检查
                    temp_locked = state["locked_components"].copy()
                    temp_locked[component_type] = candidate
                    temp_state = dict(state)
                    temp_state["locked_components"] = temp_locked

                    compatibility_result = await self.compatibility_checker.async_validate_compatibility(temp_state)

                    if compatibility_result.get('is_compatible', True):
                        # 找到兼容的候选项
                        print(f"警告 找到兼容的替代方案: {candidate_name}")

                        # 更新状态以锁定此新组件
                        state["locked_components"][component_type] = candidate
                        state["remaining_budget"] -= candidate["price"]
                        state["current_spent"] += candidate["price"]

                        # 重置计数器并继续
                        state["retry_attempts"] = 0
                        state["compatibility_failure_count"] = 0
                        state["current_step_index"] += 1
                        state["next_step"] = "continue"

                        # 记录成功日志
                        if LOGGING_AVAILABLE:
                            log_langgraph_step("async_handle_compatibility_failure_node:SUCCESS", {
                                "component": component_type,
                                "selected_alternative": candidate_name,
                                "price": candidate["price"]
                            }, "INFO")

                        self._end_timing('async_handle_compatibility_failure_node', start_time, True)
                        return state
                    else:
                        print(f"警告 候选项也不兼容: {compatibility_result.error_message}")

            # 如果所有候选项都试过或没有候选项，则识别冲突根源并触发回溯
            print(f"--- 未找到 {component_type.upper()} 的兼容替代方案，识别冲突根源 ---")

            # 使用兼容性检查器来确定应该重选哪个组件
            _errs = state.get("error_logs")
            if _errs and len(_errs) > 0:
                try:
                    error_message = _errs[-1]
                except Exception:
                    error_message = ""
            else:
                error_message = ""
            compat_result = await self.compatibility_checker.async_validate_compatibility(state)
            reselection_priorities = await self.compatibility_checker.async_get_reselection_priority(compat_result, state)

            # 找到优先级最高的、且已存在的组件作为回溯的"罪魁祸首"
            backtrack_culprit = None
            for culprit in reselection_priorities:
                if culprit in state["locked_components"]:
                    backtrack_culprit = culprit
                    break

            if backtrack_culprit:
                print(f"--- 识别到冲突根源: {backtrack_culprit.upper()}，触发回溯 ---")
                state["backtrack_culprit"] = backtrack_culprit
            else:
                # 如果没有找到明确的冲突源，则进行通用回溯
                print(f"--- 无法识别具体冲突根源，触发通用回溯 ---")
                state["backtrack_culprit"] = None  # 清除可能存在的旧标记

            state["next_step"] = "backtrack"

            # 记录完成日志
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_handle_compatibility_failure_node:COMPLETE", {
                    "result": "backtrack_triggered",
                    "backtrack_culprit": backtrack_culprit,
                    "remaining_candidates": len(remaining_candidates)
                }, "INFO")

            self._end_timing('async_handle_compatibility_failure_node', start_time, True)
            return state

        except Exception as e:
            print(f"兼容性失败处理异常: {e}")

            # 记录错误日志
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_handle_compatibility_failure_node:ERROR", {
                    "error": str(e),
                    "recovery_action": "triggering_backtrack"
                }, "ERROR")

            self._end_timing('async_handle_compatibility_failure_node', start_time, False)
            state["error_logs"].append(f"兼容性失败处理异常: {e}")
            state["next_step"] = "backtrack"
            return state
                
                # 🔧 异步兼容性检查模块（当前禁用） 
            if False:
                compatibility_tasks = []
                
                for i, candidate in enumerate(remaining_candidates):
                    cpu_brand = candidate.get('brand', '').upper()
                    print(f"检查候选组件 {i+1}: {self.get_component_field(candidate, 'name') or ''}")
                
                # 
                try:
                    compatible_candidate = None
                    locked_components = state.get("locked_components", {}).copy()
                    
                    # ?
                    for i, candidate in enumerate(remaining_candidates, 1):
                        cpu_brand = candidate.get('brand', '').upper()
                        print(f"尝试候选 {i}: {self.get_component_field(candidate, 'name') or ''} ---")
                        
                        # locked_components
                        temp_locked = locked_components.copy()
                        temp_locked[component_type] = candidate
                        
                        # 兼容性检查
                        compatibility_result = self.async_validate_compatibility(
                            temp_locked,
                            component_type
                        )
                        
                        if compatibility_result["is_compatible"]:
                            # 
                            compatible_candidate = candidate
                            print(f"警告 : {candidate.get('brand', '')} "
                                  f"{self.get_component_field(candidate, 'name') or ''}")
                            break
                        else:
                            print(f"警告 : {compatibility_result.error_message}")
                    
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

                        updated_state["remaining_budget"] = remaining_budget - candidate_price
                        updated_state["current_spent"] = state.get("current_spent", 0) + candidate_price

                        # 
                        updated_state["retry_attempts"] = 0
                        updated_state["compatibility_failure_count"] = 0
                        updated_state["current_step_index"] = current_step_index + 1
                        updated_state["next_step"] = "continue"

                        print(f"警告 ")
                        self._end_timing('async_handle_compatibility_failure_node', start_time, True)
                        return updated_state

                except Exception as e:
                    print(f"警告 L3诊断执行失败: {e}")
            
            # 
            print("--- 运行回溯启动节点 ---")
            
            # ?
            try:
                                
                # 
                locked_components = state.get("locked_components", {})
                error_logs = state.get("error_logs", [])
                latest_error = error_logs[-1] if error_logs else ""
                
                conflict_analysis_prompt = f"""
请分析以下配置情况中的潜在冲突和问题：

**当前失败的组件类型**: {failed_component_type}

**已锁定的组件配置**:
{json.dumps(locked_components, indent=2, ensure_ascii=False)}

**最新错误信息**:
{latest_error}

**预算状况**:
- 总预算: ￥{total_budget:,}
- 已花费: ￥{current_spent:,}
- 剩余预算: ￥{remaining_budget:,}
- 预算缺口: ￥{budget_deficit:,}

请分析并确定：
1. 是否存在特定组件导致的兼容性冲突
2. 冲突的根本原因是什么
3. 应该采取什么解决策略

请以JSON格式返回分析结果：
{{
    "conflict_source": "具体导致冲突的组件类型，如'cpu'、'motherboard'等，如果没有明确冲突源则为null",
    "reason": "冲突的具体原因描述",
    "suggested_action": "backtrack",
    "priority_components": ["按优先级排序的需要重新选择的组件列表"]
}}
"""
                
                analysis_response = await self.async_manager.async_llm_call([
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

                            print(f"警告 冲突分析完成: {conflict_source}")
                            print(f"   优先级组件: {priority_components}")
                            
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
                print(f"警告 L3诊断执行失败: {e}")
                conflict_source = None
                priority_components = []
            
            # 
            if not conflict_source:
                error_message = error_logs[-1] if error_logs else ""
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
                print(f"--- ? . . ---")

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
            print(f"警告 : {e}")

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
        print("--- 运行回溯启动节点 ---")
        start_time = self._start_timing('async_initiate_backtracking_node')

        # ?
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_initiate_backtracking_node:START", {
                "current_step_index": state.get("current_step_index"),
                "component_plan": state.get("component_plan"),
                "budget_deficit": state.get("budget_deficit", 0),
                "locked_components": list(state.get("locked_components", {}).keys()),
                "backtrack_depth": state.get("backtrack_depth", 0)
            }, "INFO")

        try:
            # 使用异步回溯处理器
            if not (hasattr(self, 'backtrack_handler') and self.backtrack_handler):
                raise RuntimeError("异步回溯处理器未初始化")

            backtrack_handler = self.backtrack_handler
            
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
            
            print(f"警告 回溯组件类型: {failed_component_type}")
            if budget_deficit > 0:
                print(f"预算缺口: ￥{budget_deficit}")
            
            # 🔧 步骤1：收集冲突分析所需的状态信息 
            try:
                                
                locked_components = state.get("locked_components", {})
                error_logs = state.get("error_logs", [])
                latest_error = error_logs[-1] if error_logs else ""
                total_budget = state.get("total_budget", 0)
                current_spent = state.get("current_spent", 0)
                remaining_budget = state.get("remaining_budget", 0)
                
                # 构建回溯分析prompt
                backtrack_analysis_prompt = f"""
你需要制定一个智能回溯策略来解决当前的配置问题。

**问题概述**:
- 失败的组件类型: {failed_component_type}
- 已锁定的组件: {json.dumps(locked_components, indent=2, ensure_ascii=False)}
- 预算信息: 总预算￥{total_budget:,}, 已花费￥{current_spent:,}, 剩余￥{remaining_budget:,}
- 预算缺口: ￥{budget_deficit:,}
- 错误信息: {latest_error}

**分析要求**:
请分析当前情况并制定回溯策略：
1. 确定最适合回溯的目标组件（通常是价格较高的组件）
2. 制定组件重选的优先级顺序
3. 评估是否需要改变整体策略

请以JSON格式返回回溯策略：
{{
    "primary_backtrack_target": "主要回溯目标组件类型",
    "priority_order": ["按优先级排序的组件重选顺序"],
    "strategy_change": {{
        "suggested": true,
        "reason": "是否建议改变策略的原因",
        "new_approach": "新的配置策略建议"
    }},
    "expected_savings": "预期节省的预算估算",
    "reasoning": "详细的分析reasoning"
}}
"""
                
                backtrack_response = await self.async_manager.async_llm_call([
                    SystemMessage(content="你是专业的电脑配置回溯策略师，擅长在预算和兼容性约束下制定最优的组件重选策略。"),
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
                            
                            print(f"警告 AI回溯策略: {ai_backtrack_strategy.get('primary_backtrack_target')}")
                            print(f"   优先级顺序: {ai_backtrack_strategy.get('priority_order', [])}")
                            
                        except json.JSONDecodeError:
                            ai_backtrack_strategy = None
                            
            except Exception as e:
                print(f"警告 L3诊断执行失败: {e}")
                ai_backtrack_strategy = None
            
            # 🔧 步骤2：并行查询所有组件的市场价格信息 
            alternative_options = {}
            try:
                if ai_backtrack_strategy and ai_backtrack_strategy.get("priority_order"):
                                        
                    priority_components = ai_backtrack_strategy["priority_order"][:3]  # 3
                    
                    # 
                    market_queries = []
                    for comp_type in priority_components:
                        if comp_type in locked_components:
                            current_price = locked_components[comp_type].get("price")

                            # 检查 current_price 是否为 None
                            if current_price is None:
                                print(f"警告 {comp_type} 无价格信息")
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
                    
                    # 执行市场查询
                    if market_queries:
                        print(f"警告 执行市场分析查询: {len(market_queries)}个组件")
                        
                        # ?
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
                                        "median_price": median_price,
                                        "potential_savings": query_info["current_price"] - median_price
                                    }

                                    print(f"   📊 {query_info['component']}: {data.get('cheaper_count', 0)}个产品 "
                                          f"最低价¥{min_price:.0f}")
                                    
                            except Exception as e:
                                print(f"  ❌ 查询{query_info['component']}价格失败: {e}")
                    
            except Exception as e:
                print(f"警告 L3诊断执行失败: {e}")
            
            # 🔧 步骤3：整合AI分析结果和市场数据

            # 📊 构建增强状态信息
            enhanced_state = state.copy()

            # 📄 整合AI建议和市场数据
            if ai_backtrack_strategy:
                enhanced_state["ai_backtrack_suggestion"] = ai_backtrack_strategy
            if alternative_options:
                enhanced_state["market_alternatives"] = alternative_options
            
            # ?
            if self.backtrack_handler:
                updated_state = await self.backtrack_handler.async_initiate_backtracking(enhanced_state, failed_component_type, budget_deficit)
            else:
                # 
                updated_state = enhanced_state
                updated_state["next_step"] = "finish"
            
            # ?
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
            print(f"❌ 执行失败: {e}")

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
                state["current_step_index"] -= 1
                state["retry_attempts"] = 0
                state["next_step"] = "continue"
            else:
                state["next_step"] = "finish"
            self._end_timing('async_initiate_backtracking_node', start_time, False)
            return state
    
    async def async_optimization_node(self, state: GraphState) -> GraphState:
        """优化流程的入口，只负责调用工具获取升级选项（异步版本）"""
        print("--- 运行优化流程入口：搜寻所有升级可能性... ---")
        if LOGGING_AVAILABLE:
            logger = get_project_logger("LangGraphFlow")
            logger.info("--- 运行优化流程入口：搜寻所有升级可能性 ---")
        start_time = self._start_timing('async_optimization_node')

        # 记录调用日志
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_optimization_node:START", {
                "locked_components": list(state.get("locked_components", {}).keys()),
                "remaining_budget": state.get("remaining_budget"),
                "has_personalization_data": bool(state.get("personalization_data"))
            }, "INFO")

        try:
            # 调用异步升级查找工具
            all_upgrades = await async_find_all_possible_upgrades(
                current_config=state["locked_components"],
                remaining_budget=state["remaining_budget"],
                personalization_data=state.get("personalization_data", {})
            )

            # 将升级选项转换为JSON格式并存入messages
            upgrades_str = json.dumps(all_upgrades, indent=2, ensure_ascii=False) if all_upgrades else "null"
            state["messages"] = [AIMessage(content=upgrades_str)]

            # 记录成功日志
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_optimization_node:COMPLETE", {
                    "result": "success",
                    "upgrades_found": bool(all_upgrades and all_upgrades != "null"),
                    "upgrade_count": len(all_upgrades) if isinstance(all_upgrades, dict) else 0
                }, "INFO")

            self._end_timing('async_optimization_node', start_time, True)
            return state

        except Exception as e:
            # 错误处理和日志记录
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_optimization_node:ERROR", {
                    "error": str(e),
                    "recovery_action": ""
                }, "ERROR")

            self._end_timing('async_optimization_node', start_time, False)
            print(f"警告 L3诊断执行失败: {e}")
            # 设置兜底返回值
            state["messages"] = [AIMessage(content="null")]
            return state

    async def async_optimizer_reasoning_node(self, state: GraphState) -> GraphState:
        """LLM优化推理节点（异步版本）"""
        print("\n" + "🔥" * 25 + " 专家优化节点启动 (思考分析) " + "🔥" * 25)
        print("🧠 正在进行专家级升级决策思考...")
        if LOGGING_AVAILABLE:
            logger = get_project_logger("LangGraphFlow")
            logger.info("🔥 专家优化节点启动 (思考分析) - 正在进行专家级升级决策思考")
        start_time = self._start_timing('async_optimizer_reasoning_node')

        # 记录调用日志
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
                print("--- 无可用升级选项 ---")

                # 记录无升级状态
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
                        personalization_requirements = f"**用户个性化颜色要求:** 所有组件尽可能选择{colors[0]}\n"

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
                personalization_requirements += f"**品牌偏好**: {brand_text}\n"

            prompt = f"""
\n**关键决策原则**:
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
- 只能升级对用户核心需求（{state.get('purpose', 'gaming')}）最有价值的组件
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
            # 使用异步thinking LLM
            prompt = f"""
关键决策原则：
1. 颜色约束优先级：用户颜色 > 个性化 > 默认
2. 颜色约束对CPU/存储不适用；对机箱/内存/散热/电源/GPU/主板外观适用
3. 不得违背用户明确的颜色要求

**预算使用策略（按优先级执行）：**
1. 优先升级对核心需求有显著价值的组件
2. 在满足条件1的前提下，尽可能将剩余预算用于：
   - 提升系统整体品质（如更可靠的品牌、更好的散热）
   - 增强未来兼容性和扩展性（如更大机箱、更高功率电源）
   - 改善使用体验（如更好的RGB效果、更静音的风扇、更先进的WIFI）
3. 如果剩余预算超过1000元，重新评估是否有被低估的升级选项
4. 最终预算利用率目标：≥90%

你是一名装机DIY优化专家，请基于以下信息进行思考并给出升级决策（仅输出思考过程与结论，不要JSON）：

用户原始需求: "{state['user_request']}"
{personalization_requirements}当前剩余预算: ￥{remaining_budget}
系统当前配置:
```json
{initial_config_json}
```
候选升级项:
```json
{all_upgrades}
```

输出要求:
请用自然语言说明你选择升级哪些组件与理由，遵循颜色与预算约束，并简述被放弃的选项原因。
最终确保预算利用率达到90%以上（即剩余预算应<10%）。
"""
            # 🔧 修复：使用异步thinking模型，遵循同步模式的模式
            print("🤖 正在创建异步thinking LLM实例...")
            llm_instance = await get_async_thinking_llm()
            print(f"✅ 异步thinking LLM实例创建成功，类型: {type(llm_instance)}")

            # 调用异步thinking LLM
            print("🚀 正在调用异步thinking LLM...")
            response = await llm_instance.ainvoke([HumanMessage(content=prompt)])
            print(f"✅ 异步thinking LLM调用完成，响应类型: {type(response)}")

            # 显示专家优化节点完整输出内容
            try:
                _content = getattr(response, "content", None)
                if _content is None:
                    _content = str(response)

                # 使用print输出到stdout（用于实时监控）
                print("\n" + "🔥" * 30 + " 专家优化节点完整输出 " + "🔥" * 30)
                print(_content)
                print("🔥" * 80 + "\n")

                # 同时使用logger输出到session日志
                if LOGGING_AVAILABLE:
                    logger = get_project_logger("LangGraphFlow")
                    logger.info("=" * 80)
                    logger.info("🔥 专家优化节点完整输出（思考分析）")
                    logger.info("=" * 80)
                    # 分行输出完整内容到session日志
                    for line in _content.split('\n'):
                        logger.info(line)
                    logger.info("=" * 80)

                # 提取思考内容（通常在JSON之前）
                try:
                    import re
                    # 查找JSON片段
                    json_matches = re.findall(r'\{[\s\S]*\}', _content)
                    if json_matches:
                        # 取最后一个JSON
                        last_json = json_matches[-1]
                        json_start_idx = _content.rfind(last_json)
                        thinking_part = _content[:json_start_idx].strip() if json_start_idx != -1 else ""

                        if thinking_part:
                            thinking_oneline = thinking_part.replace('\r', ' ').replace('\n', ' ')
                            print("🧠 专家优化思考过程:")
                            print("-" * 60)
                            print(thinking_oneline)
                            print("-" * 60)

                            if LOGGING_AVAILABLE:
                                logger = get_project_logger("LangGraphFlow")
                                logger.info(f"🧠 专家优化思考过程: {thinking_oneline}")
                                log_langgraph_step("expert_optimizer:THINKING", {
                                    "thinking_preview": thinking_part[:1500],
                                    "thinking_length": len(thinking_part)
                                }, "INFO")
                        else:
                            print("🧠 专家直接输出了决策结果，无思考过程")
                            if LOGGING_AVAILABLE:
                                log_langgraph_step("expert_optimizer:THINKING", {
                                    "thinking_preview": "无思考过程，直接输出结果",
                                    "thinking_length": 0
                                }, "INFO")
                except Exception as te:
                    print(f"警告 思考内容提取失败: {te}")

                # 简化版预览用于日志
                _preview_s = str(_content).replace("\n"," " ).replace("\r"," ")
                print(f"[PREVIEW] {_preview_s[:500]}")

                # 添加结构化日志
                if LOGGING_AVAILABLE:
                    log_langgraph_step("expert_optimizer:FULL_OUTPUT", {
                        "output_preview": _preview_s[:1000],
                        "output_length": len(_content)
                    }, "INFO")

            except Exception as _pe:
                print(f"[WARN] Expert reasoning output display failed: {_pe}")
            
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
            print("✅ 专家优化节点完成 - 思考分析阶段成功")
            print("🔥" * 80 + "\n")
            return state
            
        except Exception as e:
            # 
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_optimizer_reasoning_node:ERROR", {
                    "error": str(e),
                    "recovery_action": ""
                }, "ERROR")

            self._end_timing('async_optimizer_reasoning_node', start_time, False)
            print(f"❌ 执行失败: {e}")
            state["error_logs"].append(f"Async Optimizer Reasoning Error: {e}")
            #
            state["messages"] = [AIMessage(content="")]
            state["next_step"] = "optimizer_formatter"
            return state
    
    async def async_optimizer_formatter_node(self, state: GraphState) -> GraphState:
        """由LLM驱动的异步优化格式化节点，将思考结果转换为JSON"""
        print("\n" + "⚡" * 25 + " 专家优化节点 (提取格式化) " + "⚡" * 25)
        print("📝 正在格式化专家决策为可执行方案...")
        if LOGGING_AVAILABLE:
            logger = get_project_logger("LangGraphFlow")
            logger.info("⚡ 专家优化节点 (提取格式化) - 正在格式化专家决策为可执行方案")
        start_time = self._start_timing('async_optimizer_formatter_node')

        try:
            reasoning_text = state["messages"][-1].content

            # 重新调用异步find_all_possible_upgrades获取原始详细数据
            all_upgrades = await async_find_all_possible_upgrades(
                current_config=state["locked_components"],
                remaining_budget=state["remaining_budget"],
                personalization_data=state.get("personalization_data", {})
            )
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

            # 🔧 修复：使用异步结构化LLM，遵循同步模式的模式
            # NOTE: Align with sync implementation to avoid credential mismatch.
            # Build structured LLM via tools.get_structured_llm (DashScope/Qwen config),
            # then use async ainvoke for non-blocking execution.
            print('[OPT] Expert optimizer formatter: start')
            from tools import get_structured_llm
            structured_llm_instance = get_structured_llm().with_structured_output(UpgradeSelection)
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
    "motherboard": {{ /* 如果选择升级motherboard，从原始数据中复制完整的motherboard升级项信息，否则为null */ }},
    "ram": {{ /* 如果选择升级ram，从原始数据中复制完整的ram升级项信息，否则为null */ }},
    "storage": {{ /* 如果选择升级storage，从原始数据中复制完整的storage升级项信息，否则为null */ }},
    "psu": null,
    "cooler": {{ /* 如果选择升级cooler，从原始数据中复制完整的cooler升级项信息，否则为null */ }},
    "case": {{ /* 如果选择升级case，从原始数据中复制完整的case升级项信息，否则为null */ }}
  }},
  "total_upgrade_cost": 预计的总升级花费（必须 ≤ {state["remaining_budget"]}），
  "reasoning": "从报告中总结出一句核心的升级理由"
}}

注意：
- 务必从原始升级选项中复制完整的组件信息，确保价格、购买链接等所有字段都正确
- 严格遵循用户的颜色要求，不得选择颜色不符合用户要求的组件
"""
            upgrade_decision = await structured_llm_instance.ainvoke([HumanMessage(content=prompt)])

            # 显示专家优化节点第二阶段的完整输出内容
            try:
                # 尝试获取原始响应内容
                raw_content = None
                if hasattr(upgrade_decision, 'content'):
                    raw_content = upgrade_decision.content
                elif hasattr(upgrade_decision, 'text'):
                    raw_content = upgrade_decision.text
                elif isinstance(upgrade_decision, str):
                    raw_content = upgrade_decision
                else:
                    raw_content = str(upgrade_decision)

                if raw_content:
                    # 使用print输出到stdout（用于实时监控）
                    print("\n" + "⚡" * 30 + " 专家格式化节点完整输出 " + "⚡" * 30)
                    print(raw_content)
                    print("⚡" * 80 + "\n")

                    # 同时使用logger输出到session日志
                    if LOGGING_AVAILABLE:
                        logger = get_project_logger("LangGraphFlow")
                        logger.info("=" * 80)
                        logger.info("⚡ 专家格式化节点完整输出（提取格式化）")
                        logger.info("=" * 80)
                        # 分行输出完整内容到session日志
                        for line in str(raw_content).split('\n'):
                            logger.info(line)
                        logger.info("=" * 80)

                    # 提取思考内容（JSON前的部分）
                    try:
                        import re
                        json_matches = re.findall(r'\{[\s\S]*\}', raw_content)
                        if json_matches:
                            last_json = json_matches[-1]
                            json_start_idx = raw_content.rfind(last_json)
                            thinking_part = raw_content[:json_start_idx].strip() if json_start_idx != -1 else ""

                            if thinking_part:
                                thinking_oneline = thinking_part.replace('\r', ' ').replace('\n', ' ')
                                print("🧠 专家格式化思考过程:")
                                print("-" * 60)
                                print(thinking_oneline)
                                print("-" * 60)

                                if LOGGING_AVAILABLE:
                                    logger = get_project_logger("LangGraphFlow")
                                    logger.info(f"🧠 专家格式化思考过程: {thinking_oneline}")
                                    log_langgraph_step("expert_formatter:THINKING", {
                                        "thinking_preview": thinking_part[:1500],
                                        "thinking_length": len(thinking_part)
                                    }, "INFO")
                            else:
                                print("🧠 专家格式化直接输出JSON，无思考过程")
                                if LOGGING_AVAILABLE:
                                    log_langgraph_step("expert_formatter:THINKING", {
                                        "thinking_preview": "无思考过程，直接输出JSON",
                                        "thinking_length": 0
                                    }, "INFO")
                    except Exception as te:
                        print(f"警告 格式化思考内容提取失败: {te}")

                    # 添加结构化日志
                    if LOGGING_AVAILABLE:
                        preview_s = str(raw_content).replace('\n',' ').replace('\r',' ')
                        log_langgraph_step("expert_formatter:FULL_OUTPUT", {
                            "output_preview": preview_s[:1000],
                            "output_length": len(raw_content)
                        }, "INFO")

            except Exception as pe:
                print(f"警告 专家格式化输出显示失败: {pe}")

            # 空值和类型兜底检查
            if upgrade_decision is None:
                if LOGGING_AVAILABLE:
                    log_langgraph_step("async_optimizer_formatter_node:WARNING", {
                        "warning": "structured_llm_instance returned None",
                        "fallback": "no_upgrades"
                    }, "WARNING")
                print("警告: 结构化LLM返回空值，按无升级处理")
                state['final_explanation'] = "结构化LLM未返回有效结果，继续使用当前配置"
                state["next_step"] = "plan_formatter"
                return state

            # 规范化读取selected_upgrades
            selected_upgrades = getattr(upgrade_decision, 'selected_upgrades', None)
            if selected_upgrades is None and isinstance(upgrade_decision, dict):
                selected_upgrades = upgrade_decision.get('selected_upgrades')
            selected_upgrades = selected_upgrades or {}

            reasoning = getattr(upgrade_decision, 'reasoning', None)
            if reasoning is None and isinstance(upgrade_decision, dict):
                reasoning = upgrade_decision.get('reasoning', "升级处理完成")

            # 应用有效的升级到现有配置
            updated_components = state['locked_components'].copy()
            for component_type, upgrade_info in selected_upgrades.items():
                if upgrade_info and isinstance(upgrade_info, dict):
                    updated_components[component_type] = upgrade_info

            state['locked_components'] = updated_components
            state['final_explanation'] = reasoning

            # 重新计算总花费和剩余预算
            new_total_cost = sum(comp.get('price', 0) for comp in state['locked_components'].values() if comp)
            state['current_spent'] = new_total_cost
            state['remaining_budget'] = state['total_budget'] - new_total_cost

            # 记录日志
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_optimizer_formatter_node:COMPLETE", {
                    "result": "success",
                    "upgrades_applied": len([u for u in selected_upgrades.values() if u]),
                    "total_cost": new_total_cost,
                    "remaining_budget": state['remaining_budget']
                }, "INFO")

            self._end_timing('async_optimizer_formatter_node', start_time, True)
            completion_msg = f"✅ 专家优化节点完成 - 升级方案生成成功 | 💰 新总花费: ￥{new_total_cost:.0f}, 剩余预算: ￥{state['remaining_budget']:.0f}"
            print(completion_msg)
            if LOGGING_AVAILABLE:
                logger = get_project_logger("LangGraphFlow")
                logger.info(completion_msg)
            print("⚡" * 80 + "\n")
            return state

        except Exception as e:
            # 错误处理
            if LOGGING_AVAILABLE:
                log_langgraph_step("async_optimizer_formatter_node:ERROR", {
                    "error": str(e),
                    "recovery_action": "returning_empty_upgrades"
                }, "ERROR")

            self._end_timing('async_optimizer_formatter_node', start_time, False)
            print(f"优化格式化节点错误: {e}")
            state["error_logs"].append(f"Async Optimizer Formatter Error: {e}")

            # 继续处理而不是失败
            state['final_explanation'] = "升级处理过程中出现错误，继续使用当前配置"
            state["next_step"] = "plan_formatter"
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
    # ?
    # ================================
    
    async def async_re_plan_node(self, state: GraphState) -> GraphState:
        """
        Re-plan node for budget adjustment
        Reference: nodes.py line 4271 re_plan_node
        """
        start_time = self._start_timing('async_re_plan_node')

        # ?
        if LOGGING_AVAILABLE:
            log_langgraph_step("async_re_plan_node:START", {
                "total_budget": state.get("total_budget"),
                "current_spent": state.get("current_spent"),
                "replan_trigger_count": state.get("replan_trigger_count", 0),
                "cumulative_replan_constraints": state.get("cumulative_replan_constraints", {})
            }, "INFO")

        try:
            print("--- ---")
            
            # ?
            if not state.get("replan_trigger_count"):
                state["replan_trigger_count"] = 0
            
            state["replan_trigger_count"] += 1
            
            # ?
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
            
            print(f"=== 🔄 第{state['replan_trigger_count']}次重新规划 ===")
            print(f"警告 模组化约束通过")
            total_constraint_value = 0
            for comp, min_price in all_constraints.items():
                print(f"   🔒 {comp}: 最低约束 ¥{min_price:.0f}")
                total_constraint_value += min_price
            
            # AI
            total_budget = state.get("total_budget", 0)
            
            print(f"检查 约束总值: ¥{total_constraint_value:.0f}")
            print(f"   总预算: ¥{total_budget:.0f}")
            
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
            
            # multi_constraints?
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

            # AI预算师重规划完成，无需记录reasoning
            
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
                    print(f"警告 {comp}: AI{ai_allocated:.0f} < {min_required:.0f} ({shortage:.0f})")
                else:
                    print(f"警告 {comp}: AI{ai_allocated:.0f}  {min_required:.0f}")
            
            # 
            if constraint_violations:
                print(f"警告 发现{len(constraint_violations)}个约束违反，执行强制预算修正")
                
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
                    print(f"警告 强制修正 {comp}: ￥{required:.0f}")
                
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
                            print(f"警告 重新分配 {comp}: ￥{new_budget:.0f}")

            print(f"预算缺口: ￥{budget_deficit}")
            for comp, budget_info in component_budgets.items():
                if comp in all_constraints:
                    print(f"   🔒 {comp}: ¥{budget_info.get('ideal', 0):.0f} (约束: ≥¥{all_constraints[comp]:.0f})")
                else:
                    print(f"   💰 {comp}: ¥{budget_info.get('ideal', 0):.0f}")
            
            # ?
            state["component_budgets"] = component_budgets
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
            
            print(f"警告 模组化约束通过")
            print(f"警告 模组化约束通过")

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
            print(f"警告 : {e}")
            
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
        print("🤖 AI预算师启动 - 分析用户需求...")
        if LOGGING_AVAILABLE:
            logger = get_project_logger("LangGraphFlow")
            logger.info("🤖 AI预算师启动 - 分析用户需求")
        
        # 
        print(f"警告 : budget={budget} (type: {type(budget)})")
        print(f"警告 : bedrock_costs={bedrock_costs} (type: {type(bedrock_costs)})")
        if bedrock_costs:
            for k, v in bedrock_costs.items():
                print(f"警告 bedrock_costs[{k}] = {v} (type: {type(v)})")
        discretionary_budget = float(discretionary_budget)

        try:
            # ?
            all_components = ["cpu", "motherboard", "gpu", "ram", "storage", "psu", "cooler", "case"]
            if required_components:
                selected_components = [comp for comp in required_components if comp in all_components]
                excluded_components = [comp for comp in all_components if comp not in selected_components]
                print(f"警告 用户选择的组件: {selected_components}")
                print(f"警告 : {excluded_components}")
            else:
                selected_components = all_components
                excluded_components = []
                            
            # 
            component_name_mapping = {
                "cpu": "CPU/处理器", "motherboard": "主板", "gpu": "显卡", "ram": "内存",
                "storage": "存储/硬盘", "psu": "电源", "case": "机箱", "cooler": "散热器"
            }
            
            # 构建动态组件需求描述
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
            
            # ?
            if not platform_costs:
                platform_costs = await self._async_get_platform_entry_costs()
            
            # Build snapshot prompt section
            self._debug_log_method_presence('before_clean_call')
            snapshot_prompt_section = await self._build_snapshot_prompt_section_clean(db_snapshot, component_name_mapping)
# 快照预览（前200字）
            try:
                _snap_preview = (snapshot_prompt_section or '')
                _snap_preview = str(_snap_preview).replace('\n',' ').replace('\r',' ')
                print(f"数据库快照预览(前200字): {_snap_preview[:200]}")
            except Exception as _se:
                print(f"警告 快照预览打印失败: {_se}")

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
            prompt_template = await self._build_complete_budget_prompt_fixed(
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

            # 输出AI预算师原始回复，增强调试信息
            try:
                _preview = getattr(response, 'content', None)
                if _preview is None:
                    _preview = str(response)
                _preview_s = str(_preview)

                print(f"🤖 AI预算师输出:\n{_preview_s}")

                # 简化版预览用于其他地方
                _preview_compact = _preview_s.replace('\n',' ').replace('\r',' ')

                # 添加结构化日志记录响应预览
                if LOGGING_AVAILABLE:
                    log_langgraph_step("ai_budget_planner:RESPONSE_PREVIEW", {
                        "preview": _preview_compact[:1000],  # 限长，避免日志爆涨
                        "length": len(_preview_s)
                    }, "INFO")
            except Exception as _pe:
                print(f"警告 预算师输出预览打印失败: {_pe}")

            # Parse and return result
            result = await self._parse_budget_plan_response(response, selected_components)

            print("✅ AI预算师完成 - 策略制定成功")

            return result

        except Exception as e:
            print(f"\n❌ AI预算师执行失败: {e}")
            print("🔄 使用默认等比分配策略作为备选方案")
            return self._get_default_budget_plan(selected_components if required_components else all_components)
    
    async def _build_complete_budget_prompt(self, budget, purpose, preferences, detailed_use_case,
                                          component_requirement, personalization_info, snapshot_prompt_section,
                                          replan_prompt_section, platform_costs_section, market_price_info,
                                          total_min_cost, bedrock_costs, discretionary_budget, selected_components):
        """
        构建完整的AI预算规划prompt
        对应 nodes.py:1919-2137 的prompt_template构建逻辑
        """

        # 构建自由预算部分
        discretionary_section = ""
        if bedrock_costs and discretionary_budget > 0:
            try:
                bedrock_total = sum(float(v) if isinstance(v, (int, float)) else 0 for v in bedrock_costs.values())
                print(f"警告 个性化基石成本: ￥{bedrock_total:,.0f}")

                if discretionary_budget < 0:
                    print(f"警告 自由预算不足: {discretionary_budget}")

                discretionary_section = f'''**预算分解：**
- **总预算:** ￥{budget:.0f}
- **必需组件成本:** ￥{bedrock_total:.0f}
- **可用于优化的预算:** ￥{discretionary_budget:.0f}

预算分配策略:
1. **总预算:** {budget:.0f} 元
2. **自由预算:** {discretionary_budget:.0f} 元用于GPU/CPU升级
3. **策略:** 重点关注高性能影响组件

'''
            except Exception as e:
                print(f"警告 构建discretionary_section失败: {e}")
                discretionary_section = ""

        # 构建JSON格式部分
        if bedrock_costs and discretionary_budget > 0:
            # 新模式：基石+优化
            json_format_section = f'''**JSON输出格式 (新模式 - 基石+优化):**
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
    "storage": 0.05,
    "psu": 0.05,
    "cooler": 0.03,
    "case": 0.02
  }},
  "platform_recommendation": "DDR5",
  "reasoning": "【性能等级判定】根据总预算{budget}元，此配置定位为高端性能级游戏主机。【优化预算分配策略】总计{discretionary_budget:.0f}元的可优化预算中，我将50%（约{discretionary_budget*0.5:.0f}元）分配给GPU，25%（约{discretionary_budget*0.25:.0f}元）分配给CPU，将这两个核心组件从入门级提升至高端。剩余预算用于升级内存和电源，确保平台稳定。存储、主板和机箱使用基石预算即可满足需求，不分配额外优化预算。【平台推荐】考虑15%安全边际，确保预算分配能够应对市场价格波动。"
}}

** 关键要求：作为thinking模型，请在内部思考分析完成后，必须将最终的JSON结果输出到响应内容中！**
**不要只进行内部思考而不输出结果！必须输出完整的JSON到响应中！**

请直接输出上述JSON格式，不要包含任何其他文字说明或代码块标记！'''
        else:
            # 传统模式
            json_format_section = '''**重要：必须严格按照以下JSON格式输出，确保格式完整正确！**

**JSON输出格式 (传统模式):**
请注意：
1. 分配的是总预算的比例，总和必须为1.0
2. 必须包含所有三个字段：component_budgets_ratio, platform_recommendation, reasoning
3. 使用标准JSON格式，不要添加任何markdown代码块标记

{{
  "component_budgets_ratio": {{
    "cpu": 0.15,
    "gpu": 0.48,
    "motherboard": 0.12,
    "ram": 0.12,
    "storage": 0.05,
    "psu": 0.04,
    "cooler": 0.02,
    "case": 0.02
  }},
  "platform_recommendation": "DDR5",
  "reasoning": "【性能等级判定】根据总预算{budget}元判断配置级别。【预算分配策略】gaming目的下GPU获得最大份额48%，确保游戏性能。CPU分配15%保证不成为瓶颈。内存和主板各12%支持DDR5平台。存储、电源、散热、机箱分配基础预算满足需求。【平台推荐】根据预算水平推荐DDR5平台获得更好未来兼容性。"
}}

** 关键要求：请直接输出上述JSON格式，不要包含任何其他文字说明或代码块标记！**'''

        # 构建完整的prompt
        prompt_template = f"""
你是一位数据驱动的顶级电脑配置专家，你的核心任务是为用户打造最具性价比和合理性的配置。

** 你的核心目标**
在一个给定的预算下，为用户的**特定任务**找到**性能最强、最合理**的配置方案。你的目标是**最大化性价比**，把钱花在刀刃上。

{personalization_info}

** 重要：请启用深度思考模式 **
在回答之前，请花时间仔细思考和分析。你的预算分配决策将直接影响用户的配置质量。
请展示你的完整思考过程，包括：分析用户需求→研究市场数据→评估性能等级→制定策略→计算预算→验证合规性。

{snapshot_prompt_section}

** 预算分配黄金三角 (The Golden Trio of Budget Allocation) **
作为顶级专家，你必须始终基于以下三个核心原则进行综合决策，以制定出既满足当前需求又具备未来潜力的完美配置。

**原则一：通用目的原则 (The Purpose Principle) - 决定预算的"形状"**
- **这是最高准则！** 用户的通用目的 (`purpose`) 决定了预算分配的基本结构。
- **对于 `gaming`（游戏）目的**：**显卡(GPU)是性能的灵魂**。在确定了一个"够用且出色"的CPU后，剩余的性能预算**必须优先、且最大化地**分配给GPU。
- **对于 `production`（生产力）目的**：CPU、内存(RAM)通常是核心，预算应向它们倾斜。
- **对于 `ai`（人工智能）目的**：GPU（特别是显存容量）和内存(RAM)是核心。

**原则二：预算最大化原则 (The Budget Maximization Principle) - 决定配置的"高度"**
- 你的目标是**聪慧地花光用户的每一分钱**，打造出该预算下最强的机器。
- **更高预算 = 更强配置**：同样是"游戏"目的，20000元的预算必须配出比10000元预算强得多的电脑。

**原则三：具体场景原则 (The Specificity Principle) - 作为"智能微调"**
- 用户的具体任务 (`detailed_use_case`) 是用来**微调**预算分配，而不是**限制**性能上限。

** 用户需求分析**
- **通用目的**: {purpose}
- **具体任务**: {detailed_use_case if detailed_use_case else "未指定"}
- **预算约束**: ￥{budget}
- **组件需求**: {component_requirement}
- **用户偏好**: {preferences}

{discretionary_section}

{market_price_info}

{platform_costs_section}

{replan_prompt_section}

{json_format_section}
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
            print(f"警告 L3诊断执行失败: {e}")
            return {}
    
    def _get_default_budget_plan(self, components):
        """Get default budget allocation plan"""
        # 
        base_ratios = {
            "cpu": 0.25, "gpu": 0.35, "motherboard": 0.15, "ram": 0.10,
            "storage": 0.05, "psu": 0.04, "cooler": 0.02, "case": 0.01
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
            "platform_recommendation": "AUTO"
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
            return {"score": 5, "issues": ["?"]}
    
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
            return "?"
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
                "reason": "?"
            }
        elif root_cause == "":
            return {
                "action": "skip_component",
                "reason": "?"
            }
        else:
            return {
                "action": "backtrack",
                "reason": ""
            }


    async def _parse_budget_plan_response(self, response, selected_components):
        """解析AI预算规划回复，提取并校正 JSON（对齐同步版），返回规范化的 dict。
        要求字段：discretionary_budgets_ratio 或 component_budgets_ratio、reasoning、platform_recommendation。
        """
        import json, re
        try:
            # 1) 拿到文本
            response_text = getattr(response, 'content', None)
            if response_text is None:
                response_text = str(response)

            # 2) 抽取最后一个 JSON 对象
            matches = re.findall(r'\{[\s\S]*\}', response_text)
            if not matches:
                raise ValueError('未找到可解析的JSON片段')
            json_str = matches[-1]

            # 提取"思考内容"：取最后一个 JSON 片段之前的文本
            try:
                pre_json_idx = response_text.rfind(json_str)
                thinking_text = response_text[:pre_json_idx] if pre_json_idx != -1 else ""
                thinking_clean = thinking_text.strip()

                if thinking_clean:
                    thinking_oneline = thinking_clean.replace('\r', ' ').replace('\n', ' ')
                    print(f"🧠 AI思考过程: {thinking_oneline}")
                    if LOGGING_AVAILABLE:
                        logger = get_project_logger("LangGraphFlow")
                        logger.info(f"🧠 AI思考过程: {thinking_oneline}")
                        log_langgraph_step("ai_budget_planner:THINKING", {
                            "thinking_preview": thinking_clean[:1500],
                            "thinking_len": len(thinking_clean)
                        }, "INFO")
                else:
                    print("🧠 AI直接输出JSON，无思考过程")
                    if LOGGING_AVAILABLE:
                        log_langgraph_step("ai_budget_planner:THINKING", {
                            "thinking_preview": "无思考内容，直接输出JSON",
                            "thinking_len": 0
                        }, "INFO")
            except Exception as _te:
                print(f"警告 思考内容提取失败: {_te}")

            # 3) 直接解析，失败则容错修复
            try:
                plan = json.loads(json_str)
            except json.JSONDecodeError:
                fixed = json_str
                # 去除注释/尾逗号，补全大括号
                fixed = re.sub(r'//.*?\n', '\n', fixed)
                fixed = re.sub(r'/\*.*?\*/', '', fixed, flags=re.DOTALL)
                fixed = re.sub(r',\s*}', '}', fixed)
                fixed = re.sub(r',\s*]', ']', fixed)
                if fixed.count('{') > fixed.count('}'):
                    fixed += '}' * (fixed.count('{') - fixed.count('}'))
                plan = json.loads(fixed)

            # 4) 统一字段名，补全缺失项
            if 'discretionary_budgets_ratio' in plan:
                ratios = plan['discretionary_budgets_ratio']
            elif 'component_budgets_ratio' in plan:
                ratios = plan['component_budgets_ratio']
                plan['discretionary_budgets_ratio'] = ratios
            else:
                raise ValueError('缺少预算比例字段(discretionary_budgets_ratio/component_budgets_ratio)')

            if 'platform_recommendation' not in plan:
                plan['platform_recommendation'] = 'AUTO'

            # 5) 只保留所选组件，缺失按等比分配，且归一化到1.0
            selected = list(selected_components or [])
            if selected:
                filtered = {}
                for comp in selected:
                    filtered[comp] = float(ratios.get(comp, 0.0))
                missing = [c for c,v in filtered.items() if v == 0.0]
                if missing:
                    fill = 1.0 / len(selected)
                    for c in missing:
                        filtered[c] = fill
                total = sum(filtered.values()) or 1.0
                for c in filtered:
                    filtered[c] = filtered[c] / total
                plan['discretionary_budgets_ratio'] = filtered
                plan['component_budgets_ratio'] = dict(filtered)

            # 6) 简洁显示AI预算师的决策结果
            platform_rec = plan.get('platform_recommendation', 'AUTO')
            budget_ratios = plan.get('discretionary_budgets_ratio', {})

            print(f"\n📊 AI预算师分配结果:")
            if LOGGING_AVAILABLE:
                logger = get_project_logger("LangGraphFlow")
                logger.info("📊 AI预算师分配结果:")
            platform_msg = f"🎯 平台推荐: {platform_rec}"
            print(platform_msg)
            if LOGGING_AVAILABLE:
                logger.info(platform_msg)

            print(f"📋 组件分配:")
            for component, ratio in budget_ratios.items():
                percentage = ratio * 100
                ratio_line = f"   {component}: {ratio:.3f} ({percentage:.1f}%)"
                print(ratio_line)
                if LOGGING_AVAILABLE:
                    logger.info(ratio_line)

            sum_msg = f"✅ 比例总和: {sum(budget_ratios.values()):.3f}"
            print(sum_msg)
            if LOGGING_AVAILABLE:
                logger.info(sum_msg)

            # 记录预算比例到结构化日志
            if LOGGING_AVAILABLE:
                log_langgraph_step("ai_budget_planner:RATIOS", {
                    "keys": list(budget_ratios.keys()),
                    "sum": sum(budget_ratios.values())
                }, "INFO")

            return plan
        except Exception as e:
            # 兜底：等比分配
            print(f"警告 预算规划解析失败: {e}")
            default = {comp: 1.0 / max(len(selected_components or []), 1) for comp in (selected_components or ['cpu'])}
            return {
                'discretionary_budgets_ratio': default,
                'component_budgets_ratio': dict(default),
                'platform_recommendation': 'AUTO',
            }    # ================================
    # AI
    # ================================
    
    async def _async_get_real_time_component_prices(self, components):
        """
        Get real-time component prices
        Reference: nodes.py line 1596 get_real_time_component_prices
        """
        try:
            # ?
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

            # 🔧 并行查询各组件的市场选项
            query_tasks = []
            for component in components:
                if component in component_mapping:
                    label = component_mapping[component]

                    # 
                    min_query = f"MATCH (n:{label}) RETURN min(n.price) AS min_price"
                    max_query = f"MATCH (n:{label}) RETURN max(n.price) AS max_price"
                    count_query = f"MATCH (n:{label}) RETURN count(n) AS count"

                    # ?
                    query_tasks.extend([
                        self.async_manager.async_execute_neo4j_query(min_query, {}),
                        self.async_manager.async_execute_neo4j_query(max_query, {}),
                        self.async_manager.async_execute_neo4j_query(count_query, {})
                    ])

            # 为日志打印提供占位变量，避免未定义变量导致异常
            query = "批量聚合统计"

            # 
            if query_tasks:
                print(f"警告 预检查查询: {query}")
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
                            print(f"  📊 {component}: ¥{min_price:.0f} - ¥{max_price:.0f} ({count}个产品)")

                        except Exception as e:
                            print(f"  ❌ 查询{component}价格失败: {e}")
                            price_info[component] = {"min_price": 0, "max_price": 0, "count": 0}

            # ?
            if price_info:
                from async_cache_manager import cache_async_market_snapshot
                await cache_async_market_snapshot(components, price_info, "component_prices")
                
            return price_info

        except Exception as e:
            print(f"❌ 执行失败: {e}")
            return {}
    
    async def _async_get_database_snapshot(self, components):
        """
        ?
        budget_planner.py:325get_database_snapshot
        """
        try:
            # ?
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

            # 🔧 并行查询各组件的详细信息
            component_tasks = []
            for component in components:
                if component in component_mapping:
                    component_tasks.append(
                        self._async_process_component_snapshot(component, component_mapping[component])
                    )
            print('[OPT] Expert optimizer reasoning: LLM call completed')

            # 
            if component_tasks:
                print("开始聚合数据库快照统计")
                print("警告 正在生成数据库快照（聚合统计）")
                component_results = await asyncio.gather(*component_tasks, return_exceptions=True)

                # 
                for i, component in enumerate([c for c in components if c in component_mapping]):
                    if i < len(component_results) and not isinstance(component_results[i], Exception):
                        snapshot[component] = component_results[i]
                        if component_results[i] and 'price_dist' in component_results[i]:
                            price_dist = component_results[i]['price_dist']
                            print(f"  📊 {component} : ¥{price_dist.get('min', 0):.0f}-¥{price_dist.get('max', 0):.0f}, 中位¥{price_dist.get('median', 0):.0f}")
                            print(f"  {component}: 最低{price_dist.get('min', 0):.0f}-最高{price_dist.get('max', 0):.0f}，中位价{price_dist.get('median', 0):.0f}")
                    else:
                        print(f"  ❌ 获取{component}数据失败")

            # ?
            if snapshot:
                from async_cache_manager import cache_async_market_snapshot
                await cache_async_market_snapshot(components, snapshot, "database_snapshot")
                
            return snapshot

        except Exception as e:
            print(f"❌ 执行失败: {e}")
            return {}

    async def _async_process_component_snapshot(self, component, label):
        """Function description"""
        try:
            component_data = {}

            # 1. ?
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

            # ?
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
                # ?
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
                # ?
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
                # ?vs 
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
                # ?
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

            # 🔧 执行并行异步查询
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
            print(f"警告 {component} : {e}")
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
                    component_data['features'] = {'显存容量(GB)': sorted([res['feature'] for res in result_map["vram_query"] if res.get('feature')])}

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
                    component_data['features'] = {'核心数': sorted([res['feature'] for res in result_map["core_query"] if res.get('feature')])}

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
                    component_data['features'] = {'容量(GB)': sorted([res['feature'] for res in result_map["cap_query"] if res.get('feature')])}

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
                    component_data['features'] = {'容量(GB)': sorted([res['feature'] for res in result_map["storage_cap_query"] if res.get('feature')])}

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
                    component_data['features'] = {'功率(W)': sorted([res['feature'] for res in result_map["power_feature_query"] if res.get('feature')])}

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
    # ?
    # ================================

    async def _async_get_platform_entry_costs(self):
        """
        DDR4DDR5
        budget_planner.py:632get_platform_entry_costs
        """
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

            # 🔧 并行执行DDR4和DDR5 CPU查询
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
                print(f"  平台成本 DDR4: CPU {min_cpu_price:.0f} +  {min_mb_price:.0f} = {min_cpu_price + min_mb_price:.0f}")
            else:
                platform_costs["DDR4"] = {"min_cpu_price": 0, "min_mb_price": 0, "total_entry_cost": 0}
                print("  平台成本 DDR4：无数据")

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
                print(f"  平台成本 DDR5: CPU {min_cpu_price:.0f} +  {min_mb_price:.0f} = {min_cpu_price + min_mb_price:.0f}")
            else:
                platform_costs["DDR5"] = {"min_cpu_price": 0, "min_mb_price": 0, "total_entry_cost": 0}
                print("  平台成本 DDR5：无数据")

            return platform_costs

        except Exception as e:
            print(f"❌ 执行失败: {e}")
            # 
            return {
                "DDR4": {"min_cpu_price": 500, "min_mb_price": 300, "total_entry_cost": 800},
                "DDR5": {"min_cpu_price": 800, "min_mb_price": 500, "total_entry_cost": 1300}
            }

    async def _async_execute_l3_diagnosis(self, failed_component: str, state: GraphState) -> dict:
        """
        L3
        nodes.py:2652execute_l3_diagnosis
        """
        print(f"🔍 启动L3级诊断: {failed_component}")

        try:
            diagnosis = {
                "component": failed_component,
                "timestamp": datetime.now().isoformat(),
                "diagnosis_level": "L3",
                "issues": [],
                "recommendations": []
            }

            # ?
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

            print(f"L3诊断统计: issues={len(diagnosis.get('issues', []))}, recommendations={len(diagnosis.get('recommendations', []))}")

            # 🔧 L3无限制选择：尝试无价格限制的组件选择
            try:
                component_result = await self._async_try_unlimited_component_selection(failed_component, state)
                if component_result:
                    diagnosis["action"] = "select_component"
                    diagnosis["component"] = component_result
                    component_name = f"{component_result.get('brand', '')} {component_result.get('name', 'Unknown')}".strip()
                    print(f"✅ L3诊断成功：找到兼容的{failed_component} -> {component_name}")
                else:
                    diagnosis["action"] = "impossible_constraints"
                    diagnosis["reason"] = f"L3诊断未找到兼容的{failed_component}产品"
                    print(f"❌ L3诊断判定约束不可能：{failed_component}")
            except Exception as e:
                print(f"警告 L3诊断执行失败: {e}")
                diagnosis["action"] = "failed"
                diagnosis["reason"] = f"L3执行异常: {str(e)}"

            return diagnosis

        except Exception as e:
            print(f"警告 L3: {e}")
            return {
                "component": failed_component,
                "timestamp": datetime.now().isoformat(),
                "diagnosis_level": "L3",
                "issues": [f"? {str(e)}"],
                "recommendations": [""],
                "action": "failed",
                "reason": f"L3? {str(e)}"
            }

    async def _async_try_unlimited_component_selection(self, component_type: str, state: GraphState) -> dict:
        """
        L3 无价格限制搜索（与同步逻辑对齐）：不使用 allowed_max；接受阈值=ideal*1.15
        """
        try:
            print(f"=== 查询{component_type}最低兼容价（L3） ===")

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

            # 兼容性过滤（精简版，与同步一致的关键约束）
            if component_type == "motherboard" and "cpu" in locked_components:
                cpu_socket = locked_components["cpu"].get("socket")
                if cpu_socket:
                    compatibility_filters.append(f"n.socket = '{cpu_socket}'")
            elif component_type == "cpu" and "motherboard" in locked_components:
                mb_socket = locked_components["motherboard"].get("socket")
                if mb_socket:
                    compatibility_filters.append(f"n.socket = '{mb_socket}'")
            elif component_type == "cooler" and "cpu" in locked_components:
                cpu_socket = locked_components["cpu"].get("socket")
                if cpu_socket:
                    compatibility_filters.append(f"n.supported_sockets CONTAINS '{cpu_socket}'")
                cpu_tdp_str = locked_components["cpu"].get("tdp_watt", "0")
                import re
                m = re.search(r'(\d+)', str(cpu_tdp_str))
                if m:
                    cpu_tdp = int(m.group(1))
                    # 危机模式下TDP余量从+20W降低到+10W
                    in_crisis = state.get("crisis_mode", False)
                    tdp_margin = 10 if in_crisis else 20
                    compatibility_filters.append(f"n.tdp_rating_watt >= {cpu_tdp + tdp_margin}")
                    if in_crisis:
                        print(f"🔥 危机模式：散热器兼容性TDP要求放松至CPU+{tdp_margin}W")

                # Case-driven prefilters: air cooler height and AIO radiator support - 始终执行物理兼容性约束
                pc_case = locked_components.get("case")
                in_crisis = state.get("crisis_mode", False)
                if pc_case:
                    def _parse_mm_val(v):
                        try:
                            mm = re.search(r'(\d+(?:\.\d+)?)', str(v or ''))
                            return float(mm.group(1)) if mm else 0.0
                        except Exception:
                            return 0.0

                    case_height_limit = _parse_mm_val(
                        pc_case.get('max_cpu_cooler_height_mm') or pc_case.get('cooler_clearance_mm') or pc_case.get('cpu_cooler_clearance_mm')
                    )
                    case_aio_support = _parse_mm_val(
                        pc_case.get('AIO_support') or pc_case.get('aio_support') or pc_case.get('max_radiator_size_mm') or pc_case.get('radiator_support_mm')
                    )

                    air_cond = "(n.type <> 'AIO' OR n.type IS NULL)"
                    if case_height_limit > 0:
                        # Use only height_mm to avoid UnknownPropertyKeyWarning; DB schema lacks cooler_height_mm
                        air_cond = f"({air_cond} AND toFloat(n.height_mm) <= {case_height_limit})"

                    if case_aio_support <= 0:
                        # Case does not support AIO: restrict to compliant air coolers
                        compatibility_filters.append(air_cond)
                    else:
                        # Case supports AIO: allow either compliant AIO or compliant air
                        aio_cond = f"(n.type = 'AIO' AND toFloat(n.radiator_size_mm) <= {case_aio_support})"
                        compatibility_filters.append(f"({aio_cond} OR {air_cond})")

                    if in_crisis:
                        print(f"🔥 危机模式：机箱尺寸约束保持执行（物理兼容性优先）- 高度≤{case_height_limit}mm, AIO≤{case_aio_support}mm")
            elif component_type == "ram" and "motherboard" in locked_components:
                mb_ram_type = locked_components["motherboard"].get("ram_type_supported")
                if mb_ram_type:
                    compatibility_filters.append(f"n.ram_type = '{mb_ram_type}'")
            elif component_type == "psu" and "cpu" in locked_components and "gpu" in locked_components:
                import re
                cpu_tdp_str = locked_components["cpu"].get("tdp_watt", "0")
                gpu_tdp_str = locked_components["gpu"].get("tdp_watt", "0")
                cpu_match = re.search(r'(\d+)', str(cpu_tdp_str))
                gpu_match = re.search(r'(\d+)', str(gpu_tdp_str))
                cpu_tdp = int(cpu_match.group(1)) if cpu_match else 0
                gpu_tdp = int(gpu_match.group(1)) if gpu_match else 0
                min_power = cpu_tdp + gpu_tdp + 100
                compatibility_filters.append("CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= %d" % min_power)

            # 构建并执行查询（无价格限制）
            base_query = f"MATCH (n:{label})"
            if compatibility_filters:
                base_query += " WHERE " + " AND ".join(compatibility_filters)
            # L3: add personalization base filters (color/brand/form-factor) similar to sync implementation
            try:
                personalization_data = state.get("personalization_data", {}) or {}
                from enhanced_personalization import build_personalization_base_filters
                p_filters = build_personalization_base_filters(label, personalization_data)
                if p_filters:
                    if " WHERE " in base_query:
                        base_query += " AND " + p_filters
                    else:
                        base_query += " WHERE " + p_filters
            except Exception as _e_l3_pf:
                print(f"L3个性化过滤构建失败: {_e_l3_pf}")
            search_query = base_query + " RETURN n ORDER BY n.price ASC LIMIT 20"
            print(f"📋 L3数据库查询: {search_query}")
            results = await self.async_manager.async_execute_neo4j_query(search_query, {})
            if not results:
                print(f"❌ L3数据库查询无结果: {component_type}")
                return None
            if isinstance(results[0], dict) and 'n' in results[0]:
                print(f"✅ L3数据库查询成功: 找到 {len(results)} 个候选产品")
                results = [r['n'] for r in results if r.get('n')]
            else:
                print(f"✅ L3数据库查询成功: 找到 {len(results)} 个候选产品")

            # 预算阈值（同步：ideal*1.15）
            ideal_budget_raw = state.get("component_budgets", {}).get(component_type, {}).get("ideal")
            ideal_budget = float(ideal_budget_raw) if isinstance(ideal_budget_raw, (int, float)) else None
            acceptable_threshold = (ideal_budget * 1.15) if ideal_budget is not None else None
            print(f"L3预算参考: 理想预算¥{(ideal_budget or 0):.0f} 可接受上限¥{(acceptable_threshold or 0):.0f}")

            # 过滤可接受选项并选取最接近 ideal 的项
            valid_options = []
            validation_failures = []
            print(f"🔍 开始兼容性验证阶段: 检查 {len(results)} 个候选产品")

            for comp in results:
                if not comp:
                    continue
                price = comp.get('price', 0)
                comp_name = f"{comp.get('brand', '')} {comp.get('name', 'Unknown')}".strip()
                try:
                    price = float(price)
                except (TypeError, ValueError):
                    print(f"❌ 价格解析失败: {comp_name}")
                    continue

                if acceptable_threshold is not None and price <= acceptable_threshold:
                    # 在 L3 路径补充整体兼容性校验，避免选出与机箱不兼容的散热器等
                    is_compatible_ok = True
                    try:
                        if getattr(self, 'compatibility_checker', None):
                            temp_locked = dict(state.get('locked_components', {}))
                            temp_locked[component_type] = comp
                            temp_state = dict(state)
                            temp_state['locked_components'] = temp_locked
                            comp_res = await self.compatibility_checker.async_validate_compatibility(temp_state)
                            if not comp_res.get('is_compatible', True):
                                is_compatible_ok = False
                                issues = comp_res.get('issues', []) or []
                                msg = ''
                                if issues:
                                    i0 = issues[0]
                                    if isinstance(i0, dict):
                                        msg = i0.get('message') or i0.get('description') or str(i0)
                                    else:
                                        msg = str(i0)
                                print(f"❌ 兼容性验证失败: {comp_name} (¥{price}) - {msg}")
                                validation_failures.append(f"{comp_name}: {msg}")
                            else:
                                print(f"✅ 兼容性验证通过: {comp_name} (¥{price})")
                    except Exception as _e_l3_comp:
                        # 兼容性校验异常时，保守起见不过滤该项
                        print(f"⚠️  兼容性检查异常，跳过过滤: {comp_name} - {_e_l3_comp}")
                        is_compatible_ok = True

                    if is_compatible_ok:
                        valid_options.append((comp, price))
                else:
                    print(f"💰 超出预算上限: {comp_name} (¥{price} > ¥{acceptable_threshold})")
            if not valid_options:
                print(f"📊 兼容性验证结果汇总:")
                if validation_failures:
                    print(f"   - 验证失败的产品 ({len(validation_failures)}个):")
                    for failure in validation_failures:
                        print(f"     • {failure}")
                else:
                    print(f"   - 所有候选产品均超出预算上限")
                print(f"❌ L3诊断最终结果: {component_type} - 无可用产品")
                return None

            target_price = ideal_budget if ideal_budget is not None else sum(p for _,p in valid_options)/len(valid_options)
            best_option, best_price = min(valid_options, key=lambda item: abs(item[1] - target_price))
            price_ratio = (best_price / ideal_budget) if ideal_budget else None
            option_name = f"{best_option.get('brand', '')} {best_option.get('name', '')}".strip()
            if price_ratio is not None:
                print(f"🎯 L3最佳选择: {option_name} - ¥{best_price:.0f} ({price_ratio:.1%})")
            else:
                print(f"🎯 L3最佳选择: {option_name} - ¥{best_price:.0f}")
            return best_option
        except Exception as e:
            print(f"警告 L3: {e}")
            return None

    async def _async_get_minimum_compatible_price(self, component_type: str, state: GraphState) -> float:
        """
        ?
        nodes.py:524get_minimum_compatible_price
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
                print(f"警告 : {component_type}")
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
                        print(f"警告 最低价格查询：应用AMD平台频率限制 < 7000MHz")
                    elif is_intel_platform:
                        query += " AND n.speed_mhz <= 8000"
                        print(f"警告 最低价格查询：应用Intel平台频率限制 ≤ 8000MHz")
                    else:
                        query += " AND n.speed_mhz < 7000"
                        print(f"警告 最低价格查询：应用AMD平台频率限制 < 7000MHz")

                query += f" RETURN min(n.price) AS min_price"

            elif component_type == "storage":
                # 放宽存储兼容性：仅限定为M.2/NVMe（PCIe家族），不再受主板代际限制
                # 支持 PCIe 3.0/4.0/5.0，排除 SATA
                query += " AND (n.interface STARTS WITH 'PCIe') RETURN min(n.price) AS min_price"

            elif component_type == "cpu":
                if state.get("gpu_dropped", False):
                    query += " AND n.has_igpu = true"
                query += f" RETURN min(n.price) AS min_price"

            elif component_type == "motherboard":
                if "cpu" in state.get("locked_components", {}):
                    cpu_socket = state["locked_components"]["cpu"].get("socket")
                    if cpu_socket:
                        query += f" AND n.socket = '{cpu_socket}'"

                # AI 平台
                ai_platform = state.get("ai_platform_recommendation", "")
                if ai_platform and ai_platform.upper() in ["DDR4", "DDR5"]:
                    query += f" AND n.ram_type_supported = '{ai_platform.upper()}'"

                # 主板板型偏好（与选择阶段一致）
                try:
                    pz = state.get("personalization_data", {}) or {}
                    target_ff = ((pz.get('form_factor_preferences') or {}).get('motherboard') or None)
                    if (not target_ff) and ('case' in (state.get('locked_components', {}) or {})):
                        cff = (state['locked_components']['case'].get('supported_form_factors') or '')
                        if self._normalize_form_factor(cff) == 'ITX':
                            target_ff = 'ITX'
                    if target_ff:
                        up = (str(target_ff) or '').upper()
                        if 'ITX' in up:
                            query += " AND n.form_factor = 'ITX'"
                        elif ('MATX' in up) or ('MICRO' in up) or ('M-ATX' in up):
                            query += " AND n.form_factor = 'MATX'"
                        elif 'ATX' in up:
                            query += " AND n.form_factor = 'ATX'"
                        print(f"[FF] motherboard precheck ff={up}")
                    else:
                        # 默认非 ITX：当用户未给出主板尺寸偏好，且未被机箱强制为 ITX 时，排除 ITX 主板
                        query += " AND n.form_factor IN ['ATX','MATX']"
                        print(f"[FF] motherboard precheck default: exclude ITX, allow ATX/MATX")
                except Exception as _e_mb_ff2:
                    print(f'  - 主板板型预检异常: {_e_mb_ff2}')

                query += " RETURN min(n.price) AS min_price"

            elif component_type == "cooler":
                if "cpu" in state.get("locked_components", {}):
                    cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
                    import re
                    match = re.search(r'(\d+)', str(cpu_tdp_str))
                    if match:
                        cpu_tdp = int(match.group(1))
                        # 危机模式下TDP余量从+20W降低到+10W
                        in_crisis = state.get("crisis_mode", False)
                        tdp_margin = 10 if in_crisis else 20
                        query += f" AND n.tdp_rating_watt >= {cpu_tdp + tdp_margin}"
                        if in_crisis:
                            print(f"🔥 危机模式：散热器最低价格TDP要求放松至CPU+{tdp_margin}W")
                query += f" RETURN min(n.price) AS min_price"

            elif component_type == "case":
                # 优先使用个性化板型偏好，其次回退到主板板型
                pz = state.get("personalization_data", {})
                target_ff, _no_ff = self._resolve_form_factor_target(pz, "case", "motherboard")
                clause = self._build_case_form_factor_clause(target_ff) if target_ff else None
                if not clause and "motherboard" in state.get("locked_components", {}):
                    mb_form = state["locked_components"]["motherboard"].get("form_factor")
                    clause = self._build_case_form_factor_clause(mb_form)
                source = "personalization" if target_ff else ("motherboard" if ("motherboard" in state.get("locked_components", {})) else "default")
                _mb = (state.get('locked_components', {}).get('motherboard', {}) or {})
                print(f"[FF] case precheck source={source} ff={(target_ff or _mb.get('form_factor'))} clause={clause}")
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

                min_wattage = total_tdp + 200  # 增加功率余量到200W
                query += f" AND CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= {min_wattage}"
                query += " RETURN min(n.price) AS min_price"

            elif component_type == "gpu":
                # GPU
                query += " RETURN min(n.price) AS min_price"

            else:
                # 
                query += " RETURN min(n.price) AS min_price"

            print(f"警告 预检查查询: {query}")

            # 
            result = await self.async_manager.async_execute_neo4j_query(query, {})

            if result and len(result) > 0:
                min_price = result[0].get("min_price")
                if min_price is not None:
                    print(f"警告 预检查结果 {component_type} min_price: {min_price:.0f}")
                    return float(min_price)

            print(f"警告 {component_type} ")
            return None

        except Exception as e:
            print(f"❌ 执行失败: {e}")
            return None

    async def _async_get_maximum_compatible_price(self, component_type: str, state: GraphState) -> float:
        """
        ?
        nodes.py:719get_maximum_compatible_price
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
                        print(f"警告 最低价格查询：应用AMD平台频率限制 < 7000MHz")
                    elif is_intel_platform:
                        query += " AND n.speed_mhz <= 8000"
                        print(f"警告 最低价格查询：应用Intel平台频率限制 ≤ 8000MHz")
                    else:
                        query += " AND n.speed_mhz < 7000"
                        print(f"警告 最低价格查询：应用AMD平台频率限制 < 7000MHz")

            elif component_type == "storage":
                # 放宽存储兼容性：仅限定为M.2/NVMe（PCIe家族），不再受主板代际限制
                query += " AND (n.interface STARTS WITH 'PCIe')"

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
                # 主板板型偏好（与选择阶段一致）
                try:
                    pz = state.get("personalization_data", {}) or {}
                    target_ff = ((pz.get('form_factor_preferences') or {}).get('motherboard') or None)
                    if (not target_ff) and ('case' in (state.get('locked_components', {}) or {})):
                        cff = (state['locked_components']['case'].get('supported_form_factors') or '')
                        if self._normalize_form_factor(cff) == 'ITX':
                            target_ff = 'ITX'
                    if target_ff:
                        up = (str(target_ff) or '').upper()
                        if 'ITX' in up:
                            query += " AND n.form_factor = 'ITX'"
                        elif ('MATX' in up) or ('MICRO' in up) or ('M-ATX' in up):
                            query += " AND n.form_factor = 'MATX'"
                        elif 'ATX' in up:
                            query += " AND n.form_factor = 'ATX'"
                        print(f"[FF] motherboard candidates ff={up}")
                    else:
                        # 默认非 ITX：当用户未给出主板尺寸偏好，且未被机箱强制为 ITX 时，排除 ITX 主板
                        query += " AND n.form_factor IN ['ATX','MATX']"
                        print(f"[FF] motherboard candidates default: exclude ITX, allow ATX/MATX")
                except Exception as _e_mb_ff3:
                    print(f'  - 主板板型候选异常: {_e_mb_ff3}')
                    if ai_platform:
                        print(f"警告 AI平台感知：按{ai_platform.upper()}平台筛选主板")

            elif component_type == "cooler":
                if "cpu" in state.get("locked_components", {}):
                    cpu_tdp_str = state["locked_components"]["cpu"].get("tdp_watt", "0")
                    import re
                    match = re.search(r'(\d+)', str(cpu_tdp_str))
                    if match:
                        cpu_tdp = int(match.group(1))
                        # 危机模式下TDP余量从+20W降低到+10W
                        in_crisis = state.get("crisis_mode", False)
                        tdp_margin = 10 if in_crisis else 20
                        query += f" AND n.tdp_rating_watt >= {cpu_tdp + tdp_margin}"
                        if in_crisis:
                            print(f"🔥 危机模式：散热器最高价格TDP要求放松至CPU+{tdp_margin}W")

            elif component_type == "case":
                # 1) 优先使用个性化板型偏好，其次回退到主板板型
                pz = state.get("personalization_data", {})
                target_ff, _no_ff = self._resolve_form_factor_target(pz, "case", "motherboard")
                clause = self._build_case_form_factor_clause(target_ff) if target_ff else None
                if not clause and "motherboard" in state.get("locked_components", {}):
                    mb_form = state["locked_components"]["motherboard"].get("form_factor")
                    clause = self._build_case_form_factor_clause(mb_form)
                src = "personalization" if target_ff else ("motherboard" if ("motherboard" in state.get("locked_components", {})) else "default")
                _mb = (state.get('locked_components', {}).get('motherboard', {}) or {})
                print(f"[FF] case candidates source={src} ff={(target_ff or _mb.get('form_factor'))} clause={clause}")
                if clause:
                    query += f" AND {clause}"

                # 2) 基于散热器尺寸的机箱兼容性过滤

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

                min_wattage = total_tdp + 200  # 增加功率余量到200W
                query += f" AND CASE WHEN n.wattage IS NULL THEN 0 WHEN toString(n.wattage) CONTAINS 'W' THEN toInteger(replace(toString(n.wattage), 'W', '')) ELSE toInteger(n.wattage) END >= {min_wattage}"

            #
            query += " RETURN max(n.price) AS max_price"

            print(f"警告 预检查查询: {query}")

            # 
            result = await self.async_manager.async_execute_neo4j_query(query, {})

            if result and len(result) > 0:
                max_price = result[0].get("max_price")
                if max_price is not None:
                    print(f"警告 预检查结果 {component_type} max_price: {max_price:.0f}")
                    return float(max_price)

            print(f"警告 {component_type} ")
            return None

        except Exception as e:
            print(f"❌ 执行失败: {e}")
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
            issues.append(f"CPU? {e}")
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
                    issues.append(f"GPU? {gpu_budget}, 1000")
                    recommendations.append("GPU?")
            elif "" in purpose or "render" in purpose.lower():
                if gpu_budget < 1500:
                    issues.append(f"GPU? {gpu_budget}, 1500")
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
                    issues.append(f"? {avg_vram:.1f}GB, 8GB+")
                    recommendations.append("GPU")

        except Exception as e:
            issues.append(f"GPU? {e}")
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
            issues.append(f"? {e}")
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
                    issues.append(f"? {ram_budget}, 16GB")
                    recommendations.append("8GB")
            elif "" in purpose or "" in purpose:
                if ram_budget < 600:
                    issues.append(f"? {ram_budget}, 32GB")
                    recommendations.append("")

            # ?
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
            issues.append(f"? {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    async def _async_diagnose_storage_issues(self, state: GraphState) -> dict:
        """"""
        issues = []
        recommendations = []

        try:
            storage_budget = state.get("budget_allocation", {}).get("storage", 0)

            if storage_budget < 300:
                issues.append(f"? {storage_budget}, 300")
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
                    recommendations.append("?")
                elif avg_capacity < 500:
                    issues.append(f": {avg_capacity:.0f}GB")
                    recommendations.append("500GB?")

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

            # GPU?
            if selected_gpu:
                gpu_model = selected_gpu.get("model", "")
                estimated_wattage = 650  # 

                if "RTX 4090" in gpu_model or "RTX 4080" in gpu_model:
                    estimated_wattage = 850
                elif "RTX 4070" in gpu_model or "RTX 4060" in gpu_model:
                    estimated_wattage = 650
                elif "RTX 3060" in gpu_model or "GTX" in gpu_model:
                    estimated_wattage = 550

                # ?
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
            issues.append(f"? {e}")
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

                # ?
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
            issues.append(f"? {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    async def _async_diagnose_case_issues(self, state: GraphState) -> dict:
        """Function description"""
        issues = []
        recommendations = []

        try:
            case_budget = state.get("budget_allocation", {}).get("case", 0)

            if case_budget < 200:
                issues.append(f": {case_budget}, ?00+")
                recommendations.append("")

            # ?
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
            issues.append(f"? {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    async def _async_diagnose_generic_issues(self, component: str, state: GraphState) -> dict:
        """Function description"""
        issues = []
        recommendations = []

        try:
            budget_allocation = state.get("budget_allocation", {})
            component_budget = budget_allocation.get(component, 0)

            if component_budget <= 0:
                issues.append(f"{component}")
                recommendations.append("?")
            elif component_budget < 100:
                issues.append(f"{component}: {component_budget}")
                recommendations.append("")

        except Exception as e:
            issues.append(f"{component}? {e}")
            recommendations.append("")

        return {"issues": issues, "recommendations": recommendations}

    # ================================
    # prompt
    # ================================
    async def _build_snapshot_prompt_section(self, db_snapshot, component_name_mapping):
        """构建用于 AI 预算规划的“数据库实时快照”提示片段（对齐同步模式的文案与结构）"""
        try:
            section = "\n**警示 内部数据参考：数据库实时快照(Your Ground Truth) 警示**\n"
            section += "你必须严格依据以下数据进行所有预算和性能等级的判断，其中中位价是判断主流价位产品的核心基准。\n"
            
            def _to_float(v):
                try:
                    if isinstance(v, (int, float)): return float(v)
                    if isinstance(v, dict): return 0.0
                    return float(v) if v is not None else 0.0
                except Exception:
                    return 0.0
            
            def _to_int(v):
                try:
                    if isinstance(v, int): return v
                    return int(v) if v is not None else 0
                except Exception:
                    return 0
            
            for comp, data in (db_snapshot or {}).items():
                if not isinstance(data, dict):
                    continue
                p = (data.get("price_dist") or {})
                min_price = _to_float(p.get("min"))
                median_price = _to_float(p.get("median"))
                max_price = _to_float(p.get("max"))
                q1_price = _to_float(p.get("q1"))
                q3_price = _to_float(p.get("q3"))
                count = _to_int(p.get("count"))
                
                section += f"\n**- {component_name_mapping.get(comp, comp)}:**\n"
                section += (
                    f"  - **整体价格分布**: 最低¥{min_price:.0f}, 主流(中位价)¥{median_price:.0f}, 最高¥{max_price:.0f}\n"
                    f"  - (25%-75%价格区间: ¥{q1_price:.0f} - ¥{q3_price:.0f}, 产品总数: {count}个)\n"
                )
                
                # 品牌分类
                brands = data.get("brands")
                if isinstance(brands, dict) and brands:
                    items = []
                    for brand, bd in brands.items():
                        m = _to_float((bd or {}).get("median"))
                        c = _to_int((bd or {}).get("count"))
                        items.append(f"{brand}(中位价¥{m:.0f}, {c}个)")
                    if items:
                        section += "  - **品牌分类**: " + ", ".join(items) + "\n"
                
                # 平台分类
                plats = data.get("platforms")
                if isinstance(plats, dict) and plats:
                    items = []
                    for plat, pd in plats.items():
                        m = _to_float((pd or {}).get("median"))
                        c = _to_int((pd or {}).get("count"))
                        items.append(f"{plat}(中位价¥{m:.0f}, {c}个)")
                    if items:
                        section += "  - **平台分类**: " + ", ".join(items) + "\n"
                
                # 类型分类
                types = data.get("types")
                if isinstance(types, dict) and types:
                    items = []
                    for tname, td in types.items():
                        m = _to_float((td or {}).get("median"))
                        c = _to_int((td or {}).get("count"))
                        items.append(f"{tname}(中位价¥{m:.0f}, {c}个)")
                    if items:
                        section += "  - **类型分类**: " + ", ".join(items) + "\n"
                
                # 内存类型
                mems = data.get("memory_types")
                if isinstance(mems, dict) and mems:
                    items = []
                    for mt, md in mems.items():
                        m = _to_float((md or {}).get("median"))
                        c = _to_int((md or {}).get("count"))
                        items.append(f"{mt}(中位价¥{m:.0f}, {c}个)")
                    if items:
                        section += "  - **内存类型**: " + ", ".join(items) + "\n"
                
                # 接口类型
                ifaces = data.get("interfaces")
                if isinstance(ifaces, dict) and ifaces:
                    items = []
                    for iface, idata in ifaces.items():
                        m = _to_float((idata or {}).get("median"))
                        c = _to_int((idata or {}).get("count"))
                        items.append(f"{iface}(中位价¥{m:.0f}, {c}个)")
                    if items:
                        section += "  - **接口类型**: " + ", ".join(items) + "\n"
                
                # 功率档位
                powers = data.get("power_ranges")
                if isinstance(powers, dict) and powers:
                    items = []
                    for pr, prd in powers.items():
                        m = _to_float((prd or {}).get("median"))
                        c = _to_int((prd or {}).get("count"))
                        items.append(f"{pr}(中位价¥{m:.0f}, {c}个)")
                    if items:
                        section += "  - **功率档位**: " + ", ".join(items) + "\n"
                
                # 版型规格
                forms = data.get("form_factors")
                if isinstance(forms, dict) and forms:
                    items = []
                    for ff, fd in forms.items():
                        m = _to_float((fd or {}).get("median"))
                        c = _to_int((fd or {}).get("count"))
                        items.append(f"{ff}(中位价¥{m:.0f}, {c}个)")
                    if items:
                        section += "  - **版型规格**: " + ", ".join(items) + "\n"
                
                # 其他可选特性
                feats = data.get("features")
                if isinstance(feats, dict) and feats:
                    for fname, values in feats.items():
                        if isinstance(values, list) and len(values) <= 10:
                            section += f"  - **可选{fname}**: {values}\n"
                        elif isinstance(values, list) and values:
                            section += f"  - **{fname}范围**: {values[0]} - {values[-1]} (共{len(values)}种选择)\n"
            
            section += "\n**重点 数据快照使用铁律 重点:**\n"
            section += "1. **主流级组件**的预算必须围绕对应组件的**中位价**设定\n"
            section += "2. **入门级组件**的预算必须接近对应组件的**最低价**\n"
            section += "3. **性能级组件**的预算应在**中位价**与**75%分位价**之间\n"
            section += "4. **品牌选择参考**: Intel vs AMD CPU、NVIDIA vs AMD GPU、DDR4 vs DDR5等分类数据\n"
            section += "5. **禁止**脱离数据快照进行凭空估算或“想当然”的预算分配\n"
            section += "6. 你的reasoning中必须引用快照数据来支撑每个决策\n\n"
            return section
        except Exception as e:
            print(f"警告 构建数据快照提示失败: {e}")
            # 兜底：如果出现异常，降级为使用已存在的备用实现（保持中文日志）
            try:
                return await self._build_snapshot_prompt_section_fixed(db_snapshot, component_name_mapping)
            except Exception as e2:
                print(f"警告 备用实现也失败: {e2}")
                return ""

    async def _build_snapshot_prompt_section_clean(self, db_snapshot, component_name_mapping):
            """别名：兼容旧调用，委托至 _build_snapshot_prompt_section。"""
            return await self._build_snapshot_prompt_section(db_snapshot, component_name_mapping)
    async def _build_snapshot_prompt_section_fixed(self, db_snapshot, component_name_mapping):
        """对齐同步版的 Ground Truth 提示片段。"""
        snapshot_prompt_section = "\n** 内部数据参考：数据库实时快照 (Your Ground Truth) **\n"
        snapshot_prompt_section += "你必须严格依据以下数据进行所有预算和性能等级的判断：中位数是判断主流级产品的核心基准。\n"
        for comp, data in db_snapshot.items():
            if 'price_dist' in data:
                p = data['price_dist']
                snapshot_prompt_section += f"\n**- {component_name_mapping.get(comp, comp)}:**\n"
                try:
                    min_price = float(p.get('min', 0))
                    median_price = float(p.get('median', 0))
                    max_price = float(p.get('max', 0))
                    q1_price = float(p.get('q1', 0))
                    q3_price = float(p.get('q3', 0))
                    count = int(p.get('count', 0))
                except Exception:
                    min_price = median_price = max_price = q1_price = q3_price = 0.0
                    count = 0
                snapshot_prompt_section += (
                    f"  - **整体价格分布**: 最低￥{min_price:.0f}, 主流(中位数)￥{median_price:.0f}, 最高￥{max_price:.0f}\n"
                    f"  - (25%-75%价格区间: ￥{q1_price:.0f} - ￥{q3_price:.0f}, 产品总数: {count})\n"
                )
                if 'brands' in data:
                    snapshot_prompt_section += f"  - **品牌分类**: "
                    items = []
                    for brand, bd in (data['brands'] or {}).items():
                        try:
                            items.append(f"{brand}(中位价￥{float(bd.get('median', 0)):.0f}, {int(bd.get('count', 0))}个)")
                        except Exception:
                            pass
                    snapshot_prompt_section += ", ".join(items) + "\n"
                if 'platforms' in data:
                    snapshot_prompt_section += f"  - **平台分类**: "
                    items = []
                    for plat, pd in (data['platforms'] or {}).items():
                        try:
                            items.append(f"{plat}(中位价￥{float(pd.get('median', 0)):.0f}, {int(pd.get('count', 0))}个)")
                        except Exception:
                            pass
                    snapshot_prompt_section += ", ".join(items) + "\n"
                if 'types' in data:
                    snapshot_prompt_section += f"  - **类型分类**: "
                    items = []
                    for tname, td in (data['types'] or {}).items():
                        try:
                            items.append(f"{tname}(中位价￥{float(td.get('median', 0)):.0f}, {int(td.get('count', 0))}个)")
                        except Exception:
                            pass
                    snapshot_prompt_section += ", ".join(items) + "\n"
                if 'memory_types' in data:
                    snapshot_prompt_section += f"  - **内存类型**: "
                    items = []
                    for mt, md in (data['memory_types'] or {}).items():
                        try:
                            items.append(f"{mt}主板(中位价￥{float(md.get('median', 0)):.0f}, {int(md.get('count', 0))}个)")
                        except Exception:
                            pass
                    snapshot_prompt_section += ", ".join(items) + "\n"
                if 'interfaces' in data:
                    snapshot_prompt_section += f"  - **接口类型**: "
                    items = []
                    for iface, idata in (data['interfaces'] or {}).items():
                        try:
                            items.append(f"{iface}(中位价￥{float(idata.get('median', 0)):.0f}, {int(idata.get('count', 0))}个)")
                        except Exception:
                            pass
                    snapshot_prompt_section += ", ".join(items) + "\n"
                if 'power_ranges' in data:
                    snapshot_prompt_section += f"  - **功率档位**: "
                    items = []
                    for pr, prd in (data['power_ranges'] or {}).items():
                        try:
                            items.append(f"{pr}(中位价￥{float(prd.get('median', 0)):.0f}, {int(prd.get('count', 0))}个)")
                        except Exception:
                            pass
                    snapshot_prompt_section += ", ".join(items) + "\n"
                if 'features' in data:
                    for feature_name, values in (data['features'] or {}).items():
                        if isinstance(values, list) and len(values) <= 10:
                            snapshot_prompt_section += f"  - **可选{feature_name}**: {values}\n"
                        elif isinstance(values, list) and values:
                            snapshot_prompt_section += f"  - **{feature_name}范围**: {values[0]} - {values[-1]} (共{len(values)}种选择)\n"
        snapshot_prompt_section += "\n** 数据快照使用铁律:**\n"
        snapshot_prompt_section += "1. **主流级组件**的预算必须围绕对应组件的**中位数**设定\n"
        snapshot_prompt_section += "2. **入门级组件**的预算必须接近对应组件的**最低价**\n"
        snapshot_prompt_section += "3. **性能级组件**的预算应在**中位数**到**75%分位数**之间\n"
        snapshot_prompt_section += "4. **品牌选择参考**: Intel vs AMD CPU、NVIDIA vs AMD GPU、DDR4 vs DDR5等分类数据\n"
        snapshot_prompt_section += "5. **禁止**脱离数据快照进行凭空估算或‘想当然’的预算分配\n"
        snapshot_prompt_section += "6. 你的reasoning中必须引用快照数据来支撑每个决策\n\n"
        return snapshot_prompt_section

    async def _build_complete_budget_prompt_fixed(self, budget, purpose, preferences, detailed_use_case,
                                          component_requirement, personalization_info, snapshot_prompt_section,
                                          replan_prompt_section, platform_costs_section, market_price_info,
                                          total_min_cost, bedrock_costs, discretionary_budget, selected_components):
        # 可支配预算部分
        discretionary_section = ""
        if bedrock_costs and discretionary_budget > 0:
            try:
                bedrock_total = sum(float(v) if isinstance(v, (int, float)) else 0 for v in bedrock_costs.values())
                discretionary_section = f'''**预算拆解：**
- **总预算:** ￥{budget:.0f}
- **平台基石成本:** ￥{bedrock_total:.0f}
- **可支配优化预算:** ￥{discretionary_budget:.0f}

建议：
1. **总预算:** {budget:.0f} 元
2. **优化空间:** {discretionary_budget:.0f} 元，主要用于 GPU/CPU 提升
3. **注意:** 关注对核心用途的影响

'''
            except Exception:
                discretionary_section = ""

        # JSON 输出格式说明（用于结构化模型提示）
        json_format_section = ""
        if bedrock_costs and discretionary_budget > 0:
            json_format_section = f'''**JSON输出格式 (可支配预算模式):**
注意：
1. 以下"可支配预算"分配比例之和必须为1.0
2. 必须包含字段：discretionary_budgets_ratio, platform_recommendation
3. 使用标准JSON格式，不要包含任何markdown装饰

{{
  "discretionary_budgets_ratio": {{
    "cpu": 0.25,
    "gpu": 0.50,
    "motherboard": 0.05,
    "ram": 0.10,
    "storage": 0.05,
    "psu": 0.05,
    "cooler": 0.03,
    "case": 0.02
  }},
  "platform_recommendation": "DDR5"
}}

**直接输出JSON，不要附加解释。**

'''

        # 构建平台决策逻辑部分（从同步版本1:1移植）
        platform_decision_section = ""

        # 尝试从调用堆栈中获取platform_costs信息
        try:
            # 首先尝试从方法调用上下文获取platform_costs
            import inspect
            frame = inspect.currentframe()
            platform_costs_dict = None

            # 向上查找调用堆栈中的platform_costs
            while frame and not platform_costs_dict:
                if 'platform_costs' in frame.f_locals:
                    platform_costs_dict = frame.f_locals['platform_costs']
                    break
                frame = frame.f_back

            # 如果还没找到，使用默认值（基于日志中观察到的实际值）
            if not platform_costs_dict:
                platform_costs_dict = {
                    "DDR4": {"total_entry_cost": 813},
                    "DDR5": {"total_entry_cost": 1033}
                }

            if platform_costs_dict and 'DDR5' in platform_costs_dict:
                ddr5_cost = platform_costs_dict.get('DDR5', {}).get('total_entry_cost', 1033)
                ddr4_cost = platform_costs_dict.get('DDR4', {}).get('total_entry_cost', 813)

                platform_decision_section = f"""
**第二步：根据CPU+主板预算总和，强制确定平台类型。**
- 计算你为`cpu`和`motherboard`分配的预算总和
- **绝对强制的判断逻辑（含15%安全边际，不允许任何例外）：**

**如果 CPU+主板预算总和 ≥ ¥{ddr5_cost * 1.15:.0f}** (DDR5最低成本 × 1.15) → platform_recommendation **必须**是 `"DDR5"`
**如果 CPU+主板预算总和 < ¥{ddr5_cost * 1.15:.0f}** (DDR5最低成本 × 1.15) → platform_recommendation **必须**是 `"DDR4"`
**同时确保DDR4平台也满足安全边际：CPU+主板预算总和 ≥ ¥{ddr4_cost * 1.15:.0f}** (DDR4最低成本 × 1.15)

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
"""
        except Exception as e:
            print(f"警告：构建平台决策逻辑时出错: {e}")
            platform_decision_section = ""

        # 构建reasoning要求部分（从同步版本1:1移植）
        reasoning_requirements_section = f"""
**⚠️ reasoning字段强制性要求：**
你必须进行逐步思考和推理。在你的reasoning中，你**必须**清晰地展示你遵循"预算分配黄金三角"的完整思考链条：

1. **通用目的分析 (Purpose Analysis)**：首先点明用户的核心目的是什么（如`gaming`），并阐述基于这个目的，预算分配的基本结构（如"GPU优先"）。
2. **预算与性能定级 (Budget & Tiering)**：根据用户的总预算，结合数据库快照，确定这台电脑在当前市场应达到的性能等级（主流级、性能级、旗舰级）。解释为什么这个预算对应这个等级。
3. **具体场景微调 (Specificity Fine-tuning)**：分析具体游戏/任务（`detailed_use_case`）如何影响你的组件选择策略。明确说明这只是微调，**不会降低**为通用目的和总预算所确定的整体性能等级。
4. **预算分配策略与数据引用**：
   - **对于游戏配置**，必须先执行 **"CPU甜点区"验证**：引用CPU中位价，解释你如何锚定了一个合理的CPU预算。
   - 解释你如何将剩余的性能预算**最大化地分配给GPU**，以确保未来游戏性能。
   - 引用数据快照中的具体数字来支撑你对其他组件的预算分配。
5. **平台选择验证**：包含以下数学验证过程：
   - 明确写出CPU预算比例和主板预算比例
   - 计算CPU+主板预算总和的具体金额
   - 计算含15%安全边际的平台成本阈值（即：平台最低成本 × 1.15）
   - 说明预算总和与安全边际阈值的比较结果
   - 基于数学比较结果解释platform_recommendation的选择
   - **必须提及**："考虑15%安全边际，确保预算分配能够应对市场价格波动"
"""

        # 完整提示词
        prompt_template = f"""
你是一位顶级装机与预算规划专家，你的任务是为用户在既定预算与用途下，制定出最强且均衡的配置方案。

** 你的目标**
在给定的预算下，为用户的**核心任务**构建**性能最强的配置**，并保证**预算合规**与**可行性**。

{personalization_info}

请先进行系统性的思考，依据下面数据与规则制定方案：
1) 研究数据库实时快照与市场价格数据
2) 明确预算分配黄金三角原则
3) 结合用户用途与具体场景进行合理微调
4) 验证方案是否满足所有硬性约束

{snapshot_prompt_section}

** 预算分配黄金三角 (The Golden Trio of Budget Allocation) **
原则一：通用目的原则（决定预算"形状"）
- 对于 `gaming`（游戏）目的：GPU是性能核心，在确保CPU"甜点位"后，剩余性能预算优先分配给GPU。
- 对于 `production`（生产力）目的：CPU与RAM通常是核心。
- 对于 `ai`（人工智能）目的：GPU显存容量与RAM至关重要。

原则二：预算最大化原则（决定配置"高度"）
- 在不违反硬性规则的前提下，聪明地花光预算，构建该预算下最强机器。

原则三：具体场景原则（用于"智能微调"）
- `detailed_use_case` 用于在同级方案中做更聪明的选择，而不是限制上限。

**用户信息**
- 总预算: ￥{budget}
- 核心任务/具体场景: "{detailed_use_case if detailed_use_case else '未指定'}"
- 任务分类: "{purpose}"
- 品牌/偏好: {preferences}
- 组件需求: {component_requirement}

{discretionary_section}

{market_price_info}

{platform_costs_section}

{platform_decision_section}

{reasoning_requirements_section}

{replan_prompt_section}

{json_format_section}
"""

        return prompt_template
        snapshot_prompt_section = "\n** 内部数据参考：数据库实时快照 (Your Ground Truth) **\n"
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
                    f"  - ****: {min_price:.0f}, (){median_price:.0f}, {max_price:.0f}\n"
                    f"  - (25%-75%: {q1_price:.0f} - {q3_price:.0f}, : {count})\n"
                )
                
                # 
                if 'brands' in data:
                    snapshot_prompt_section += f"  - ****: "
                    brand_info = []
                    for brand, brand_data in data['brands'].items():
                        median = float(brand_data['median']) if isinstance(brand_data['median'], (int, float)) else 0
                        count = int(brand_data['count']) if isinstance(brand_data['count'], int) else 0
                        brand_info.append(f"{brand}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(brand_info) + "\n"
                
                # ?
                if 'platforms' in data:
                    snapshot_prompt_section += f"  - ****: "
                    platform_info = []
                    for platform, platform_data in data['platforms'].items():
                        median = float(platform_data['median']) if isinstance(platform_data['median'], (int, float)) else 0
                        count = int(platform_data['count']) if isinstance(platform_data['count'], int) else 0
                        platform_info.append(f"{platform}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(platform_info) + "\n"

                if 'types' in data:
                    snapshot_prompt_section += f"  - ****: "
                    type_info = []
                    for type_name, type_data in data['types'].items():
                        median = float(type_data['median']) if isinstance(type_data['median'], (int, float)) else 0
                        count = int(type_data['count']) if isinstance(type_data['count'], int) else 0
                        type_info.append(f"{type_name}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(type_info) + "\n"

                if 'memory_types' in data:
                    snapshot_prompt_section += f"  - ****: "
                    mem_info = []
                    for mem_type, mem_data in data['memory_types'].items():
                        median = float(mem_data['median']) if isinstance(mem_data['median'], (int, float)) else 0
                        count = int(mem_data['count']) if isinstance(mem_data['count'], int) else 0
                        mem_info.append(f"{mem_type}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(mem_info) + "\n"

                if 'interfaces' in data:
                    snapshot_prompt_section += f"  - ****: "
                    interface_info = []
                    for interface, interface_data in data['interfaces'].items():
                        median = float(interface_data['median']) if isinstance(interface_data['median'], (int, float)) else 0
                        count = int(interface_data['count']) if isinstance(interface_data['count'], int) else 0
                        interface_info.append(f"{interface}({median:.0f}, {count})")
                    snapshot_prompt_section += ", ".join(interface_info) + "\n"

                if 'power_ranges' in data:
                    snapshot_prompt_section += f"  - ****: "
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
                            snapshot_prompt_section += f"  - **{feature_name}**: {values}\n"
                        else:
                            snapshot_prompt_section += f"  - **{feature_name}**: {values[0]} - {values[-1]} ({len(values)})\n"
        
        snapshot_prompt_section += "\n** 数据快照使用铁律:**\n"
        snapshot_prompt_section += "1. ********\n"
        snapshot_prompt_section += "2. ********\n"
        snapshot_prompt_section += "3. **********75%**\n"
        snapshot_prompt_section += "4. ****: Intel vs AMD CPUNVIDIA vs AMD GPUDDR4 vs DDR5\n"
        snapshot_prompt_section += "5. ****'?\n"
        snapshot_prompt_section += "6. reasoning\n\n"
        
        return snapshot_prompt_section
    
    async def _build_market_price_info(self, selected_components, price_info, component_name_mapping, budget):
        """构建“当前市场价格信息（实时数据）”段落（对齐同步版）"""
        try:
            market_price_info = "**当前市场价格信息（实时数据）**\n"
            total_min_cost = 0.0
            for component in selected_components:
                info = price_info.get(component)
                display = component_name_mapping.get(component, component)
                if info:
                    try:
                        min_p = float(info.get("min_price", 0))
                        max_p = float(info.get("max_price", 0))
                        cnt = int(info.get("count", 0))
                    except Exception:
                        min_p = max_p = 0.0
                        cnt = 0
                    market_price_info += f"- {display}: ¥{min_p:.0f} - ¥{max_p:.0f} (共{cnt}个产品)\n"
                    total_min_cost += min_p
                else:
                    market_price_info += f"- {display}: 价格信息获取失败\n"
            market_price_info += f"""\n**警示 绝对强制性规则（不可违反）警示**\n1. **硬性底价约束**：你制定的预算分配方案中，为任何一个组件分配的**最终预算金额**，绝对不能低于上述“当前市场价格信息”中显示的**min_price**。\n2. **优先级最高**：这是硬性约束，优先级高于一切性能或用途的考量。\n3. **预算充足性检查**：所有组件最低价格总和为¥{total_min_cost:.0f}，如果总预算¥{budget}不足以满足，你必须在reasoning中明确指出。\n4. **底线之上优化**：只有在满足所有组件最低价格的基础上，再根据用户用途进行预算比例的优化分配。\n\n**违反此规则的后果**：将导致整个配置流程失败，出现“贫穷死锁”问题。\n"""
            return market_price_info, total_min_cost
        except Exception as e:
            print(f"警告 构建市场价格信息失败: {e}")
            try:
                return await self._build_market_price_info_fixed(selected_components, price_info, component_name_mapping, budget)
            except Exception as e2:
                print(f"警告 备用市场价格信息也失败: {e2}")
                return "", 0.0
    async def _build_market_price_info_fixed(self, selected_components, price_info, component_name_mapping, budget):
        market_price_info = "**当前市场价格信息（实时数据）**\n"
        total_min_cost = 0
        for component in selected_components:
            if component in price_info:
                info = price_info[component]
                try:
                    min_p = float(info.get('min_price', 0))
                    max_p = float(info.get('max_price', 0))
                    cnt = int(info.get('count', 0))
                except Exception:
                    min_p = max_p = 0.0
                    cnt = 0
                market_price_info += f"- {component_name_mapping.get(component, component)}: ￥{min_p:.0f} - ￥{max_p:.0f} (共{cnt}个)\n"
                total_min_cost += min_p
            else:
                market_price_info += f"- {component_name_mapping.get(component, component)}: 价格信息获取失败\n"

        market_price_info += f"""
** 绝对强制性规则（不可违反）🔒**
1. **硬性底价约束**: 你的预算分配中，为任何一个组件分配的最终预算金额，绝对不能低于其在上方“当前市场价格信息”中显示的 min_price。
2. **优先级最高**: 这是硬性约束，优先级高于一切性能或用途的考量。
3. **预算充足性检查**: 所有组件最低价格总和为￥{total_min_cost:.0f}，如果总预算￥{budget}不足以满足，你必须在reasoning中明确指出。
4. **底线之上优化**: 只有在满足所有组件最低价格的基础上，再根据用户用途进行预算比例的优化分配。

**违反此规则的后果**: 将导致整个配置流程失败，出现“贫穷死锁”问题。
"""
        return market_price_info, total_min_cost
    async def _build_personalization_info(self, has_personalization, market_snapshot, component_name_mapping):
        """构建“个性化价格参考”段落（对齐同步版）"""
        try:
            if not (has_personalization and market_snapshot):
                return ""
            def _f(v):
                try:
                    if isinstance(v, (int, float)): return float(v)
                    return float(v) if v is not None else 0.0
                except Exception:
                    return 0.0
            def _i(v):
                try:
                    if isinstance(v, int): return v
                    return int(v) if v is not None else 0
                except Exception:
                    return 0
            info = "\n**🎨 个性化价格参考（重要！）🎨**\n"
            info += "用户有个性化需求，以下是个性化组件的专门价格信息，您必须基于这些价格进行预算分配：\n\n"
            for component, data in (market_snapshot or {}).items():
                pd = data.get("personalized_data")
                if not isinstance(pd, dict):
                    continue
                comp_name = component_name_mapping.get(component, component)
                price_dist = pd.get("personalized_price_dist") or {}
                premium_rate = data.get("premium_rate", 0) or 0
                if price_dist:
                    min_p = _f(price_dist.get("min"))
                    max_p = _f(price_dist.get("max"))
                    med_p = _f(price_dist.get("median"))
                    cnt = _i(price_dist.get("count"))
                    info += f"**- {comp_name} (个性化):**\n"
                    info += f"  - **个性化价格区间**: ¥{min_p:.0f} - ¥{max_p:.0f}\n"
                    info += f"  - **个性化中位价**: ¥{med_p:.0f} (相比标准产品溢价: {float(premium_rate):+.1%})\n"
                    info += f"  - **可选产品数**: {cnt}个\n"
                pb = pd.get("personalized_brands") or {}
                if isinstance(pb, dict) and pb:
                    for brand, bd in pb.items():
                        bmin = _f((bd or {}).get("min"))
                        bmax = _f((bd or {}).get("max"))
                        bmed = _f((bd or {}).get("median"))
                        bcnt = _i((bd or {}).get("count"))
                        info += f"  - **{brand}品牌个性化**: ¥{bmin:.0f} - ¥{bmax:.0f} (中位价 ¥{bmed:.0f}, {bcnt}个产品)\n"
                pmt = pd.get("personalized_memory_types") or {}
                if isinstance(pmt, dict) and pmt:
                    for rt, rd in pmt.items():
                        rmin = _f((rd or {}).get("min"))
                        rmax = _f((rd or {}).get("max"))
                        rmed = _f((rd or {}).get("median"))
                        info += f"  - **{rt}支持个性化**: ¥{rmin:.0f} - ¥{rmax:.0f} (中位价 ¥{rmed:.0f})\n"
                pff = pd.get("personalized_form_factors") or {}
                if isinstance(pff, dict) and pff:
                    for ff, fd in pff.items():
                        fmin = _f((fd or {}).get("min"))
                        fmax = _f((fd or {}).get("max"))
                        fmed = _f((fd or {}).get("median"))
                        info += f"  - **{ff}规格个性化**: ¥{fmin:.0f} - ¥{fmax:.0f} (中位价 ¥{fmed:.0f})\n"
                ptypes = pd.get("personalized_types") or {}
                if isinstance(ptypes, dict) and ptypes:
                    for tn, td in ptypes.items():
                        tmin = _f((td or {}).get("min"))
                        tmax = _f((td or {}).get("max"))
                        tmed = _f((td or {}).get("median"))
                        info += f"  - **{tn}类型个性化**: ¥{tmin:.0f} - ¥{tmax:.0f} (中位价 ¥{tmed:.0f})\n"
                info += "\n"
            info += "**警示 个性化预算分配铁律 警示:**\n"
            info += "1. **优先使用个性化价格**：对于有个性化需求的组件，必须基于上述个性化价格区间进行预算分配\n"
            info += "2. **溢价预算保障**：如果个性化价格明显高于标准价格，必须相应增加该组件的预算分配\n"
            info += "3. **可行性保障**：确保分配的预算能够覆盖个性化产品的中位价，避免用户需求无法满足\n"
            info += "4. **平衡调整**：为个性化组件增加预算时，可适当减少非个性化组件的预算进行平衡\n\n"
            return info
        except Exception as e:
            print(f"警告 构建个性化价格信息失败: {e}")
            try:
                return await self._build_personalization_info_fixed(has_personalization, market_snapshot, component_name_mapping)
            except Exception as e2:
                print(f"警告 备用个性化信息也失败: {e2}")
                return ""
        def _safe_price(component):
            price = component.get("price", 0)
            try:
                return float(price)
            except (TypeError, ValueError):
                return float("inf")

        try:
            print(f"警告 {component_type} 无个性化约束")

            if not results:
                print(f"警告 {component_type}")
                return None

            excluded_list = []
            if state.get("is_backtracking", False):
                excluded_list = state.get("backtrack_excluded", {}).get(component_type, [])
                print(f"警告 检测到{len(conflicts)}个潜在冲突")

            candidates = []
            for candidate in results:
                try:
                    candidate_name = self.get_component_field(candidate, "name") or "Unknown"
                    if candidate_name not in excluded_list:
                        candidates.append(candidate)
                except Exception as e:
                    print(f"警告 L3诊断执行失败: {e}")
                    candidates.append(candidate)

            if not candidates:
                print(f"警告 {component_type}")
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
                print(f"警告 ? {', '.join(window_parts)}")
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

                    print(f"排除 {candidate_name}: 无效价格￥{candidate_price}")

                    if allowed_max is not None and candidate_price > allowed_max:
                        print(f"  ❌ 超出预算: ¥{candidate_price:.0f} > ¥{allowed_max:.0f}")
                        continue

                    if state.get("remaining_budget", 0) < candidate_price:
                        print(f"  ❌ 剩余预算不足: ¥{candidate_price:.0f} > ¥{state.get('remaining_budget', 0):.0f} (总预算)")
                        continue

                    if component_type == "cpu":
                        if not await _async_check_platform_feasibility(self, candidate, state):
                            print(f"  ❌ 平台兼容性检查失败: {candidate_name}")
                            continue

                    if not await _async_check_component_constraint_feasibility(self, component_type, candidate, state):
                        print(f"  ❌ 组件约束检查失败: {candidate_name}")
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
                                print(f"  ❌ 兼容性检查失败: {candidate_name} -> {issue_msg}")
                                continue
                    except Exception as e:
                        print(f"警告 L3诊断执行失败: {e}")

                    sanity_ok = await _async_is_selection_sane(self, state, component_type, candidate)
                    if not sanity_ok:
                        print("  ❌ 合理性检查失败")
                        continue

                    brand = self.get_component_field(candidate, "brand") or ""
                    model = self.get_component_field(candidate, "model") or candidate_name
                    full_name = f"{brand} {model}".strip()
                    print(f"警告 : {full_name} - {candidate_price:.0f}")
                    return candidate

                except Exception as e:
                    print(f"警告 L3诊断执行失败: {e}")
                    continue

            print(f"警告 {component_type}")
            return None

        except Exception as e:
            print(f"警告 : {e}")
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
        ?- ?
        
        """
        try:
            # 
            price = candidate.get('price', 0)
            total_budget = state.get('total_budget', 10000)

            # 60%
            if price > total_budget * 0.6:
                print(f"警告 总预算: ￥{total_budget:.0f}")
                print(f"   总预算: ¥{total_budget:.0f}")

            # 
            if component_type == "gpu":
                # GPU?
                vram = self.get_component_field(candidate, 'vram_size_gb')
                if not vram or vram == '':
                    print(f"警告 GPU厂商约束通过")
                    return False

            elif component_type == "cpu":
                # CPU?
                socket = self.get_component_field(candidate, 'socket')
                if not socket:
                    print(f"警告 CPU厂商约束通过")
                    return False

            return True

        except Exception as e:
            print(f"警告 L3诊断执行失败: {e}")
            return True  # ?

    async def _async_get_enhanced_personalized_snapshot(self, required_components, personalization_data):
        """获取增强版个性化市场快照（异步），对标同步版get_enhanced_personalized_snapshot"""
        try:
            from async_node_operations import async_get_enhanced_personalized_snapshot
            snapshot = await async_get_enhanced_personalized_snapshot(required_components, personalization_data)
            return snapshot
        except Exception as e:
            print(f"警告 个性化市场快照获取失败: {e}")
            return {}

    async def _async_merge_personalized_prices(self, base_snapshot, personalized_snapshot):
        """将个性化价格信息合并到基础快照，并计算溢价率（异步版内部纯计算）"""
        try:
            merged = (base_snapshot or {}).copy()
            for component, p_data in (personalized_snapshot or {}).items():
                if not p_data:
                    continue
                if component in merged:
                    # 挂载到 personalized_data，供后续渲染与提示使用
                    merged[component]["personalized_data"] = p_data
                    # 计算溢价率：基于基础快照的中位价 vs 个性化中位价
                    try:
                        base_median = float((merged[component].get("price_dist", {}) or {}).get("median", 0) or 0)
                        p_median = float((p_data.get("personalized_price_dist", {}) or {}).get("median", 0) or 0)
                    except Exception:
                        base_median = 0.0
                        p_median = 0.0
                    if base_median > 0 and p_median > 0:
                        premium_rate = (p_median - base_median) / base_median
                        merged[component]["premium_rate"] = premium_rate
                        if premium_rate > 0.05:
                            print(f"💰 {component} 个性化溢价: +{premium_rate:.1%}")
                else:
                    # 基础快照中没有该组件，也保留个性化数据，避免信息丢失
                    merged[component] = {"personalized_data": p_data}
            return merged
        except Exception as e:
            print(f"警告 个性化价格合并失败: {e}")
            return base_snapshot or {}

    async def _async_calculate_personalized_bedrock_costs(self, required_components, personalized_snapshot, bedrock_costs):
        """根据个性化快照计算个性化基石成本（优先用个性化最低价），否则回落到通用最低价"""
        try:
            personalized_bedrock_costs = {}
            required_components = required_components or []
            for comp in required_components:
                pdata = (personalized_snapshot or {}).get(comp)
                if pdata and isinstance(pdata, dict) and "personalized_basic_price" in pdata:
                    try:
                        personalized_price = float(pdata["personalized_basic_price"].get("min_price", 0) or 0)
                    except Exception:
                        personalized_price = 0.0
                    if personalized_price > 0:
                        personalized_bedrock_costs[comp] = personalized_price
                        try:
                            base_price = float((bedrock_costs or {}).get(comp, 0) or 0)
                        except Exception:
                            base_price = 0.0
                        print(f"   - {comp} 个性化基石价格: ¥{personalized_price:.0f} (普通基石价: ¥{base_price:.0f})")
                    else:
                        personalized_bedrock_costs[comp] = (bedrock_costs or {}).get(comp, 0)
                else:
                    personalized_bedrock_costs[comp] = (bedrock_costs or {}).get(comp, 0)
            return personalized_bedrock_costs
        except Exception as e:
            print(f"警告 个性化基石成本计算失败: {e}")
            return bedrock_costs
    async def _async_calculate_budget_range(self, component_type, budget_info, retry_count, purpose):
        """计算组件查询的预算范围（对标同步 nodes.py 的范围策略）"""
        try:
            if retry_count == 0:
                # 第一次尝试：灵活探索（AI用途GPU向下扩展预算以寻找高显存显卡）
                if component_type == "gpu" and str(purpose).lower() == "ai":
                    min_budget = budget_info['min'] * 0.6
                    max_budget = budget_info['ideal'] * 1.1
                    range_desc = " [AI优化探索-扩展范围]"
                else:
                    min_budget = budget_info['min']
                    max_budget = budget_info['ideal'] * 1.1
                    range_desc = " [灵活扩展]"
            elif retry_count == 1:
                # 第二次尝试：放宽到max上限
                min_budget = budget_info['min'] * 0.8 if (component_type == "gpu" and str(purpose).lower() == "ai") else budget_info['min']
                max_budget = budget_info['max']
                range_desc = " [放宽范围]"
            else:
                # 第三次及以后：进一步加大可搜索范围
                min_budget = budget_info['min'] * 0.6 if (component_type == "gpu" and str(purpose).lower() == "ai") else budget_info['min'] * 0.8
                max_budget = budget_info['max'] * 1.1
                range_desc = " [宽松模式]"
            return min_budget, max_budget, range_desc
        except Exception as e:
            print(f"警告 预算范围计算失败: {e}")
            # 兜底回退：返回一个保守范围，避免中断
            try:
                min_budget = float(budget_info.get('min', 0)) if isinstance(budget_info, dict) else 0
                ideal = float(budget_info.get('ideal', min_budget)) if isinstance(budget_info, dict) else min_budget
                max_budget = float(budget_info.get('max', ideal * 1.2)) if isinstance(budget_info, dict) else (min_budget * 2)
            except Exception:
                min_budget, max_budget = 0, 0
            return min_budget, max_budget, " [fallback]"

    async def _async_process_ai_gpu_selection(self, results, state, component_type):
        """AI GPU 二次筛选逻辑（与同步版 results_processing_node 一致）"""
        try:
            print(f"在候选的{len(results)}张GPU中进行AI偏好筛选...")
            if not results:
                return results

            budget_info = state.get("component_budgets", {}).get(component_type, {})
            if not budget_info:
                total_budget = state.get("total_budget", 10000)
                budget_info = {"min": total_budget * 0.2, "max": total_budget * 0.4}

            min_budget = budget_info["min"] * 0.6  # 稍向下扩展预算
            max_budget = budget_info["max"] * 1.1  # 稍向上扩展预算

            def extract_vram_gb(vram_str):
                try:
                    if vram_str and "GB" in str(vram_str):
                        return int(str(vram_str).replace("GB", "").strip())
                    return 0
                except (ValueError, AttributeError):
                    return 0

            def is_nvidia_gpu(gpu):
                name = self.get_component_field(gpu, "name") or ""
                chip = self.get_component_field(gpu, "chip") or ""
                series = self.get_component_field(gpu, "series") or ""
                brand = self.get_component_field(gpu, "brand") or ""
                u = (name+chip+series+brand).upper()
                return ("GEFORCE" in u) or ("RTX" in u) or ("GTX" in u) or ("NVIDIA" in u)

            nvidia_gpus = [g for g in results if is_nvidia_gpu(g)]
            amd_gpus = [g for g in results if not is_nvidia_gpu(g)]
            print(f"品牌初筛结果: NVIDIA {len(nvidia_gpus)} 张, AMD {len(amd_gpus)} 张")

            if nvidia_gpus:
                print("成功 AI模型优先选择 NVIDIA，以获得更好的 AI 框架支持")
                primary_gpus = nvidia_gpus; fallback_gpus = amd_gpus
            else:
                print("ℹ️ 未找到 NVIDIA，尝试 AMD 备选")
                primary_gpus = amd_gpus; fallback_gpus = []

            primary_gpus.sort(key=lambda x: (-extract_vram_gb(self.get_component_field(x, "vram_size_gb") or "0GB"), self.get_component_field(x, "price") or 0))
            print("NVIDIA/主序列前10：")
            for i, gpu in enumerate(primary_gpus[:10]):
                vram = self.get_component_field(gpu, "vram_size_gb") or "未知"
                price = self.get_component_field(gpu, "price") or 0
                name = self.get_component_field(gpu, "name") or "未知"
                in_budget = (min_budget <= float(price or 0) <= max_budget)
                status = "在预算内" if in_budget else f"超预算({min_budget:.0f}-{max_budget:.0f})"
                print(f"  {i+1:2d}. {name} - {vram} - ¥{price} - {status}")

            budget_filtered = [g for g in primary_gpus if min_budget <= (g.get("price", 0) or 0) <= max_budget]
            amd_budget_filtered = [g for g in fallback_gpus if min_budget <= (g.get("price", 0) or 0) <= max_budget]

            if budget_filtered:
                if amd_budget_filtered:
                    print(f"在预算内：NVIDIA {len(budget_filtered)} 张, AMD {len(amd_budget_filtered)} 张；进行性价比对比...")
                    best_nvidia = budget_filtered[0]; best_amd = amd_budget_filtered[0]
                    nvr = extract_vram_gb(best_nvidia.get("vram_size_gb", "0GB")); avr = extract_vram_gb(best_amd.get("vram_size_gb", "0GB"))
                    nprice = best_nvidia.get("price", 0) or 0; aprice = best_amd.get("price", 0) or 0
                    nratio = (nvr / nprice) if nprice>0 else 0; aratio = (avr / aprice) if aprice>0 else 0
                    print(f"  NVIDIA参考: {best_nvidia.get('name', '未知')} - {nvr}GB/¥{nprice} = {nratio:.4f}GB/元")
                    print(f"  AMD参考: {best_amd.get('name', '未知')} - {avr}GB/¥{aprice} = {aratio:.4f}GB/元")
                    if aratio > nratio * 1.15:
                        print("💡 性价比更优 → 选择 AMD 方向")
                        results = amd_budget_filtered[:5]
                    else:
                        print("🤖 AI优先 → 选择 NVIDIA 方向（稳定生态+足够性价比）")
                        results = budget_filtered[:10]
                else:
                    results = budget_filtered[:10]
                    print(f"成功 选择 {len(results)} 张预算内的主序列GPU")
            else:
                print("警告 主序列预算内无合适GPU，尝试备选...")
                if amd_budget_filtered:
                    fallback_gpus.sort(key=lambda x: (-extract_vram_gb(x.get("vram_size_gb", "0GB")), x.get("price", 0)))
                    results = amd_budget_filtered[:5]
                    print(f"成功 选择 {len(results)} 张AMD备选GPU")
                else:
                    print("警告 无任何预算内GPU可选，保持原结果集")
            print(f"📊 AI GPU筛选完成，最终 {len(results)} 个候选")
            return results
        except Exception as e:
            print(f"警告 AI GPU筛选失败: {e}")
            return results

    def _determine_sort_strategy(self, state):
        """确定查询排序策略（严格对标同步版逻辑）"""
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
        return sort_order, mode_desc

    async def _async_budget_sanity_check(self, component_type, min_budget, max_budget, state):
        """预算范围理智检查与动态重校准（对标同步版 nodes.py 逻辑）"""
        print(f"--- 原始预算范围检查: {min_budget:.0f} - {max_budget:.0f} ---")
        min_compatible_price = await self._async_get_minimum_compatible_price(component_type, state)
        budget_adjusted = False
        if min_compatible_price is not None:
            if max_budget < min_compatible_price:
                print(f"警告 预算范围校验失败：预算上限({max_budget:.0f})低于市场最低兼容价({min_compatible_price:.0f})！")
                new_min = min_compatible_price
                new_max = min_compatible_price * 2.5
                print(f"🔧 动态重校准预算范围为: {new_min:.0f} - {new_max:.0f}")
                min_budget = new_min
                max_budget = new_max
                budget_adjusted = True
            else:
                max_compatible_price = await self._async_get_maximum_compatible_price(component_type, state)
                if max_compatible_price is not None and min_budget > max_compatible_price:
                    print(f"警告 预算范围校验失败：预算下限({min_budget:.0f})高于市场最高兼容价({max_compatible_price:.0f})！")
                    new_max = max_compatible_price
                    new_min = max_compatible_price / 2.5
                    print(f"🔧 动态重校准预算范围为: {new_min:.0f} - {new_max:.0f}")
                    min_budget = new_min
                    max_budget = new_max
                    budget_adjusted = True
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
        if min_budget <= 0:
            min_budget = 100
        if max_budget <= min_budget:
            max_budget = min_budget * 2
        total_budget = state.get("total_budget", 10000)
        if max_budget > total_budget * 0.8:
            max_budget = total_budget * 0.8
            if min_budget > max_budget:
                min_budget = max_budget * 0.7
        return min_budget, max_budget

    async def _async_build_context_aware_query(self, component_type, label, min_budget, max_budget, state, purpose, sort_order):
        """上下文感知的 Cypher 查询构建（对标同步版；包含平台/品牌/颜色等约束）"""
        personalization_data = state.get("personalization_data", {})
        query_parts = [
            f"MATCH (n:{label})",
            f"WHERE n.price >= {min_budget} AND n.price <= {max_budget}"
        ]
        if component_type == "ram":
            if "motherboard" in state.get("locked_components", {}):
                supported_ram_type = state["locked_components"]["motherboard"].get("ram_type_supported")
                if supported_ram_type:
                    query_parts[1] += f" AND n.ram_type = '{supported_ram_type}'"
            if "cpu" in state.get("locked_components", {}):
                cpu_brand = (state["locked_components"]["cpu"].get("brand", "") or "").upper()
                cpu_socket = state["locked_components"]["cpu"].get("socket", "")
                is_amd_platform = cpu_brand == "AMD" or cpu_socket in ["AM4", "AM5", "TR4", "sTRX4", "SP3"]
                is_intel_platform = cpu_brand == "INTEL" or cpu_socket in ["LGA1700", "LGA1200", "LGA1151", "LGA2066", "LGA1851"]
                if is_amd_platform:
                    query_parts[1] += " AND n.speed_mhz < 7000"
                elif is_intel_platform:
                    query_parts[1] += " AND n.speed_mhz <= 8000"
        elif component_type == "motherboard":
            if "cpu" in state.get("locked_components", {}):
                cpu_socket = state["locked_components"]["cpu"].get("socket")
                if cpu_socket:
                    query_parts[1] += f" AND n.socket = '{cpu_socket}'"
            ai_platform = state.get("ai_platform_recommendation", "")
            if ai_platform and ai_platform.upper() in ["DDR4", "DDR5"]:
                query_parts[1] += f" AND n.ram_type_supported = '{ai_platform.upper()}'"
            # 应用主板板型偏好（优先使用个性化，其次在锁定ITX机箱时强制ITX）
            try:
                pz = state.get("personalization_data", {}) or {}
                target_ff = ((pz.get('form_factor_preferences') or {}).get('motherboard') or None)
                if (not target_ff) and ('case' in (state.get('locked_components', {}) or {})):
                    cff = (state['locked_components']['case'].get('supported_form_factors') or '')
                    if self._normalize_form_factor(cff) == 'ITX':
                        target_ff = 'ITX'
                if target_ff:
                    up = (str(target_ff) or '').upper()
                    if 'ITX' in up:
                        query_parts[1] += " AND n.form_factor = 'ITX'"
                    elif ('MATX' in up) or ('MICRO' in up) or ('M-ATX' in up):
                        query_parts[1] += " AND n.form_factor = 'MATX'"
                    elif 'ATX' in up:
                        query_parts[1] += " AND n.form_factor = 'ATX'"
                    print(f"[FF] motherboard filter source={'personalization' if ((pz.get('form_factor_preferences') or {}).get('motherboard')) else ('case' if ('case' in (state.get('locked_components', {}) or {})) else 'none')} ff={up}")
                else:
                    # 默认非 ITX：当用户未给出主板尺寸偏好，且未被机箱强制为 ITX 时，保留 ATX/MATX 并集，避免误选 ITX 主板
                    query_parts[1] += " AND n.form_factor IN ['ATX','MATX']"
            except Exception as _e_mb_ff:
                print(f'  - 主板板型过滤异常: {_e_mb_ff}')

        elif component_type == "cpu":
            if state.get("gpu_dropped", False):
                query_parts[1] += " AND n.has_igpu = true"
            comp_prefs = personalization_data.get("component_preferences", {}).get(component_type, {})
            cpu_brand = (comp_prefs.get("brand", "") or "").upper()
            ai_platform = state.get("ai_platform_recommendation", "")
            if ai_platform == "DDR4":
                if cpu_brand == "INTEL":
                    query_parts[1] += " AND n.socket IN ['LGA1700', 'LGA1200']"
                elif cpu_brand == "AMD":
                    query_parts[1] += " AND n.socket IN ['AM4']"
                else:
                    query_parts[1] += " AND n.socket IN ['AM4', 'LGA1700', 'LGA1200']"
            elif ai_platform == "DDR5":
                if cpu_brand == "INTEL":
                    query_parts[1] += " AND n.socket IN ['LGA1700', 'LGA1851']"
                elif cpu_brand == "AMD":
                    query_parts[1] += " AND n.socket IN ['AM5']"
                else:
                    query_parts[1] += " AND n.socket IN ['AM5', 'LGA1700', 'LGA1851']"
        elif component_type == "storage":
            # 放宽存储兼容性：仅限定为M.2/NVMe（PCIe家族），不再受主板代际限制
            query_parts[1] += " AND (n.interface STARTS WITH 'PCIe')"
        elif component_type == "cooler":
            # Base: constrain by CPU socket and TDP if available; also be case-aware (height / radiator)
            if "cpu" in state.get("locked_components", {}):
                import re as _re
                cpu = state.get("locked_components", {}).get("cpu", {}) or {}
                # Prefer selecting coolers that explicitly support the CPU socket
                cpu_socket = cpu.get("socket")
                if cpu_socket:
                    query_parts[1] += f" AND n.supported_sockets CONTAINS '{cpu_socket}'"
                # Ensure cooler TDP headroom over CPU TDP - 危机模式下放松要求
                cpu_tdp_str = cpu.get("tdp_watt", "0")
                m = _re.search(r'(\d+)', str(cpu_tdp_str))
                if m:
                    cpu_tdp = int(m.group(1))
                    # 危机模式下TDP余量从+20W降低到+10W
                    in_crisis = state.get("crisis_mode", False)
                    tdp_margin = 10 if in_crisis else 20
                    query_parts[1] += f" AND n.tdp_rating_watt >= {cpu_tdp + tdp_margin}"
                    if in_crisis:
                        print(f"🔥 危机模式：散热器TDP要求放松至CPU+{tdp_margin}W")
            # Case-aware: apply air height / AIO radiator constraints when possible - 始终执行物理兼容性约束
            if "case" in state.get("locked_components", {}):
                import re as _re_case
                case_obj = state.get("locked_components", {}).get("case", {}) or {}
                def _parse_mm_val(v):
                    try:
                        mm = _re_case.search(r"(\d+(?:\.\d+)?)", str(v or ""))
                        return float(mm.group(1)) if mm else 0.0
                    except Exception:
                        return 0.0
                case_height_limit = _parse_mm_val(
                    case_obj.get('max_cpu_cooler_height_mm') or case_obj.get('cooler_clearance_mm') or case_obj.get('cpu_cooler_clearance_mm')
                )
                case_aio_support = _parse_mm_val(
                    case_obj.get('AIO_support') or case_obj.get('aio_support') or case_obj.get('max_radiator_size_mm') or case_obj.get('radiator_support_mm')
                )
                air_cond = "(n.type <> 'AIO' OR n.type IS NULL)"
                if case_height_limit > 0:
                    # Use only height_mm to avoid UnknownPropertyKeyWarning; DB schema lacks cooler_height_mm
                    air_cond = f"({air_cond} AND toFloat(n.height_mm) <= {case_height_limit})"
                if case_aio_support <= 0:
                    # Case does not support AIO: restrict to compliant air coolers
                    query_parts[1] += f" AND {air_cond}"
                else:
                    # Case supports AIO: allow either compliant AIO within limit or compliant air
                    aio_cond = f"(n.type = 'AIO' AND toFloat(n.radiator_size_mm) <= {case_aio_support})"
                    query_parts[1] += f" AND ({aio_cond} OR {air_cond})"
                if in_crisis:
                    print(f"🔥 危机模式：机箱尺寸约束保持执行（物理兼容性优先）- 高度≤{case_height_limit}mm, AIO≤{case_aio_support}mm")
        elif component_type == "case":
            # 优先个性化板型偏好 -> 回退主板板型
            pz = personalization_data or {}
            target_ff, _no_ff = self._resolve_form_factor_target(pz, "case", "motherboard")
            clause = self._build_case_form_factor_clause(target_ff) if target_ff else None
            if not clause and "motherboard" in state.get("locked_components", {}):
                mb_form = state["locked_components"]["motherboard"].get("form_factor")
                clause = self._build_case_form_factor_clause(mb_form)
            if clause:
                query_parts[1] += f" AND {clause}"
        if personalization_data:
            component_preferences = personalization_data.get('component_preferences', {})
            brand_preferences = personalization_data.get('brand_preferences', {})
            merged_preferences = {}
            if component_preferences:
                merged_preferences.update(component_preferences)
            if brand_preferences:
                for c, brand_list in brand_preferences.items():
                    if c not in merged_preferences:
                        merged_preferences[c] = {}
                    if isinstance(brand_list, list) and brand_list:
                        merged_preferences[c]['brand'] = brand_list[0]
                    elif isinstance(brand_list, str):
                        merged_preferences[c]['brand'] = brand_list
            personalization_data['component_preferences'] = merged_preferences
        if personalization_data and "component_preferences" in personalization_data:
            comp_prefs = personalization_data["component_preferences"].get(component_type, {})
            in_crisis = state.get("crisis_mode", False)
            if "color" in comp_prefs and not in_crisis:
                # 正常模式：严格执行颜色约束
                color = comp_prefs["color"]
                if label == "Ram":
                    query_parts[1] += f" AND (n.style_tags IS NOT NULL AND n.style_tags CONTAINS '{color}')"
                elif label not in ["CPU", "Storage"]:
                    query_parts[1] += f" AND (n.color IS NOT NULL AND n.color = '{color}')"
                print(f"🎯 应用{component_type}颜色约束: {color}")
            elif "color" in comp_prefs and in_crisis:
                # 危机模式：跳过颜色约束
                color = comp_prefs["color"]
                print(f"🔥 危机模式：跳过{component_type}颜色约束 {color}，优先保证兼容性")
            if "brand" in comp_prefs:
                brand = comp_prefs["brand"]
                if component_type == "cpu" and brand in ['Intel', 'AMD']:
                    query_parts[1] += f" AND n.brand = '{brand.upper()}'"
                elif component_type == "gpu":
                    if brand == 'NVIDIA':
                        query_parts[1] += f" AND (n.chip CONTAINS 'RTX' OR n.chip CONTAINS 'GTX')"
                    elif brand == 'AMD':
                        query_parts[1] += f" AND n.chip CONTAINS 'RX'"
                else:
                    query_parts[1] += f" AND n.brand = '{brand}'"
        if component_type == "motherboard" and personalization_data.get("special_features", {}).get("wifi"):
            query_parts[1] += " AND (n.WIFI IS NOT NULL AND n.WIFI <> '')"
        query = " ".join(query_parts)
        query += f" RETURN n ORDER BY n.price {sort_order} LIMIT 20"
        return query
    async def _async_compatibility_check(self, component_type, results, state):
        """调用异步兼容性校验器进行整体配置检查，对标 async_compatibility_checker"""
        try:
            print(f"开始 兼容性检查: {component_type}")
            if not self.compatibility_checker:
                return {"compatible": True, "reason": ""}
            if not results:
                return {"compatible": False, "reason": "无候选项"}
            locked_components = state.get("locked_components", {})
            test_component = results[0] if results else None
            if not test_component:
                return {"compatible": False, "reason": "无候选项"}
            temp_locked = dict(locked_components)
            temp_locked[component_type] = test_component
            temp_state = dict(state)
            temp_state["locked_components"] = temp_locked
            try:
                raw = await self.compatibility_checker.async_validate_compatibility(temp_state)
            finally:
                pass
            if isinstance(raw, dict):
                if 'compatible' in raw:
                    if 'reason' not in raw:
                        raw['reason'] = raw.get('message', '') or ''
                    return raw
                is_ok = bool(raw.get('is_compatible', True))
                reason = raw.get('message', '') or ''
                issues = raw.get('issues') or []
                if not reason and issues:
                    msgs=[]
                    for it in issues:
                        msg = it.get('message') if isinstance(it, dict) else str(it)
                        if msg:
                            msgs.append(msg)
                    if msgs:
                        reason='；'.join(msgs)
                return {"compatible": is_ok, "reason": reason}
            return {"compatible": True, "reason": ""}
        except Exception as e:
            print(f"警告 兼容性检查失败: {e}")
            return {"compatible": True, "reason": "异常放行"}

    def _build_platform_costs_section(self, platform_costs):
        """构建平台入门成本片段（对标同步版），用于在预算提示中展示 DDR4/DDR5 平台(含CPU+主板)的参考总价。"""
        section = ""
        try:
            if platform_costs:
                section += "\n**平台入门成本（用于决策参考）：**\n"
                # DDR5 平台成本
                if 'DDR5' in platform_costs:
                    d5 = platform_costs['DDR5']
                    cost = d5.get('total_entry_cost', 0) if isinstance(d5, dict) else d5
                    section += f"- DDR5 平台(含CPU+主板) 参考总价：¥{float(cost):.0f}\n"
                # DDR4 平台成本
                if 'DDR4' in platform_costs:
                    d4 = platform_costs['DDR4']
                    cost = d4.get('total_entry_cost', 0) if isinstance(d4, dict) else d4
                    section += f"- DDR4 平台(含CPU+主板) 参考总价：¥{float(cost):.0f}\n"
                section += "\n"
        except Exception:
            # 安全兜底，不让整体失败
            pass
        return section

    async def _build_replan_prompt_section(self, replan_constraints, detailed_use_case, purpose):
        """构建再规划提示段（对标同步版 prompt 结构）"""
        section = ""
        if not replan_constraints:
            return section
        ctype = replan_constraints.get('type', 'single')
        if ctype == 'golden_rules_feedback':
            reason = replan_constraints.get('reason', '')
            section = f"\n**警示 触发再规划警报：**\n{reason}\n\n**修复要求：**\n1. 严格遵守数据库快照约束\n2. 不得越界分配预算\n3. 必须写明每个调整的 reasoning\n4. CPU+GPU 优先考虑\n\n"
        elif ctype == 'component_failure_feedback':
            comp = replan_constraints.get('component', '')
            reason = replan_constraints.get('reason', '')
            section = f"\n**警告 组件失败反馈：{comp}**\n{reason}\n\n请调整预算分配并重新查询该组件。\n\n"
        else:
            reason = replan_constraints.get('reason', '')
            section = f"\n**警告 再规划约束**\n{reason}\n\n"
        return section

    async def _async_validate_and_rebalance_budgets(self, component_budgets, bedrock_costs, required_components, budget):
        """校验并回收再分配各组件预算，确保每个组件至少覆盖基石价（异步版）"""
        try:
            shortfalls = {}
            surpluses = {}
            total_deficit = 0
            for comp, budgets in component_budgets.items():
                min_price = bedrock_costs.get(comp, 0)
                if budgets['ideal'] < min_price:
                    deficit = min_price - budgets['ideal']
                    shortfalls[comp] = deficit
                    total_deficit += deficit
                    print(f"   - {comp}: 预算不足，需要补足到 ¥{min_price:.0f}")
                else:
                    surplus = budgets['ideal'] - min_price
                    surpluses[comp] = surplus
                    print(f"   - {comp}: 可让渡预算 ¥{surplus:.0f}")
            if total_deficit > 0:
                total_surplus = sum(surpluses.values())
                if total_deficit > total_surplus:
                    print(f"警告 可让渡预算不足以弥补缺口：{total_deficit:.0f} > {total_surplus:.0f}")
                    return component_budgets
                for comp in shortfalls.keys():
                    component_budgets[comp]['ideal'] = bedrock_costs[comp]
                for comp, surplus in surpluses.items():
                    if total_surplus > 0:
                        contribution = (surplus / total_surplus) * total_deficit
                        component_budgets[comp]['ideal'] -= contribution
                for comp in component_budgets:
                    ideal = component_budgets[comp]['ideal']
                    component_budgets[comp]['min'] = ideal * 0.8
                    component_budgets[comp]['max'] = ideal * 1.1
            return component_budgets
        except Exception as e:
            print(f"警告 预算回收与再分配失败: {e}")
            return component_budgets
    async def _async_select_best_component(self, results, component_type, state):
        """在候选结果中选择最合适的组件（异步版，参考同步逻辑）。
        规则：
        - 先排除回溯上下文中的冲突候选
        - 校验预算窗口与剩余预算
        - 平台/个性化/常识约束预检
        - 调用兼容性检查器进行组合校验
        - 最终进行合理性审查（避免明显不合理价格占比）
        """
        def _safe_price(component: dict) -> float:
            price = component.get('price', 0)
            try:
                return float(price)
            except (TypeError, ValueError):
                return float('inf')
        try:
            print(f"--- 选择最优候选: {component_type} ---")
            if not results:
                print(f"警告 候选结果为空: {component_type}")
                return None
            excluded_list = []
            if state.get('is_backtracking', False):
                excluded_list = state.get('backtrack_excluded', {}).get(component_type, [])
                if excluded_list:
                    print(f"警告 检测到{len(excluded_list)}个回溯排除候选")
            candidates = []
            for candidate in results:
                try:
                    candidate_name = self.get_component_field(candidate, 'name') or 'Unknown'
                    if candidate_name not in excluded_list:
                        candidates.append(candidate)
                except Exception as e:
                    print(f"警告 过滤候选异常: {e}")
                    candidates.append(candidate)
            if not candidates:
                print(f"警告 候选为空(过滤后): {component_type}")
                return None
            min_price_bound, allowed_max, baseline = self._compute_budget_window(component_type, state)
            window_parts = []
            if isinstance(min_price_bound, (int, float)) and min_price_bound > 0:
                window_parts.append(f"min:{min_price_bound:.0f}")
            if isinstance(allowed_max, (int, float)):
                window_parts.append(f"max:{allowed_max:.0f}")
            if isinstance(baseline, (int, float)):
                window_parts.append(f"baseline:{baseline:.0f}")
            if window_parts:
                print("预算窗口:", ", ".join(window_parts))
            if isinstance(allowed_max, (int, float)) and allowed_max <= 0:
                print("警告 允许最大预算<=0，放弃该组件本次选择")
                return None

            # 🔥 关键修改：使用兼容性优先排序
            if component_type == 'case' and self._case_compatibility_config.get('enable_compatibility_sorting', True):
                print("🎯 启用机箱兼容性优先排序")
                sorted_candidates = self._sort_cases_by_compatibility_optimized(candidates, component_type)
            else:
                # 其他组件保持原有价格排序
                sorted_candidates = sorted(candidates, key=_safe_price)
            for idx, candidate in enumerate(sorted_candidates, start=1):
                try:
                    candidate_name = self.get_component_field(candidate, 'name') or f'Candidate_{idx}'
                    candidate_price = _safe_price(candidate)
                    if candidate_price == float('inf'):
                        print(f"跳过 {candidate_name}: 价格无效")
                        continue
                    # 上限限制
                    if isinstance(allowed_max, (int, float)) and candidate_price > allowed_max:
                        print(f"  超出允许上限: {candidate_price:.0f} > {allowed_max:.0f}")
                        continue
                    # 剩余预算检测
                    if state.get('remaining_budget', 0) < candidate_price:
                        print(f"  超出剩余预算: {candidate_price:.0f} > {state.get('remaining_budget', 0):.0f}")
                        continue
                    # 平台/个性化/常识约束
                    if component_type == 'cpu':
                        ok = await _async_check_platform_feasibility(self, candidate, state)
                        if not ok:
                            print(f"  平台可行性不通过: {candidate_name}")
                            continue
                    ok2 = await _async_check_component_constraint_feasibility(self, component_type, candidate, state)
                    if not ok2:
                        print(f"  组件约束不通过: {candidate_name}")
                        continue
                    # 临时锁定并调用兼容性检查器
                    temp_locked = dict(state.get('locked_components', {}))
                    temp_locked[component_type] = candidate
                    temp_state = dict(state)
                    temp_state['locked_components'] = temp_locked
                    try:
                        if self.compatibility_checker:
                            comp_res = await self.compatibility_checker.async_validate_compatibility(temp_state)
                            if not comp_res.get('is_compatible', True):
                                issues = comp_res.get('issues', [])
                                issue_msg = ''
                                if issues:
                                    i0 = issues[0]
                                    if isinstance(i0, dict):
                                        issue_msg = i0.get('message') or i0.get('description') or str(i0)
                                    else:
                                        issue_msg = str(i0)
                                print(f"  组合兼容性失败: {candidate_name} -> {issue_msg}")
                                continue
                    except Exception as e:
                        print(f"警告 组合兼容性检查异常: {e}")
                    # 最终合理性审查
                    sane = await _async_is_selection_sane(self, state, component_type, candidate)
                    if not sane:
                        print("  合理性审查未通过")
                        continue
                    brand = self.get_component_field(candidate, 'brand') or ''
                    model = self.get_component_field(candidate, 'model') or candidate_name
                    full_name = f"{brand} {model}".strip()
                    print(f"成功 选择 {component_type.upper()}: {full_name} - ¥{candidate_price:.0f}")
                    return candidate
                except Exception as e:
                    print(f"警告 候选评估异常: {e}")
                    continue
            print(f"警告 无合适候选: {component_type}")
            return None
        except Exception as e:
            print(f"警告 选择器异常: {e}")
            # 兜底：在预算窗口内挑一个最接近的
            try:
                min_price_bound, allowed_max, _ = self._compute_budget_window(component_type, state)
                for candidate in sorted(results or [], key=_safe_price):
                    price = _safe_price(candidate)
                    if price == float('inf'):
                        continue
                    if isinstance(min_price_bound, (int, float)) and min_price_bound > 0 and price < min_price_bound:
                        continue
                    if isinstance(allowed_max, (int, float)) and price > allowed_max:
                        continue
                    return candidate
            except Exception:
                pass
            return results[0] if results else None

def _run_async_in_sync(async_func, *args, **kwargs):
    """
    安全的同步桥接：
    - 若当前线程无事件循环，使用 asyncio.run
    - 若已有事件循环在运行，在新线程新建事件循环执行协程
    """
    import asyncio
    import concurrent.futures

    # 检测是否有正在运行的事件循环
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    # 情况1：当前无事件循环，直接 asyncio.run
    if not loop or not loop.is_running():
        return asyncio.run(async_func(*args, **kwargs))

    # 情况2：当前已有事件循环，在线程池中新建事件循环执行
    def runner():
        new_loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(new_loop)
            return new_loop.run_until_complete(async_func(*args, **kwargs))
        finally:
            asyncio.set_event_loop(None)
            new_loop.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(runner)
        return future.result()

def async_enhanced_plan_node(state: GraphState):
    """?- ?

    LangGraph
    asyncio.run
    """
    processor = get_async_enhanced_node_processor()
    return _run_async_in_sync(processor.async_plan_node, state)

# =============================================================================
#  - ?
# =============================================================================

async def _async_check_platform_feasibility(processor, candidate_cpu: dict, state: dict) -> bool:
    """
    🔧 增强版平台可行性预检查（异步版本）
    在锁定CPU前，预检查是否存在满足所有硬性约束的兼容主板和其他组件
    支持多种个性化约束：颜色、品牌偏好、特殊功能等
    """
    try:
        print(f"--- 🔍 平台可行性预检查: CPU {processor.get_component_field(candidate_cpu, 'name')} (Socket: {processor.get_component_field(candidate_cpu, 'socket')}) ---")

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

        # 3.2 颜色约束 - 危机模式下跳过
        in_crisis = state.get("crisis_mode", False)
        if constraints.get('colors') and not in_crisis:
            # 正常模式：严格执行颜色约束
            color_conditions = " OR ".join([f"n.color = '{color}'" for color in constraints['colors']])
            query += f" AND ({color_conditions})"
            print(f"🎯 应用主板颜色约束: {constraints['colors']}")
        elif constraints.get('colors') and in_crisis:
            # 危机模式：跳过颜色约束
            print(f"🔥 危机模式：跳过主板颜色约束 {constraints['colors']}，优先保证兼容性")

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

        # 4. 执行异步查询并返回结果
        result = await async_execute_query(query, {})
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

async def _async_check_component_constraint_feasibility(processor, component_type: str, candidate: dict, state: dict) -> bool:
    """异步版组件约束可行性检查，对齐 nodes.check_component_constraint_feasibility"""
    try:
        if component_type not in ["gpu", "cpu", "motherboard", "ram", "storage", "psu", "cooler", "case"]:
            return True

        component_name = processor.get_component_field(candidate, 'name') or 'N/A'
        print(f"--- 组件约束检验: {component_type.upper()} {component_name} ---")

        personalization_data = state.get("personalization_data", {})

        # 1. 颜色约束 - 危机模式下放松约束
        in_crisis = state.get("crisis_mode", False)
        color_preferences = []
        component_preferences = personalization_data.get('component_preferences', {})
        if component_type in component_preferences and 'color' in component_preferences[component_type]:
            component_color = component_preferences[component_type]['color']
            if component_color and component_color not in ['不限', '']:
                color_preferences = [component_color]
                print(f"🎯 使用组件特定颜色需求: {component_type} -> {component_color}")

        if not color_preferences:
            global_color_prefs = personalization_data.get('color_preferences', [])
            if isinstance(global_color_prefs, list) and global_color_prefs:
                color_preferences = global_color_prefs
                print(f"🎯 使用全局颜色偏好: {color_preferences}")
            elif isinstance(global_color_prefs, str) and global_color_prefs:
                color_preferences = [global_color_prefs]

        # 危机模式下颜色约束放松为警告而非硬性失败
        if color_preferences and not in_crisis:
            # 正常模式：颜色约束为硬性要求
            if component_type in ["case", "motherboard", "gpu", "psu", "cooler", "ram"]:
                component_color = (candidate.get('color') or '').strip()
                if component_type == "ram":
                    style_tags = (candidate.get('style_tags') or '').strip()
                    if style_tags and not any(color in style_tags for color in color_preferences):
                        print(f"❌ 颜色约束失败: RAM style_tags'{style_tags}' 不包含偏好颜色 {color_preferences}")
                        return False
                else:
                    if component_color and component_color not in color_preferences:
                        print(f"❌ 颜色约束失败: 当前颜色'{component_color}' 不在偏好列表 {color_preferences} 中")
                        return False
            elif component_type in ["cpu", "storage"]:
                print(f"🔍 跳过 {component_type} 的颜色约束: 该组件无颜色属性")
            else:
                print(f"⚠️ 未知组件 {component_type} 的颜色约束处理逻辑")
        elif color_preferences and in_crisis:
            # 危机模式：颜色约束降级为警告，允许通过
            if component_type in ["case", "motherboard", "gpu", "psu", "cooler", "ram"]:
                component_color = (candidate.get('color') or '').strip()
                if component_type == "ram":
                    style_tags = (candidate.get('style_tags') or '').strip()
                    if style_tags and not any(color in style_tags for color in color_preferences):
                        print(f"🔥 危机模式警告: RAM颜色不符偏好但允许通过 - style_tags'{style_tags}' vs 偏好{color_preferences}")
                else:
                    if component_color and component_color not in color_preferences:
                        print(f"🔥 危机模式警告: 组件颜色不符偏好但允许通过 - '{component_color}' vs 偏好{color_preferences}")
            elif component_type in ["cpu", "storage"]:
                print(f"🔍 跳过 {component_type} 的颜色约束: 该组件无颜色属性")
            else:
                print(f"⚠️ 未知组件 {component_type} 的颜色约束处理逻辑")

        # 2. 品牌约束
        brand_requirements = personalization_data.get('brand_requirements', {})
        preferred_brands = brand_requirements.get(component_type, [])
        if isinstance(preferred_brands, str):
            preferred_brands = [preferred_brands]

        if preferred_brands and component_type != "gpu":
            component_brand = (candidate.get('brand') or '').strip()
            if component_brand and component_brand not in preferred_brands:
                print(f"警告 品牌约束失败: 当前品牌'{component_brand}' 不在偏好列表 {preferred_brands} 中")
                return False
            elif component_brand:
                print(f"警告 品牌约束通过: 当前品牌'{component_brand}' 属于偏好")
        elif preferred_brands and component_type == "gpu":
            print(f"警告 GPU品牌约束：已通过结果处理节点进行厂商优先级筛选（{preferred_brands}）")

        # 3. 厂商/功能约束
        if component_type == "gpu":
            gpu_preferences = personalization_data.get('gpu_vendor', [])
            if not gpu_preferences:
                gpu_brand_prefs = brand_requirements.get('gpu', [])
                if isinstance(gpu_brand_prefs, str):
                    gpu_brand_prefs = [gpu_brand_prefs]
                if any(brand.upper() in ['NVIDIA', 'GTX', 'RTX'] for brand in gpu_brand_prefs):
                    gpu_preferences.append('NVIDIA')
                if any(brand.upper() in ['AMD', 'RADEON', 'RX'] for brand in gpu_brand_prefs):
                    gpu_preferences.append('AMD')

            if gpu_preferences:
                gpu_name = processor.get_component_field(candidate, 'name') or ''
                gpu_series = candidate.get('series', '')
                gpu_chip = candidate.get('chip', '')
                upper_name = gpu_name.upper()
                upper_series = (gpu_series or '').upper()
                upper_chip = (gpu_chip or '').upper()

                is_nvidia = any(tag in upper_name for tag in ['GEFORCE', 'RTX', 'GTX']) or any(tag in upper_chip for tag in ['RTX', 'GTX']) or 'GEFORCE' in upper_series
                is_amd = any(tag in upper_name for tag in ['RADEON', 'RX']) or 'RX' in upper_chip or 'RADEON' in upper_series or 'RDNA' in upper_chip

                preferred_nvidia = any(p.upper() == 'NVIDIA' for p in gpu_preferences)
                preferred_amd = any(p.upper() == 'AMD' for p in gpu_preferences)

                print(f"警告 GPU厂商识别: name='{gpu_name}', series='{gpu_series}', chip='{gpu_chip}'")
                print(f"警告 识别结果: NVIDIA={is_nvidia}, AMD={is_amd}")

                if preferred_nvidia and not is_nvidia:
                    print("警告 GPU厂商约束失败: 用户偏好NVIDIA，但当前为AMD")
                    return False
                if preferred_amd and not is_amd:
                    print("警告 GPU厂商约束失败: 用户偏好AMD，但当前为NVIDIA")
                    return False

                print("警告 GPU厂商约束通过")

        if component_type == "cpu":
            cpu_preferences = personalization_data.get('cpu_vendor', [])
            if not cpu_preferences:
                cpu_brand_prefs = brand_requirements.get('cpu', [])
                if isinstance(cpu_brand_prefs, str):
                    cpu_brand_prefs = [cpu_brand_prefs]
                if any(brand.upper() in ['INTEL', 'CORE'] for brand in cpu_brand_prefs):
                    cpu_preferences.append('Intel')
                if any(brand.upper() in ['AMD', 'RYZEN'] for brand in cpu_brand_prefs):
                    cpu_preferences.append('AMD')

            if cpu_preferences:
                cpu_name = (processor.get_component_field(candidate, 'name') or '').upper()
                cpu_brand = (candidate.get('brand') or '').upper()
                is_intel = any(tag in cpu_name for tag in ['I3', 'I5', 'I7', 'I9', 'INTEL', 'CORE']) or 'INTEL' in cpu_brand
                is_amd = 'AMD' in cpu_brand or 'RYZEN' in cpu_name

                preferred_intel = any(p.upper() == 'INTEL' for p in cpu_preferences)
                preferred_amd = any(p.upper() == 'AMD' for p in cpu_preferences)

                if preferred_intel and not is_intel:
                    print("警告 CPU厂商约束失败: 用户偏好Intel，但当前为AMD")
                    return False
                if preferred_amd and not is_amd:
                    print("警告 CPU厂商约束失败: 用户偏好AMD，但当前为Intel")
                    return False

                print("警告 CPU厂商约束通过")

        if component_type == "ram":
            ram_type_pref = personalization_data.get('ram_type')
            if ram_type_pref:
                component_ram_type = candidate.get('ram_type', '')
                if component_ram_type and component_ram_type != ram_type_pref:
                    print(f"警告 内存类型约束失败: 当前为'{component_ram_type}'，偏好为'{ram_type_pref}'")
                    return False

            min_ram_speed = personalization_data.get('min_ram_speed')
            if min_ram_speed:
                component_speed = candidate.get('speed_mhz', 0)
                if component_speed and component_speed < min_ram_speed:
                    print(f"警告 内存频率约束失败: 当前频率{component_speed}MHz 低于要求{min_ram_speed}MHz")
                    return False

        # 4. 特殊功能约束
        special_features = personalization_data.get('special_features', {})
        if component_type == "motherboard":
            wifi_requirement = None
            if isinstance(special_features, dict) and special_features.get('wifi'):
                wifi_requirement = special_features.get('wifi')
            elif isinstance(special_features, list) and 'wifi' in [f.lower() for f in special_features if isinstance(f, str)]:
                wifi_requirement = True

            if wifi_requirement:
                candidate_wifi = processor.get_component_field(candidate, 'wifi')
                if wifi_requirement == 'WIFI6':
                    if candidate_wifi != 'WIFI6':
                        print(f"警告 WiFi6约束失败: 主板不支持WIFI6 (实际: {candidate_wifi})")
                        return False
                    print("警告 WiFi6约束通过")
                elif wifi_requirement == 'WIFI7':
                    if candidate_wifi != 'WIFI7':
                        print(f"警告 WiFi7约束失败: 主板不支持WIFI7 (实际: {candidate_wifi})")
                        return False
                    print("警告 WiFi7约束通过")
                else:
                    if not (candidate_wifi and candidate_wifi != '无' and candidate_wifi.startswith('WIFI')):
                        print(f"警告 WiFi约束失败: 主板不支持WiFi (实际: {candidate_wifi})")
                        return False
                    print(f"警告 WiFi约束通过 (支持: {candidate_wifi})")

        if component_type == "psu":
            # PSU模组化约束
            required_modularity = None
            if isinstance(special_features, dict) and special_features.get('modularity'):
                required_modularity = special_features['modularity']
            elif isinstance(special_features, list):
                modularity_features = [f for f in special_features if isinstance(f, str) and 'modularity' in f.lower()]
                if modularity_features:
                    required_modularity = 'Full'

            if required_modularity:
                component_modularity = candidate.get('modularity', '')
                if required_modularity == 'Full' and component_modularity != 'Full':
                    print(f"警告 模组化约束失败: 电源模组化'{component_modularity}' 与需求'{required_modularity}' 不符")
                    return False
                print("警告 模组化约束通过")

            # PSU长度约束 (ITX约束 vs 标准约束)
            psu_prefs = component_preferences.get("psu", {})
            length_constraint = psu_prefs.get("length_constraint")
            has_itx_constraint = length_constraint and "≤125mm" in str(length_constraint)

            if has_itx_constraint:
                # ITX约束：电源长度≤125mm
                psu_length = candidate.get('length_mm')
                if psu_length:
                    try:
                        length_value = float(psu_length)
                        if length_value > 125:
                            print(f"警告 PSU长度约束失败: 当前长度{length_value}mm > ITX要求125mm")
                            return False
                        print(f"警告 PSU长度约束通过: {length_value}mm ≤ 125mm")
                    except (ValueError, TypeError):
                        print(f"警告 PSU长度数据无效: {psu_length}")
                        return False
                else:
                    # 没有长度数据时，假设不符合ITX要求
                    print("警告 PSU长度约束失败: 缺少长度信息，ITX场景下拒绝")
                    return False
            else:
                # 🛡️ 标准配置：防御性检查，排除过小电源
                psu_length = candidate.get('length_mm')
                if psu_length:
                    try:
                        length_value = float(psu_length)
                        if length_value < 140:
                            print(f"警告 PSU长度防御性拒绝: 标准配置下长度{length_value}mm < 140mm (疑似SFX电源)")
                            return False
                        print(f"警告 PSU长度检查通过: 标准配置{length_value}mm ≥ 140mm")
                    except (ValueError, TypeError):
                        print(f"警告 PSU长度数据无效，标准配置下保守通过: {psu_length}")
                        # 标准配置下，数据无效时保守通过（假设为正常ATX电源）
                else:
                    print("警告 PSU长度信息缺失，标准配置下保守通过（假设为ATX电源）")
                    # 标准配置下，缺失长度信息时保守通过

        if component_type == "gpu":
            # GPU长度约束 (ITX约束)
            gpu_prefs = component_preferences.get("gpu", {})
            length_constraint = gpu_prefs.get("length_constraint")
            if length_constraint and "≤320mm" in str(length_constraint):
                # ITX约束：显卡长度≤320mm
                gpu_length = candidate.get('length_mm')
                if gpu_length:
                    try:
                        length_value = float(gpu_length)
                        if length_value > 320:
                            print(f"警告 GPU长度约束失败: 当前长度{length_value}mm > ITX要求320mm")
                            return False
                        print(f"警告 GPU长度约束通过: {length_value}mm ≤ 320mm")
                    except (ValueError, TypeError):
                        print(f"警告 GPU长度数据无效: {gpu_length}")
                else:
                    # 没有长度数据时，假设不符合ITX要求
                    print("警告 GPU长度约束失败: 缺少长度信息，ITX场景下拒绝")
                    return False

        print("警告 组件约束全部通过")
        return True
    except Exception as e:
        print(f"警告 组件约束检查失败: {e}")
        return True  # 异常时放宽处理

async def _async_is_selection_sane(processor, state: dict, component_type: str, candidate: dict) -> bool:
    """异步版最终合理性审查，与 nodes.is_selection_sane 对齐"""
    try:
        price = candidate.get('price', 0)
        if price == 0:
            return True

        total_budget = state.get('total_budget', 0)
        retry_attempts = state.get('retry_attempts', 0)

        if retry_attempts >= 5:
            print(f"  - Sanity Check RELAXED: 重试{retry_attempts}次后放宽检查标准")
            return True

        budget_ratio_limit = 0.18 if retry_attempts < 3 else 0.25
        if total_budget and component_type in ['case', 'cooler', 'psu'] and price > total_budget * budget_ratio_limit:
            print(f"  - Sanity Check FAILED: {component_type} price (￥{price}) is over {budget_ratio_limit*100:.0f}% of total budget (￥{total_budget}).")
            return False

        if component_type == 'cooler':
            locked_components = state.get('locked_components', {})
            if 'cpu' in locked_components:
                cpu_price = locked_components['cpu'].get('price', 0)
                cooler_ratio_limit = 0.8 if retry_attempts < 3 else 1.2
                if cpu_price > 0 and price > cpu_price * cooler_ratio_limit:
                    print(f"  - Sanity Check FAILED: Cooler price (￥{price}) is too high compared to CPU price (￥{cpu_price}). Limit: {cooler_ratio_limit*100:.0f}%")
                    return False

        if component_type == 'psu':
            locked_components = state.get('locked_components', {})
            if 'gpu' in locked_components:
                gpu_price = locked_components['gpu'].get('price', 0)
                psu_ratio_limit = min(0.5 + (retry_attempts * 0.1), 0.8)
                if gpu_price > 0 and price > gpu_price * psu_ratio_limit:
                    print(f"  - Sanity Check FAILED: PSU price (￥{price}) is over {psu_ratio_limit*100:.0f}% of GPU price (￥{gpu_price}).")
                    return False

        return True
    except Exception as e:
        print(f"警告 选择合理性检查异常: {e}")
        return True


def async_enhanced_cypher_generation_node(state: GraphState):
    """异步模式: Cypher 生成节点"""
    processor = get_async_enhanced_node_processor()
    return _run_async_in_sync(processor.async_cypher_generation_node, state)


def async_enhanced_results_processing_node(state: GraphState):
    """异步模式: 结果处理节点"""
    processor = get_async_enhanced_node_processor()
    return _run_async_in_sync(processor.async_results_processing_node, state)


def async_enhanced_re_plan_node(state: GraphState):
    """异步模式: 重新规划节点"""
    processor = get_async_enhanced_node_processor()
    return _run_async_in_sync(processor.async_re_plan_node, state)
