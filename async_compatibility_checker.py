#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Dict, List, Optional
from state import GraphState
import asyncio

class AsyncCompatibilityChecker:
    def __init__(self, async_manager):
        self.async_manager = async_manager

    def _parse_mm(self, value, default: float = 0.0) -> float:
        """Parse millimeter-like numeric fields, accepting variants like '360', '360mm', 360.0, None."""
        try:
            if value is None:
                return float(default)
            s = str(value).strip().lower()
            # remove trailing units
            s = s.replace('mm', '').strip()
            if not s:
                return float(default)
            return float(s)
        except Exception:
            return float(default)

    def _parse_wattage(self, wattage_str, default_value: int = 0) -> int:
        try:
            if wattage_str is None:
                return default_value
            s = str(wattage_str).strip().upper()
            if s.endswith('W'):
                s = s[:-1].strip()
            return int(float(s))
        except Exception:
            return default_value

    def _parse_supported_sockets(self, socket_val) -> List[str]:
        """Robustly parse supported_sockets into a list of tokens.

        Accepts inputs like:
        - ["AM4", "AM5", "LGA1700"] (list)
        - "AM4, AM5, LGA1700" (comma)
        - "AM4/AM5|LGA1700" (mixed separators)
        - "AM5 AM4" (whitespace)
        - "['AM4','AM5']" (stringified list)
        Normalizes case and trims extraneous characters.
        """
        try:
            if socket_val is None or socket_val == 'null':
                return []
            import re
            tokens: List[str] = []
            if isinstance(socket_val, list):
                raw_vals = socket_val
                tokens = [str(v) for v in raw_vals]
            else:
                s = str(socket_val)
                # remove brackets/quotes and normalize case
                s = re.sub(r"[\[\]\(\)\{\}\"]", "", s)
                s = s.replace("'", "")
                s = s.upper()
                # split on common separators: comma, slash, pipe, semicolon, Chinese comma/sep, whitespace
                parts = re.split(r"[\s,\/\|;、，]+", s)
                tokens = [p for p in parts if p]
            # final cleanup: strip spaces and collapse internal spaces like 'LGA 1700' -> 'LGA1700'
            normd = []
            for t in tokens:
                tt = str(t).strip().upper().replace(" ", "")
                if tt:
                    normd.append(tt)
            # de-duplicate while preserving order
            seen = set()
            out: List[str] = []
            for v in normd:
                if v not in seen:
                    seen.add(v)
                    out.append(v)
            return out
        except Exception:
            try:
                return [str(socket_val).strip()] if socket_val else []
            except Exception:
                return []

    async def async_validate_compatibility(self, state: GraphState) -> Dict[str, any]:
        try:
            locked_components = state.get('locked_components', {}) or {}
            if len(locked_components) < 2:
                return {"is_compatible": True, "issues": [], "message": "Not enough components; skip compatibility check"}

            checks = [
                self._async_check_cpu_motherboard_compatibility(locked_components),
                self._async_check_ram_motherboard_compatibility(locked_components),
                self._async_check_gpu_motherboard_compatibility(locked_components),
                self._async_check_power_supply_compatibility(locked_components),
                self._async_check_case_compatibility(locked_components),
                self._async_check_cooler_compatibility(locked_components),
                self._async_check_storage_compatibility(locked_components),
            ]

            results = await asyncio.gather(*checks, return_exceptions=True)
            all_issues: List[Dict] = []
            for res in results:
                if isinstance(res, dict) and not res.get('is_compatible', True):
                    all_issues.extend(res.get('issues', []))

            ok = len(all_issues) == 0
            return {"is_compatible": ok, "issues": all_issues, "message": ("All compatible" if ok else f"Found {len(all_issues)} compatibility issues")}
        except Exception as e:
            return {"is_compatible": False, "issues": [{"type": "system_error", "message": f"compatibility check exception: {e}"}]}

    async def _async_check_cpu_motherboard_compatibility(self, components: Dict) -> Dict:
        try:
            if 'cpu' not in components or 'motherboard' not in components:
                return {"is_compatible": True, "issues": []}
            cpu = components['cpu']; mb = components['motherboard']
            cpu_socket = cpu.get('socket'); mb_socket = mb.get('socket')
            if not cpu_socket or not mb_socket:
                return {"is_compatible": True, "issues": []}
            if str(cpu_socket) != str(mb_socket):
                return {"is_compatible": False, "issues": [{
                    "type": "socket_mismatch",
                    "components": ["cpu", "motherboard"],
                    "message": f"CPU socket {cpu_socket} != MB socket {mb_socket}",
                    "severity": "critical"
                }]}
            return {"is_compatible": True, "issues": []}
        except Exception:
            return {"is_compatible": True, "issues": []}

    async def _async_check_ram_motherboard_compatibility(self, components: Dict) -> Dict:
        try:
            if 'ram' not in components or 'motherboard' not in components:
                return {"is_compatible": True, "issues": []}
            ram = components['ram']; mb = components['motherboard']
            ram_type = (ram.get('ram_type') or '').strip()
            mb_supported = (mb.get('ram_type_supported') or '').strip()
            if not ram_type or not mb_supported:
                return {"is_compatible": True, "issues": []}
            def norm(v: str) -> str:
                u = (v or '').upper().strip()
                if 'DDR5' in u: return 'DDR5'
                if 'DDR4' in u: return 'DDR4'
                if 'DDR3' in u: return 'DDR3'
                return u
            if norm(ram_type) != norm(mb_supported):
                return {"is_compatible": False, "issues": [{
                    "type": "ram_type_mismatch",
                    "components": ["ram", "motherboard"],
                    "message": f"RAM {norm(ram_type)} vs MB supports {norm(mb_supported)}",
                    "severity": "critical"
                }]}
            return {"is_compatible": True, "issues": []}
        except Exception:
            return {"is_compatible": True, "issues": []}

    async def _async_check_gpu_motherboard_compatibility(self, components: Dict) -> Dict:
        try:
            return {"is_compatible": True, "issues": []}
        except Exception:
            return {"is_compatible": True, "issues": []}

    async def _async_check_power_supply_compatibility(self, components: Dict) -> Dict:
        try:
            if 'psu' not in components:
                return {"is_compatible": True, "issues": []}
            psu = components['psu']
            psu_w = self._parse_wattage(psu.get('wattage', '0W'), 0)
            est = 0
            if 'cpu' in components:
                est += self._parse_wattage(components['cpu'].get('tdp_watt', '65W'), 65)
            if 'gpu' in components:
                est += self._parse_wattage(components['gpu'].get('tdp_watt', '150W'), 150)
            est += 50
            required = int(est * 1.3)
            if psu_w < required:
                # Do not block (sync has no such rule); treat as pass
                return {"is_compatible": True, "issues": []}
            return {"is_compatible": True, "issues": []}
        except Exception:
            return {"is_compatible": True, "issues": []}

    async def _async_check_case_compatibility(self, components: Dict) -> Dict:
        try:
            if 'case' not in components:
                return {"is_compatible": True, "issues": []}
            pc_case = components['case']
            # Case vs Motherboard form factor
            if 'motherboard' in components:
                mb = components['motherboard']
                def nff(v: Optional[str]) -> str:
                    u = (str(v or '').upper())
                    if 'ITX' in u: return 'ITX'
                    if 'MATX' in u or 'MICRO' in u or 'M-ATX' in u: return 'MATX'
                    if 'ATX' in u: return 'ATX'
                    return ''
                case_ff = nff(pc_case.get('supported_form_factors'))
                mb_ff = nff(mb.get('form_factor'))
                levels = {'ATX':3,'MATX':2,'ITX':1}
                if case_ff and mb_ff and levels.get(case_ff,0) < levels.get(mb_ff,0):
                    return {"is_compatible": False, "issues": [{
                        "type": "case_motherboard_form_factor_mismatch",
                        "components": ["case","motherboard"],
                        "message": f"Case supports {case_ff} but MB is {mb_ff}",
                        "severity": "critical"
                    }]}
            # GPU length vs case
            if 'gpu' in components:
                try:
                    gl = float(components['gpu'].get('length_mm') or 0)
                    cl = float(pc_case.get('max_gpu_length_mm') or 0)
                    if gl and cl and gl > cl:
                        return {"is_compatible": False, "issues": [{
                            "type": "gpu_length_exceeds_case_limit",
                            "components": ["case","gpu"],
                            "message": f"GPU length {gl}mm > case limit {cl}mm",
                            "severity": "critical"
                        }]}
                except Exception:
                    pass
            # Cooler height / AIO radiator vs case
            if 'cooler' in components:
                cooler = components['cooler']
                ctype_raw = (cooler.get('type') or cooler.get('cooler_type') or '').strip().upper()
                # Parse cooler dimensions
                cooler_height = self._parse_mm(cooler.get('height_mm') or cooler.get('cooler_height_mm'))
                radiator_size = self._parse_mm(
                    cooler.get('radiator_size_mm') or cooler.get('radiator_mm') or cooler.get('radiator_size')
                )
                # Parse case limits with fallbacks
                case_height_limit = self._parse_mm(
                    pc_case.get('max_cpu_cooler_height_mm') or pc_case.get('cooler_clearance_mm') or pc_case.get('cpu_cooler_clearance_mm')
                )
                case_aio_support = self._parse_mm(
                    pc_case.get('AIO_support') or pc_case.get('aio_support') or pc_case.get('max_radiator_size_mm') or pc_case.get('radiator_support_mm')
                )

                # Air cooler check
                if (ctype_raw == 'AIR' or (ctype_raw == '' and cooler_height > 0)) and case_height_limit > 0 and cooler_height > 0:
                    if cooler_height > case_height_limit:
                        return {"is_compatible": False, "issues": [{
                            "type": "cooler_height_exceeds_case_limit",
                            "components": ["case","cooler"],
                            "message": f"Cooler height {cooler_height}mm > case limit {case_height_limit}mm",
                            "severity": "critical"
                        }]}

                # AIO radiator check
                if (ctype_raw == 'AIO' or (ctype_raw == '' and radiator_size > 0)) and radiator_size > 0:
                    # If case has no declared AIO support (NULL/0), treat as NOT supported
                    if case_aio_support <= 0:
                        return {"is_compatible": False, "issues": [{
                            "type": "aio_not_supported_by_case",
                            "components": ["case","cooler"],
                            "message": "Case does not declare AIO support",
                            "severity": "critical"
                        }]}
                    if radiator_size > case_aio_support:
                        return {"is_compatible": False, "issues": [{
                            "type": "aio_radiator_exceeds_case_limit",
                            "components": ["case","cooler"],
                            "message": f"AIO radiator {radiator_size}mm > case support {case_aio_support}mm",
                            "severity": "critical"
                        }]}
            # PSU length vs case - 增强物理兼容性检查
            if 'psu' in components:
                try:
                    psu_length = float(components['psu'].get('length_mm') or 0)
                    case_max_length = float(pc_case.get('max_psu_length_mm') or 0)

                    # 标准长度超限检查
                    if psu_length and case_max_length and psu_length > case_max_length:
                        return {"is_compatible": False, "issues": [{
                            "type": "psu_length_exceeds_case_limit",
                            "components": ["case","psu"],
                            "message": f"PSU length {psu_length}mm > case limit {case_max_length}mm",
                            "severity": "critical"
                        }]}

                    # 🛡️ 鲁棒性检查：仅检测明显的物理不兼容
                    if psu_length > 0 and case_max_length > 0:
                        # 检测危险配置：标准电源配ITX机箱
                        if psu_length >= 140 and case_max_length <= 130:
                            return {"is_compatible": False, "issues": [{
                                "type": "standard_psu_in_itx_case",
                                "components": ["case","psu"],
                                "message": f"标准电源({psu_length}mm)无法安装到ITX机箱(限制{case_max_length}mm)，需要SFX电源",
                                "severity": "critical"
                            }]}

                        # 注释：MATX机箱电源长度限制差异很大(140-180mm)，不做合理性判断
                        # 有些紧凑型MATX机箱确实只能装140mm电源，所以移除SFX vs 标准机箱的判断

                except Exception:
                    pass
            return {"is_compatible": True, "issues": []}
        except Exception:
            return {"is_compatible": True, "issues": []}

    async def _async_check_cooler_compatibility(self, components: Dict) -> Dict:
        try:
            if 'cooler' not in components or 'cpu' not in components:
                return {"is_compatible": True, "issues": []}
            cooler = components['cooler']; cpu = components['cpu']
            cpu_socket = cpu.get('socket')
            cooler_sockets = self._parse_supported_sockets(cooler.get('supported_sockets', []))
            if cpu_socket and cooler_sockets and cpu_socket not in cooler_sockets:
                return {"is_compatible": False, "issues": [{
                    "type": "cooler_socket_mismatch",
                    "components": ["cooler","cpu"],
                    "message": f"Cooler does not support CPU socket {cpu_socket}",
                    "severity": "critical"
                }]}
            cpu_tdp = self._parse_wattage(cpu.get('tdp_watt', '0'), 0)
            try:
                cooler_tdp = int(float(cooler.get('tdp_rating_watt', 0) or 0))
            except Exception:
                cooler_tdp = 0
            if cpu_tdp and cooler_tdp and cooler_tdp < cpu_tdp:
                return {"is_compatible": False, "issues": [{
                    "type": "cooler_tdp_insufficient",
                    "components": ["cooler","cpu"],
                    "message": f"Cooler TDP {cooler_tdp}W < CPU TDP {cpu_tdp}W",
                    "severity": "critical"
                }]}
            return {"is_compatible": True, "issues": []}
        except Exception:
            return {"is_compatible": True, "issues": []}

    async def _async_check_storage_compatibility(self, components: Dict) -> Dict:
        """放宽存储兼容性校验：取消代际/槽位限制，只要是M.2/NVMe均视为兼容。"""
        try:
            # 需求：去除掉Storage兼容性检测，只要是M.2接口（NVMe/PCIe 3.0/4.0/5.0）都可以选择
            # 为最大兼容性，这里直接对存储返回兼容通过，不再因主板M.2代际限制而失败。
            return {"is_compatible": True, "issues": []}
        except Exception:
            return {"is_compatible": True, "issues": []}

    async def async_get_reselection_priority(self, compatibility_result: Dict, state: GraphState) -> List[str]:
        try:
            if compatibility_result.get('is_compatible', True):
                return []
            issues = compatibility_result.get('issues', [])
            critical_components = []
            priority_order = ["case", "cooler", "psu", "storage", "ram", "gpu", "motherboard", "cpu"]
            for issue in issues:
                if issue.get('severity') == 'critical':
                    for c in issue.get('components', []):
                        if c not in critical_components:
                            critical_components.append(c)
            return [c for c in priority_order if c in critical_components]
        except Exception:
            return []


def create_async_compatibility_checker(async_manager):
    return AsyncCompatibilityChecker(async_manager)
