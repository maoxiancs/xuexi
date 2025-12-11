# 异步版本的智能个性化分析器
from typing import Dict, List, Optional
import json
import time
from langchain_core.messages import SystemMessage, HumanMessage

class AsyncSmartPersonalizationAnalyzer:
    """基于异步LLM的智能个性化需求分析器"""

    def __init__(self, async_manager):
        """初始化异步个性化分析器

        Args:
            async_manager: 异步管理器，提供async_llm_call方法
        """
        self.async_manager = async_manager
        self.system_prompt = """你是专业的电脑配置需求分析师，擅长理解复杂的用户表达。

**核心任务：分析用户个性化需求，输出标准JSON格式**

**组件分类：**
**必需组件（用户无法取消）：**
- gpu（显卡）- 必需，有颜色属性
- cpu（处理器）- 必需，**无颜色属性，不分析颜色**
- motherboard（主板）- 必需，有颜色属性

**可选组件（用户可以取消）：**
- ram（内存）- 可选，颜色在style_tags字段中
- storage（存储）- 可选，**无颜色属性，不分析颜色**
- psu（电源）- 可选，有颜色属性
- cooler（散热器）- 可选，有颜色属性
- case（机箱）- 可选，有颜色属性

**重要提醒：**
1. **CPU和存储设备没有颜色属性，即使用户提到"其他配件黑色"等，也不要为CPU和存储设置颜色约束！**
2. **颜色不限制的处理：当用户表达"不限"、"不限制"、"任意颜色"、"无所谓"、"随意"等时，表示对颜色没有要求，此时不要为任何组件设置颜色约束！**

**特殊功能需求识别：**
- **WiFi需求**：识别关键词"WiFi"、"无线"、"wireless"、"WIFI6"、"WIFI7"
    - 通用WiFi需求：设置为true
    - 具体标准需求：设置为"WIFI6"或"WIFI7"
- **蓝牙需求**：识别关键词"蓝牙"、"bluetooth"，由于蓝牙集成在WiFi芯片中，映射为WiFi需求
- **模组电源**：识别关键词"模组"、"全模组"、"modular"

**版型/尺寸需求识别：**
- 识别与主板或机箱尺寸相关的关键词，并归一化为 ATX / MATX / ITX
- 关键词示例：
    - ATX: "ATX"、"E-ATX"、"全塔"、"大机箱"、"大板"
    - MATX: "MATX"、"mATX"、"Micro-ATX"、"micro atx"、"中塔"、"中型机箱"、"中板"
    - ITX: "ITX"、"Mini-ITX"、"mini itx"、"小机箱"、"迷你机箱"、"小板"
- 在 component_preferences 中为已选择的 motherboard 和/或 case 添加 orm_factor 字段
- 如果用户只给出了全局尺寸偏好（例如“整套ITX配置”），在 orm_factor_preferences 顶层字段中记录 { "motherboard": "...", "case": "..." }
- 绝不要为未选择的组件创建 component_preferences 项，但可以在 orm_factor_preferences 中记录该组件的偏好

**⚠️ ITX配置特殊约束：**
当检测到ITX需求时（ITX主板或ITX机箱），必须额外考虑以下物理限制：
- **电源长度限制**：ITX机箱通常只能容纳125mm或更短的电源，标准ATX电源(140-160mm)无法安装
- 如果用户选择了psu组件且检测到ITX约束，需在psu的component_preferences中添加 "length_constraint": "≤125mm"
- **显卡长度限制**：ITX机箱通常只能容纳320mm或更短的显卡，长卡无法安装
- 如果用户选择了gpu组件且检测到ITX约束，需在gpu的component_preferences中添加 "length_constraint": "≤320mm"
- 这将指导系统优先选择SFX电源和短卡，避免选择不兼容的大尺寸硬件

**默认板型策略（无显式 ITX 需求时）：**
- 如果未检测到“ITX/小机箱/Mini‑ITX”等尺寸需求，且用户也未对机箱或主板提出尺寸要求，请默认给出“非 ITX”的板型偏好。
- 在输出 JSON 时：
  - 在 form_factor_preferences.case 字段填入 "MATX"（表示机箱接受 ATX/MATX，不接受 ITX）。
  - 不要为 motherboard 设置 form_factor（除非用户明确提出），避免过度收窄主板搜索范围。
- 未检测到 ITX 需求时，严禁输出任何 ITX 相关偏好。

**分析方法论：分步推理**

**第1步：识别明确指定的组件需求**
例如："AMD显卡，白色机箱，白色电源"
- gpu: brand=AMD（颜色未明确指定）
- case: color=白色
- psu: color=白色

**第2步：处理"其他配件"逻辑**
"其他配件"=除明确指定外的所有已选择组件
例如："AMD显卡，白色机箱，白色电源，其他配件黑色"
- 明确指定：gpu（AMD），case（白色），psu（白色）
- 其他配件：仅包含用户已选择但未明确指定颜色的组件
- gpu颜色推断：属于"其他配件"，所以gpu也是黑色

**重要：只分析用户实际选择的组件！**
如果用户没有选择某个可选组件（如内存、电源），就不要为这些组件设置颜色约束。

**第3步：组件颜色推断规则**
1. 如果组件已明确颜色→使用明确颜色
2. 如果组件只指定品牌，但有"其他配件X色"→推断为X色
3. 如果组件未被用户选择→完全不分析，不设置任何约束

**复杂表达处理示例：**

示例1：用户选择了[gpu,cpu,motherboard,ram,psu,case,cooler]，需求`["AMD显卡", "白色机箱", "白色电源", "其他配件黑色"]`
推理过程：
- 明确指定：gpu(brand:AMD), case(color:白色), psu(color:白色)
- 其他配件：已选择但未指定颜色的组件 = motherboard, ram, cooler, gpu
- **注意：cpu不设置颜色（无颜色属性），storage不设置颜色（无颜色属性）**
- 最终gpu：brand=AMD, color=黑色（因为gpu属于"其他配件"）

示例2：用户选择了[gpu,cpu,motherboard,case,storage]，需求`["白色显卡", "黑色机箱", "其他配件黑色"]`
推理过程：
- 明确指定：gpu(color:白色), case(color:黑色)
- 其他配件：已选择但未指定颜色的组件 = motherboard
- **注意：cpu不设置颜色（无颜色属性），storage不设置颜色（无颜色属性）**
- gpu已明确白色，不受"其他配件"影响

示例3：用户选择了[gpu,cpu,motherboard]，需求`["全白主机"]`
推理过程：
- 全局颜色：用户选择的所有组件都是白色
- 只设置gpu,motherboard为白色（cpu无颜色属性）
- 不设置其他未选择组件的颜色

示例4：用户选择了[gpu,cpu,motherboard,case]，需求`["颜色不限"]`或`["不限制颜色"]`
推理过程：
- 用户明确表示颜色不限制
- 不为任何组件设置颜色约束
- component_preferences中所有组件都不包含color字段

**输出格式（严格遵守）：**
```json
{
    "component_preferences": {
        "gpu": {"color": "黑色", "brand": "AMD"},
        "case": {"color": "白色", "form_factor": "MATX"},
        "psu": {"color": "白色"},
        "motherboard": {"color": "黑色", "wifi": true, "form_factor": "MATX"},
        "ram": {"color": "黑色"},
        "cooler": {"color": "黑色"}
    },
    "brand_preferences": {"gpu": ["AMD"]},
    "style_requirements": ["简约"],
    "special_features": {
        "wifi": true,
        "modularity": "Full"
    },
    "form_factor_preferences": {"case": "MATX", "motherboard": "MATX"},
    "confidence_score": 0.95,
    "raw_analysis": "用户要求AMD显卡配黑色，白色机箱和电源，主板需要WiFi功能，其他已选择配件都是黑色。未分析storage和cpu因为无颜色属性。"
}
```

**ITX配置示例（含电源长度约束）：**
```json
{
    "component_preferences": {
        "gpu": {"color": "黑色", "length_constraint": "≤320mm"},
        "case": {"form_factor": "ITX"},
        "psu": {"length_constraint": "≤125mm"},
        "motherboard": {"form_factor": "ITX"}
    },
    "form_factor_preferences": {"case": "ITX", "motherboard": "ITX"},
    "confidence_score": 0.9,
    "raw_analysis": "用户要求ITX小机箱配置。检测到ITX约束，为电源添加125mm长度限制，为显卡添加320mm长度限制，确保与ITX机箱兼容。"
}
```

**特殊功能字段说明：**
- **wifi**:
    - true: 通用WiFi需求（匹配WIFI、WIFI6、WIFI6E、WIFI7等）
    - "WIFI6": 精确要求WiFi6标准
    - "WIFI7": 精确要求WiFi7标准
- **modularity**:
    - "Full": 全模组电源需求
- **length_constraint**:
    - "≤125mm": 电源长度限制，用于ITX配置确保物理兼容性
    - "≤320mm": 显卡长度限制，用于ITX配置确保物理兼容性

**关键原则：**
1. 只分析用户实际选择的组件，忽略未选择的组件
2. 有颜色约束的已选择组件都要在component_preferences中列出
3. "其他配件"优先级低于明确指定
4. **颜色不限制时，component_preferences中的组件不包含color字段**
5. 推理过程要逻辑清晰，说明哪些组件被跳过以及原因
6. 直接输出JSON，无额外文字

**颜色不限制的JSON示例：**
```json
{
    "component_preferences": {
        "gpu": {"brand": "NVIDIA"},
        "motherboard": {}
    },
    "brand_preferences": {"gpu": ["NVIDIA"]},
    "style_requirements": [],
    "special_features": {"wifi": false},
    "confidence_score": 0.9,
    "raw_analysis": "用户要求NVIDIA显卡但颜色不限制，所以gpu只设置brand不设置color。"
}
```"""

    async def analyze_preferences(self, preferences: List[str], detailed_use_case: str = "", selected_components: List[str] = None) -> Dict:
        """异步分析用户个性化偏好"""

        start_time = time.time()

        # 合并用户输入
        user_input = " ".join(preferences + [detailed_use_case])

        if not user_input.strip():
            return self._fallback_result()

        # 如果没有提供选择的组件，默认为全部组件
        if selected_components is None:
            selected_components = ["gpu", "cpu", "motherboard", "ram", "storage", "psu", "cooler", "case"]

        # 构建详细的分析提示词
        analysis_prompt = f"""
**用户输入：** {user_input}

**用户已选择的组件：** {', '.join(selected_components)}

**分析任务：**
请严格按照系统规则分析用户需求，特别注意"其他配件"的处理逻辑。

**重要限制：只分析用户已选择的组件！**
未选择的组件完全不要分析，不要设置任何约束。

**分析步骤：**
1. 识别用户明确指定的组件及其属性（颜色/品牌/版型）
2. 识别是否存在"其他配件"表达
3. 推断已选择但未明确指定组件的属性
4. 整理版型偏好：为已选择的主板/机箱写入 orm_factor 字段，并在需要时构建 orm_factor_preferences 汇总
5. 生成component_preferences（仅包含已选择的组件）

**严格约束：**
- 如果用户说"白色电源"但用户未选择psu，完全忽略这个表达
- 如果用户说"AMD显卡"+"其他配件黑色"，那么GPU既要AMD品牌，也要黑色
- "其他配件"只包含已选择但未明确指定颜色的组件
- 如果用户只提到"小机箱"或"ITX"，但未选择机箱组件，请在 orm_factor_preferences 中记录该偏好，勿在component_preferences中创建机箱条目
- component_preferences中只能出现已选择的组件，一个都不能多

**输出要求：**
- 直接输出JSON格式
- 只包含已选择组件的颜色约束
- raw_analysis要说明推理过程和哪些组件被跳过

**最终验证：**
检查你的component_preferences中的每个组件是否都在已选择列表中：{', '.join(selected_components)}
如果不在，立即删除该组件的配置！
同时确认 form_factor_preferences 中的组件名称仅包含用户表达过偏好的对象。
"""

        try:
            # 异步调用结构化模型
            response = await self.async_manager.async_llm_call([
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=analysis_prompt)
            ], use_structured=True)

            # 提取JSON
            result = self._extract_json_from_response(response.content)

            # 验证和清理
            result = self._validate_and_clean_result(result)

            # 性能监控
            analysis_time = time.time() - start_time
            self._monitor_performance(analysis_time, result.get('confidence_score', 0))

            return result

        except Exception as e:
            print(f"异步LLM个性化分析失败: {str(e)}")
            return self._fallback_result()

    def _extract_json_from_response(self, response_text: str) -> Dict:
        """从LLM响应中提取JSON（支持多种格式）"""
        import re

        print(f"尝试解析异步LLM响应: {response_text[:200]}...")

        # 方法1: 提取JSON代码块
        json_match = re.search(r'```json\s*\n(.*?)\n\s*```', response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1).strip()
            print("找到JSON代码块")
        else:
            # 方法2: 提取大括号内容（非贪婪匹配，平衡括号）
            json_str = self._extract_balanced_json(response_text)
            if json_str:
                print("找到JSON对象")
            else:
                # 方法3: 整个响应就是JSON（非思考模型常见）
                json_str = response_text.strip()
                if not (json_str.startswith('{') and json_str.endswith('}')):
                    raise ValueError("响应中未找到有效JSON格式")
                print("整个响应作为JSON")

        try:
            result = json.loads(json_str)
            print(f"JSON解析成功: {len(str(result))}字符")
            return result
        except json.JSONDecodeError as e:
            print(f"JSON解析失败: {e}")
            print(f"尝试解析的内容: {json_str[:500]}...")

            # 尝试多种修复策略
            fixed_json = self._fix_json_string(json_str, e)
            if fixed_json:
                try:
                    result = json.loads(fixed_json)
                    print("JSON修复后解析成功")
                    return result
                except json.JSONDecodeError as fix_e:
                    print(f"JSON修复失败: {fix_e}")

            raise ValueError(f"JSON格式错误: {e}")

    def _extract_balanced_json(self, text: str) -> str:
        """提取平衡的JSON对象（正确处理嵌套）"""
        start_pos = text.find('{')
        if start_pos == -1:
            return ""

        brace_count = 0
        in_string = False
        escape_next = False

        for i in range(start_pos, len(text)):
            char = text[i]

            if escape_next:
                escape_next = False
                continue

            if char == '\\':
                escape_next = True
                continue

            if char == '"' and not escape_next:
                in_string = not in_string
                continue

            if not in_string:
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        return text[start_pos:i+1]

        return ""

    def _clean_json_string(self, json_str: str) -> str:
        """清理和修复JSON字符串"""
        # 移除可能的前后缀
        json_str = json_str.strip()

        # 移除可能的markdown标记
        if json_str.startswith('```') and json_str.endswith('```'):
            lines = json_str.split('\n')
            if len(lines) > 2:
                json_str = '\n'.join(lines[1:-1])

        # 移除多余的反斜杠转义
        json_str = json_str.replace('\\"', '"')

        return json_str.strip()

    def _fix_json_string(self, json_str: str, error: json.JSONDecodeError) -> str:
        """根据错误类型智能修复JSON字符串"""
        error_msg = str(error)

        # 修复1: Extra data错误 - 截断多余内容
        if "Extra data" in error_msg:
            # 提取错误位置
            import re
            char_match = re.search(r'char (\d+)', error_msg)
            if char_match:
                error_pos = int(char_match.group(1))
                print(f"检测到Extra data错误，在位置{error_pos}截断")
                json_str = json_str[:error_pos]

                # 确保JSON完整结束（找到最后一个完整的}）
                brace_count = 0
                last_valid_pos = -1
                for i, char in enumerate(json_str):
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            last_valid_pos = i + 1

                if last_valid_pos > 0:
                    json_str = json_str[:last_valid_pos]
                    print(f"截断到位置{last_valid_pos}，确保JSON完整")

        # 修复2: 未闭合的引号或括号
        elif "Unterminated string" in error_msg or "Expecting" in error_msg:
            # 尝试在合适的位置添加缺失的闭合符号
            json_str = self._fix_unterminated_json(json_str)

        # 修复3: 移除常见的非JSON内容
        json_str = self._remove_non_json_content(json_str)

        return json_str.strip()

    def _fix_unterminated_json(self, json_str: str) -> str:
        """修复未闭合的JSON"""
        # 统计括号和引号
        open_braces = json_str.count('{')
        close_braces = json_str.count('}')
        open_quotes = json_str.count('"')

        # 添加缺失的闭合括号
        if open_braces > close_braces:
            missing_braces = open_braces - close_braces
            json_str += '}' * missing_braces
            print(f"添加了{missing_braces}个闭合括号")

        # 如果引号数量为奇数，移除最后一个不完整的字符串
        if open_quotes % 2 != 0:
            last_quote_pos = json_str.rfind('"')
            if last_quote_pos > 0:
                json_str = json_str[:last_quote_pos]
                print("移除了不完整的字符串")

        return json_str

    def _remove_non_json_content(self, json_str: str) -> str:
        """移除非JSON内容"""
        # 移除常见的LLM输出模式
        patterns_to_remove = [
            r'```json\s*',
            r'```\s*$',
            r'^[^{]*',  # 开头非{的内容
            r'[^}]*$'   # 结尾非}的内容（如果没有以}结束）
        ]

        import re
        for pattern in patterns_to_remove:
            json_str = re.sub(pattern, '', json_str, flags=re.MULTILINE | re.DOTALL)

        # 确保以{开头和}结尾
        json_str = json_str.strip()
        if json_str and not json_str.startswith('{'):
            start_pos = json_str.find('{')
            if start_pos >= 0:
                json_str = json_str[start_pos:]

        if json_str and not json_str.endswith('}'):
            end_pos = json_str.rfind('}')
            if end_pos >= 0:
                json_str = json_str[:end_pos + 1]

        return json_str

    def _validate_and_clean_result(self, result: Dict) -> Dict:
        """验证和清理解析结果"""
        # 确保必需字段存在
        default_structure = {
            "color_preferences": [],
            "brand_preferences": {},
            "style_requirements": [],
            "special_features": {},
            "negations": {},
            "priorities": [],
            "conditions": [],
            "form_factor_preferences": {},
            "confidence_score": 0.0,
            "raw_analysis": ""
        }

        # 合并结果，保证必需字段存在
        for key in default_structure:
            if key not in result:
                result[key] = default_structure[key]

        # 数据类型验证
        if not isinstance(result["confidence_score"], (int, float)):
            result["confidence_score"] = 0.5

        # 确保置信度在合理范围内
        result["confidence_score"] = max(0.0, min(1.0, result["confidence_score"]))

        # 清理空值
        result = {k: v for k, v in result.items() if v or k in ["confidence_score", "raw_analysis"]}

        return result

    def _fallback_result(self) -> Dict:
        """失败时的fallback结果"""
        return {
            "color_preferences": [],
            "brand_preferences": {},
            "style_requirements": [],
            "special_features": {},
            "negations": {},
            "priorities": [],
            "conditions": [],
            "form_factor_preferences": {},
            "confidence_score": 0.0,
            "raw_analysis": "解析失败，使用默认值",
            "parsing_failed": True
        }

    def _monitor_performance(self, analysis_time: float, confidence: float):
        """性能监控"""
        if analysis_time > 2.0:  # 超过2秒告警（异步应该更快）
            print(f"异步LLM个性化分析耗时过长: {analysis_time:.2f}s")
        if confidence < 0.6:  # 置信度过低告警
            print(f"解析置信度较低: {confidence:.2f}")

        print(f"异步个性化分析完成 - 耗时: {analysis_time:.2f}s, 置信度: {confidence:.2f}")
