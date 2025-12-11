from typing import List, Dict, TypedDict, Optional
from typing_extensions import Annotated
from langchain_core.messages import BaseMessage
import operator

class GraphState(TypedDict):
    """
    定义了整个图在运行过程中需要跟踪的所有状态。
    """
    user_request: str
    component_plan: List[str]
    locked_components: Dict
    current_step_index: int
    error_logs: Annotated[List[str], operator.add]
    remaining_budget: float
    next_step: str  # 用于控制图的流程："continue" 或 "finish"
    
    # 结构化输入字段
    budget: Optional[int]  # LLM分类的预算
    purpose: Optional[str]  # LLM分类的用途 (gaming, production, general, server)
    preferences: Optional[List[str]]  # LLM提取的偏好
    required_components: Optional[List[str]] # 用户指定的必需组件列表
    detailed_use_case: Optional[str]  # 用户未经概括的核心具体用途
    
    # 新增预算相关字段
    total_budget: float  # 总预算
    component_budgets: Dict  # 各组件的预算分配
    current_spent: float  # 当前已花费金额
    budget_mode: str  # 预算模式：normal, economy, strict_economy
    retry_attempts: int  # 当前组件查询重试次数
    compatibility_failure_count: int  # 兼容性失败次数，用于触发回溯
    
    # 回溯与启发式重规划相关状态
    candidate_lists: Dict  # 存储每个组件的候选列表 {'cpu': [...], 'gpu': [...]}
    is_backtracking: bool  # 是否正在进行回溯重规划
    backtrack_excluded: Dict  # 回溯时排除的选项 {'cpu': [failed_option1, ...]}
    backtrack_depth: int  # 回溯深度，防止无限回溯
    crisis_mode: bool # 危机模式标志，在回溯后激活，确保决策更谨慎
    
    # 新增：用于处理低预算下放弃显卡的逻辑
    gpu_dropped: bool  # 标记是否已经放弃了独立显卡
    final_explanation: str # 存储最终需要向用户解释的话术
    
    # 新增：预算营救机制相关字段
    skipped_components: Optional[List[Dict]]  # 记录被跳过的组件及原因
    budget_adjustments: Optional[List[Dict]]  # 记录预算调整历史

    # 新增：带约束的战略重规划相关字段
    replan_constraints: Optional[Dict]  # 存储重规划约束信息
    
    # 新增：AI平台感知相关字段
    ai_platform_recommendation: Optional[str]  # AI策略师推荐的平台类型 (DDR4/DDR5)

    # 新增：累积约束状态字段，解决死循环问题
    cumulative_replan_constraints: Optional[Dict]  # 累积的重规划约束 {'storage': 239, 'psu': 329, ...}
    replan_trigger_count: Optional[int]  # 重规划触发次数，防止无限重规划
    failed_components_log: Optional[List[Dict]]  # 失败组件的详细日志

    # 新增：组件累积失败计数器，确保状态持久化
    cpu_total_failures: Optional[int]  # CPU累积失败次数
    motherboard_total_failures: Optional[int]  # 主板累积失败次数
    gpu_total_failures: Optional[int]  # GPU累积失败次数
    ram_total_failures: Optional[int]  # 内存累积失败次数
    storage_total_failures: Optional[int]  # 存储累积失败次数
    psu_total_failures: Optional[int]  # 电源累积失败次数
    cooler_total_failures: Optional[int]  # 散热器累积失败次数
    case_total_failures: Optional[int]  # 机箱累积失败次数
    
    # 新增：全局步数计数器
    global_step_count: Optional[int]  # 全局步数计数，用于deadlock保护

    # 使用Annotated类型处理消息累积，这是LangGraph checkpointing所必需的
    messages: Annotated[List[BaseMessage], operator.add]
    
    # 🔥 新增：个性化数据字段（来自前端分析）
    personalization_data: Optional[Dict]  # 新增：前端分析的个性化需求
    
    # 原有个性化需求字段（向后兼容）
    personalization_requirements: Optional[Dict]  # 个性化需求数据
    color_preferences: Optional[List[str]]       # 颜色偏好 ['白色', '黑色']
    brand_preferences: Optional[Dict]           # 品牌偏好 {'gpu': ['NVIDIA'], 'cpu': ['Intel']}
    style_requirements: Optional[List[str]]     # 风格要求 ['简约', 'RGB', 'LCD屏幕']
    special_features: Optional[Dict]            # 特殊功能 {'wifi': True, 'modularity': 'Full'}
    aesthetic_priority: Optional[str]           # 美观优先级 'high', 'medium', 'low'
    
    # 新增：约束管理字段
    personalization_filters: Optional[Dict]     # 生成的个性化过滤器
    constraint_violations: Optional[List[Dict]] # 约束违规信息