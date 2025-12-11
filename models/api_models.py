# -*- coding: utf-8 -*-
"""
API模型定义
基于state.py中的GraphState结构，定义FastAPI的请求和响应模型
保持与现有状态管理完全兼容
"""
try:
    # 尝试使用pydantic v2语法
    from pydantic import BaseModel, Field
    PYDANTIC_V2 = True
except ImportError:
    try:
        # 回退到pydantic v1语法
        from pydantic import BaseModel, Field
        PYDANTIC_V2 = False
    except ImportError:
        raise ImportError("无法导入pydantic库，请安装: pip install pydantic")
from typing import List, Dict, Optional, Any
from datetime import datetime

class PersonalizationData(BaseModel):
    """个性化数据模型"""
    color_preferences: Optional[List[str]] = Field(None, description="颜色偏好")
    brand_preferences: Optional[Dict[str, List[str]]] = Field(None, description="品牌偏好")
    style_requirements: Optional[List[str]] = Field(None, description="风格要求")
    form_factor_preferences: Optional[Dict[str, str]] = Field(None, description='form factor preferences {case: ITX, motherboard: ITX}')
    special_features: Optional[Dict[str, Any]] = Field(None, description="特殊功能要求")
    aesthetic_priority: Optional[str] = Field(None, description="美观优先级")

class ConfigRequest(BaseModel):
    """配置生成请求模型"""
    budget: int = Field(..., description="用户预算", ge=1000, le=100000)
    purpose: str = Field(..., description="用途类型: gaming, production, general, server")
    preferences: Optional[List[str]] = Field(default=[], description="用户偏好列表")
    required_components: Optional[List[str]] = Field(default=[], description="必需组件列表")
    detailed_use_case: Optional[str] = Field(None, description="详细使用场景")
    personalization: Optional[PersonalizationData] = Field(None, description="个性化需求")
    user_info: Optional[Dict[str, Any]] = Field(default={}, description="用户信息")

class ComponentInfo(BaseModel):
    """组件信息模型"""
    name: str = Field(..., description="组件名称")
    brand: Optional[str] = Field(None, description="品牌")
    series: Optional[str] = Field(None, description="系列")
    model: Optional[str] = Field(None, description="型号")
    price: float = Field(..., description="价格")
    purchase_url: Optional[str] = Field(None, description="购买链接")
    specifications: Optional[Dict[str, Any]] = Field(default={}, description="规格参数")

class BudgetInfo(BaseModel):
    """预算信息模型"""
    total_budget: float = Field(..., description="总预算")
    current_spent: float = Field(..., description="已花费金额")
    remaining_budget: float = Field(..., description="剩余预算")
    component_budgets: Optional[Dict[str, float]] = Field(default={}, description="各组件预算分配")

class ConfigResponse(BaseModel):
    """配置生成响应模型"""
    success: bool = Field(True, description="是否成功")
    timestamp: datetime = Field(default_factory=datetime.now, description="响应时间")
    locked_components: Dict[str, ComponentInfo] = Field(..., description="锁定的组件配置")
    budget_info: BudgetInfo = Field(..., description="预算信息")
    final_explanation: Optional[str] = Field(None, description="AI专家解释")
    generation_metadata: Optional[Dict[str, Any]] = Field(default={}, description="生成元数据")
    error_logs: Optional[List[str]] = Field(default=[], description="错误日志")

class HealthResponse(BaseModel):
    """健康检查响应模型"""
    status: str = Field(..., description="服务状态")
    timestamp: datetime = Field(default_factory=datetime.now, description="检查时间")
    database_connected: bool = Field(..., description="数据库连接状态")
    cache_connected: bool = Field(..., description="缓存连接状态")
    version: str = Field("1.0.0", description="API版本")

class ErrorResponse(BaseModel):
    """错误响应模型"""
    success: bool = Field(False, description="操作是否成功")
    error_type: str = Field(..., description="错误类型")
    error_message: str = Field(..., description="错误信息")
    timestamp: datetime = Field(default_factory=datetime.now, description="错误时间")
    trace_id: Optional[str] = Field(None, description="追踪ID")

class StreamResponse(BaseModel):
    """流式响应模型"""
    type: str = Field(..., description="消息类型: progress, result, error")
    content: Any = Field(..., description="消息内容")
    timestamp: datetime = Field(default_factory=datetime.now, description="消息时间")
    progress_percentage: Optional[float] = Field(None, description="进度百分比")
