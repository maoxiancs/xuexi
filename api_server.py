# -*- coding: utf-8 -*-
"""
FastAPI服务器入口
基于现有graph.py的app对象，提供RESTful API接口替代命令行调用
复用所有现有的核心逻辑，确保与现有状态管理完全兼容
"""

import os
import sys
import asyncio
import json
import uuid
import concurrent.futures
from datetime import datetime
from typing import Dict, Any, Optional
from logger_config import (log_langgraph_step, log_session_end, get_project_logger,
                                     set_log_context, reset_log_context, attach_session_file_handler, detach_session_file_handler)

# 强制设置Python环境编码为UTF-8
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 注释掉Windows控制台编码处理，避免与启动脚本冲突
# import sys
# if sys.platform.startswith('win'):
#     try:
#         # 尝试设置控制台编码为UTF-8
#         import codecs
#         sys.stdout = codecs.getwriter('utf-8')(sys.stdout.detach())
#         sys.stderr = codecs.getwriter('utf-8')(sys.stderr.detach())
#     except:
#         # 如果失败，则不使用Unicode符号
#         pass

# 加载环境变量（使用相对路径）
from pathlib import Path
try:
    from dotenv import load_dotenv
    env_file = Path(__file__).parent / '.env'
    if env_file.exists():
        load_dotenv(env_file)
        print(f"[OK] 已加载环境文件: {env_file}")
    else:
        print(f"[WARN] 未找到.env文件: {env_file}")
except ImportError:
    print("[WARN] python-dotenv未安装，跳过.env文件加载")
except Exception as e:
    print(f"[WARN] 加载.env文件失败: {e}")

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
import uvicorn
from async_neo4j_manager import async_execute_query

# 导入API模型
from models.api_models import (
    ConfigRequest, ConfigResponse, HealthResponse, 
    ErrorResponse, StreamResponse, ComponentInfo, BudgetInfo
)

# 导入异步版本的核心逻辑
try:
    # 使用异步版本 - 完全异步化的AI装机系统
    from async_graph import async_app as langgraph_app
    from async_main import format_final_configuration  # 使用异步版本的格式化函数
    from langchain_core.messages import HumanMessage
    from state import GraphState
    print("✅ 已加载异步版本的LangGraph应用")
except ImportError as e:
    print(f"❌ 导入异步版本失败: {e}")
    print("⚠️ 异步版本不可用，系统将无法启动")
    sys.exit(1)

# ================================
# FastAPI 生命周期管理（使用 lifespan）
# ================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 生命周期管理器
    - 启动时初始化异步资源
    - 关闭时清理异步资源
    """
    # ============ 启动阶段 ============
    print("=" * 60)
    print("🚀 启动 FastAPI 应用 - 初始化异步资源...")
    print("=" * 60)

    try:
        # 1. 初始化 Neo4j 管理器（触发连接池创建和健康检查）
        from async_neo4j_manager import get_async_neo4j_manager
        print("📊 初始化 Neo4j 异步管理器...")
        neo4j_manager = await get_async_neo4j_manager()
        print(f"✅ Neo4j 管理器初始化完成")

        # 打印 Neo4j 健康状态
        health = await neo4j_manager.health_check()
        print(f"   状态: {health.get('status', 'unknown')}")
        print(f"   连接测试: {'通过' if health.get('connection_test') else '失败'}")

        pool_stats = health.get('pool_stats', {})
        if pool_stats:
            print(f"   连接池: {pool_stats.get('active_connections', 0)} 活跃 / {pool_stats.get('pool_size', 0)} 总数")

    except Exception as neo4j_error:
        print(f"❌ Neo4j 初始化失败: {neo4j_error}")
        print("⚠️ 系统将在没有数据库连接的情况下启动（降级模式）")

    try:
        # 2. 初始化异步缓存管理器（可选）
        print("💾 检查异步缓存系统...")
        try:
            from async_cache_manager import async_cache_health_check
            cache_health = await async_cache_health_check()
            if cache_health:
                print("✅ 异步缓存系统健康")
            else:
                print("⚠️ 异步缓存系统不可用")
        except ImportError:
            print("ℹ️ 异步缓存模块未找到，跳过缓存初始化")
        except Exception as cache_error:
            print(f"⚠️ 缓存健康检查失败: {cache_error}")

    except Exception as cache_init_error:
        print(f"⚠️ 缓存初始化异常: {cache_init_error}")

    print("=" * 60)
    print("✅ FastAPI 应用启动完成")
    print("=" * 60)

    # 让出控制权，应用运行
    yield

    # ============ 关闭阶段 ============
    print("=" * 60)
    print("🛑 关闭 FastAPI 应用 - 清理异步资源...")
    print("=" * 60)

    try:
        # 1. 关闭全局 Neo4j 管理器
        from async_neo4j_manager import shutdown_global_neo4j_manager
        print("📊 关闭 Neo4j 异步管理器...")
        await shutdown_global_neo4j_manager()
        print("✅ Neo4j 管理器已关闭")
    except Exception as neo4j_error:
        print(f"⚠️ Neo4j 关闭失败: {neo4j_error}")

    try:
        # 2. 关闭异步缓存管理器
        print("💾 关闭异步缓存系统...")
        try:
            from async_cache_manager import close_async_cache
            await close_async_cache()
            print("✅ 异步缓存系统已关闭")
        except ImportError:
            print("ℹ️ 异步缓存模块未找到，跳过缓存关闭")
        except Exception as cache_error:
            print(f"⚠️ 缓存关闭失败: {cache_error}")

    except Exception as cache_shutdown_error:
        print(f"⚠️ 缓存关闭异常: {cache_shutdown_error}")

    try:
        # 3. 关闭异步日志系统（关键：确保所有日志刷盘）
        print("📝 关闭异步日志系统...")
        from logger_config import shutdown_logging_system
        shutdown_logging_system()  # 同步调用，会阻塞直到日志队列清空
        print("✅ 异步日志系统已关闭，所有日志已刷盘")
    except Exception as log_error:
        print(f"⚠️ 日志系统关闭失败: {log_error}")

    print("=" * 60)
    print("✅ FastAPI 应用已安全关闭")
    print("=" * 60)

# 创建FastAPI应用（使用 lifespan）
app = FastAPI(
    title="AI装机系统 API",
    description="基于LangGraph的智能电脑配置生成API服务",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan  # 🔥 使用 lifespan 替代 on_event
)

# 配置CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://localhost:3000", "*"],  # 允许前端访问
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 添加受信任主机中间件
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "*"]
)

# 全局异常处理器
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理"""
    trace_id = str(uuid.uuid4())
    error_msg = f"内部服务器错误: {str(exc)}"

    print(f"[{trace_id}] 未处理的异常: {error_msg}")

    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error_type="InternalServerError",
            error_message=error_msg,
            trace_id=trace_id
        ).dict()
    )

@app.get("/", response_model=dict)
async def root():
    """根路径健康检查"""
    return {
        "service": "AI装机系统 API",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.now().isoformat()
    }

# 移除重复的简单健康检查，保留下面的增强版

def convert_request_to_state(request: ConfigRequest, trace_id: str) -> Dict[str, Any]:
    """将API请求转换为LangGraph状态格式"""
    # 构建用户请求字符串（复用现有逻辑）
    user_request = f"{request.budget}元{request.purpose}电脑"
    if request.detailed_use_case:
        user_request += f" - {request.detailed_use_case}"
    
    # 安全处理个性化数据
    try:
        personalization_data = request.personalization.dict() if request.personalization else {}
    except Exception as e:
        print(f"[{trace_id}] 个性化数据转换失败: {e}")
        personalization_data = {}
    
    # 构建完整的初始状态，包含所有GraphState字段
    initial_state = {
        # 基础字段
        "user_request": user_request,
        "budget": request.budget,
        "purpose": request.purpose,
        "preferences": request.preferences or [],
        "required_components": request.required_components or [],
        "detailed_use_case": request.detailed_use_case or "",
        "messages": [HumanMessage(content=user_request)],
        
        # 预算相关字段
        "total_budget": float(request.budget),
        "current_spent": 0.0,
        "remaining_budget": float(request.budget),
        "component_budgets": {},
        "budget_mode": "normal",
        
        # 核心状态字段
        "locked_components": {},
        "component_plan": [],
        "current_step_index": 0,
        "error_logs": [],
        "next_step": "continue",
        "retry_attempts": 0,
        "compatibility_failure_count": 0,
        
        # 回溯相关字段
        "candidate_lists": {},
        "is_backtracking": False,
        "backtrack_excluded": {},
        "backtrack_depth": 0,
        "crisis_mode": False,
        
        # GPU相关字段
        "gpu_dropped": False,
        "final_explanation": "",
        
        # 预算营救机制
        "skipped_components": [],
        "budget_adjustments": [],
        
        # 重规划相关字段
        "replan_constraints": {},
        "ai_platform_recommendation": None,
        "cumulative_replan_constraints": {},
        "replan_trigger_count": 0,
        "failed_components_log": [],
        
        # 组件失败计数器
        "cpu_total_failures": 0,
        "motherboard_total_failures": 0,
        "gpu_total_failures": 0,
        "ram_total_failures": 0,
        "storage_total_failures": 0,
        "psu_total_failures": 0,
        "cooler_total_failures": 0,
        "case_total_failures": 0,
        
        # 全局计数器
        "global_step_count": 0,
        
        # 个性化数据
        "personalization_data": personalization_data,
        "personalization_requirements": {},
        "color_preferences": [],
        "brand_preferences": {},
        "style_requirements": [],
        "special_features": {},
        "aesthetic_priority": None,
        "personalization_filters": {},
        "constraint_violations": []
    }
    
    # 确保返回的是完整的状态字典
    print(f"[{trace_id}] 构建的初始状态包含 {len(initial_state)} 个字段")
    return initial_state

def convert_state_to_response(final_state: Dict[str, Any], trace_id: str) -> ConfigResponse:
    """将LangGraph状态转换为API响应格式 - 增强鲁棒性版本"""
    try:
        print(f"[{trace_id}] 开始状态转换，处理 {len(final_state)} 个状态字段")
        
        # 安全获取数值的辅助函数
        def safe_float(value, default=0.0):
            try:
                return float(value) if value is not None else default
            except (ValueError, TypeError):
                print(f"[{trace_id}] 数值转换警告: {value} -> {default}")
                return default
        
        def safe_str(value, default=""):
            try:
                return str(value) if value is not None else default
            except (ValueError, TypeError):
                return default
        
        # 转换组件信息 - 增强异常处理
        components = {}
        locked_components = final_state.get("locked_components", {})
        print(f"[{trace_id}] 处理 {len(locked_components)} 个锁定组件")
        
        for comp_type, comp_data in locked_components.items():
            if comp_data and isinstance(comp_data, dict):
                try:
                    components[comp_type] = ComponentInfo(
                        name=safe_str(comp_data.get("name", "") or comp_data.get("model", "")),
                        brand=safe_str(comp_data.get("brand", "")),
                        series=safe_str(comp_data.get("series", "")),
                        model=safe_str(comp_data.get("model", "")),
                        price=safe_float(comp_data.get("price")),
                        purchase_url=safe_str(comp_data.get("purchase_url", "")),
                        specifications=comp_data if isinstance(comp_data, dict) else {}
                    )
                except Exception as comp_error:
                    print(f"[{trace_id}] 组件转换错误 {comp_type}: {comp_error}")
                    # 创建默认组件信息
                    components[comp_type] = ComponentInfo(
                        name=f"未知{comp_type}",
                        brand="",
                        series="",
                        model="",
                        price=0.0,
                        purchase_url="",
                        specifications={}
                    )
        
        # 构建预算信息 - 增强数据清理和验证
        raw_component_budgets = final_state.get("component_budgets", {})
        
        # 清理和转换component_budgets数据
        cleaned_component_budgets = {}
        for comp_type, budget_data in raw_component_budgets.items():
            if isinstance(budget_data, dict):
                # 如果是字典格式（包含min, ideal, max），取ideal值
                cleaned_component_budgets[comp_type] = float(budget_data.get("ideal", 0.0))
            elif isinstance(budget_data, (int, float)):
                # 如果已经是数字，直接转换
                cleaned_component_budgets[comp_type] = float(budget_data)
            else:
                # 其他类型，设为0.0
                print(f"[{trace_id}] 警告: {comp_type}的预算数据类型无效: {type(budget_data)}, 设为0.0")
                cleaned_component_budgets[comp_type] = 0.0
        
        # 安全地获取和转换数值类型
        def safe_float(value, default=0.0):
            try:
                return float(value) if value is not None else default
            except (ValueError, TypeError):
                return default
        
        budget_info = BudgetInfo(
            total_budget=safe_float(final_state.get("total_budget")),
            current_spent=safe_float(final_state.get("current_spent")),
            remaining_budget=safe_float(final_state.get("remaining_budget")),
            component_budgets=cleaned_component_budgets
        )
        
        return ConfigResponse(
            locked_components=components,
            budget_info=budget_info,
            final_explanation=final_state.get("final_explanation", ""),
            error_logs=final_state.get("error_logs", []),
            generation_metadata={
                "trace_id": trace_id,
                "generation_time": datetime.now().isoformat(),
                "total_steps": final_state.get("global_step_count", 0)
            }
        )
        
    except Exception as e:
        print(f"[{trace_id}] 状态转换异常: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"状态转换失败: {str(e)}"
        )

@app.post("/generate-config", response_model=ConfigResponse)
async def generate_configuration(request: ConfigRequest, background_tasks: BackgroundTasks):
    """
    生成电脑配置
    复用现有的LangGraph逻辑，提供RESTful API接口
    使用新的协程安全日志系统
    """
    trace_id = str(uuid.uuid4())
    session_id = trace_id[:8]  # 使用trace_id前8位作为session_id

    # 🔥 使用新的协程安全日志系统替代废弃的setup_project_logging
    user_request_text = f"{request.budget}元的{request.purpose}电脑"
    log_context_tokens = set_log_context(session_id=session_id, trace_id=trace_id)
    file_handler = attach_session_file_handler(session_id, user_request_text)
    logger = get_project_logger("APIServer")
    
    logger.info(f"API请求开始 - TraceID: {trace_id}")
    logger.info(f"用户需求: {user_request_text}")
    logger.info(f"请求参数: budget={request.budget}, purpose={request.purpose}")
    
    print(f"[{trace_id}] 开始配置生成: {request.budget}元 {request.purpose}电脑")
    
    try:
        # 将API请求转换为LangGraph状态
        initial_state = convert_request_to_state(request, trace_id)
        
        # 🔥 性能优化：异步调用LangGraph应用，减轻服务器负担
        print(f"[{trace_id}] 异步调用LangGraph应用...")
        
        # 直接使用异步调用，无需线程池
        logger.info("开始执行LangGraph流程")

        # 直接调用异步图应用 - 提高递归限制适应复杂回溯流程
        config = {"recursion_limit": 100}
        final_state = await langgraph_app.ainvoke(initial_state, config=config)
        
        logger.info(f"LangGraph流程执行完成 - TraceID: {trace_id}")
        print(f"[{trace_id}] LangGraph执行完成")
        
        # 检查是否生成了有效配置
        if not final_state.get("locked_components"):
            raise HTTPException(
                status_code=400,
                detail="未能生成有效的电脑配置，请检查预算和需求是否合理"
            )
        
        # 转换为API响应格式
        response = convert_state_to_response(final_state, trace_id)
        
        logger.info(f"配置生成成功 - TraceID: {trace_id}")
        log_session_end(final_state)
        
        print(f"[{trace_id}] 配置生成成功")
        return response
        
    except HTTPException:
        # 重新抛出HTTP异常
        logger.warning(f"HTTP异常 - TraceID: {trace_id}")
        raise
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        logger.error(f"配置生成异常 - TraceID: {trace_id}: {str(e)}", exc_info=True)
        print(f"[{trace_id}] 配置生成异常: {str(e)}")
        print(f"[{trace_id}] 详细堆栈跟踪:\n{error_details}")
        
        # 检查是否是特定类型的错误
        if "Neo4j" in str(e) or "数据库" in str(e):
            detail = f"数据库连接失败，系统无法提供真实硬件数据: {str(e)}"
            # 数据库失败是严重错误，返回503服务不可用
            raise HTTPException(
                status_code=503,
                detail=detail
            )
        elif "模拟" in str(e) or "mock" in str(e).lower():
            detail = f"检测到模拟数据访问，系统已禁用模拟模式: {str(e)}"
            raise HTTPException(
                status_code=503,
                detail=detail
            )
        elif "ImportError" in str(e) and ("Neo4j" in str(e) or "异步驱动" in str(e)):
            detail = f"数据库驱动未正确安装: {str(e)}"
            raise HTTPException(
                status_code=503,
                detail=detail
            )
        elif "ImportError" in str(e) and "psutil" in str(e):
            detail = f"系统监控模块缺失，已降级为基础模式继续运行: {str(e)}"
            print(f"[{trace_id}] psutil模块缺失，系统将在无监控模式下运行")
            # psutil 缺失不是致命错误，记录但不抛异常，让系统继续运行
        elif "ImportError" in str(e):
            detail = f"系统模块导入失败: {str(e)}"
            raise HTTPException(
                status_code=503,
                detail=detail
            )
        elif "personalization" in str(e).lower():
            detail = f"个性化数据处理失败: {str(e)}"
        elif "Budget" in str(e) or "budget" in str(e):
            detail = f"预算数据处理失败: {str(e)}"
        else:
            detail = f"配置生成失败: {str(e)}"
            
        raise HTTPException(
            status_code=500,
            detail=detail
        )
    finally:
        # 🔥 关键：确保每个请求都正确清理日志上下文和handler
        try:
            detach_session_file_handler(file_handler)
        except Exception as cleanup_error:
            print(f"[{trace_id}] 清理文件handler失败: {cleanup_error}")

        try:
            reset_log_context(log_context_tokens)
        except Exception as context_error:
            print(f"[{trace_id}] 重置日志上下文失败: {context_error}")

@app.post("/generate-config-stream")
async def generate_configuration_stream(request: ConfigRequest):
    """
    🔥 流式配置生成 - SSE实时日志传输
    提供LangGraph节点执行的实时进度更新
    使用新的协程安全日志系统
    """
    trace_id = str(uuid.uuid4())[:8]
    session_id = trace_id  # 流式请求使用相同的trace_id作为session_id

    # 🔥 为流式请求设置日志上下文和文件handler
    user_request_text = f"{request.budget}元的{request.purpose}电脑"
    log_context_tokens = set_log_context(session_id=session_id, trace_id=trace_id)
    file_handler = attach_session_file_handler(session_id, user_request_text)

    print(f"[{trace_id}] 开始流式配置生成: {request.budget}元 {request.purpose}电脑")
    
    async def event_generator():
        try:
            # 发送开始事件
            yield f"data: {json.dumps({'type': 'started', 'content': '开始LangGraph流式配置生成', 'trace_id': trace_id})}\n\n"
            
            # 将API请求转换为LangGraph状态（复用现有逻辑）
            initial_state = convert_request_to_state(request, trace_id)
            
            # 发送状态构建完成事件
            yield f"data: {json.dumps({'type': 'progress', 'content': '初始状态构建完成', 'metadata': {'budget': request.budget, 'purpose': request.purpose}})}\n\n"
            
            # 🔥 关键：使用自定义的流式执行函数
            async for event in execute_langgraph_with_streaming(langgraph_app, initial_state, trace_id):
                event_data = json.dumps(event)
                yield f"data: {event_data}\n\n"
            
            # 发送完成事件
            yield f"data: {json.dumps({'type': 'completed', 'content': 'LangGraph流式执行完成', 'trace_id': trace_id})}\n\n"
            yield f"data: [DONE]\n\n"
            
        except ImportError as import_error:
            print(f"[{trace_id}] 模块导入失败: {str(import_error)}")
            error_event = {
                'type': 'error',
                'content': f'系统模块导入失败: {str(import_error)}',
                'error_type': 'ImportError',
                'suggestion': '请检查系统依赖项安装状态',
                'trace_id': trace_id
            }
            yield f"data: {json.dumps(error_event)}\n\n"
        except Exception as e:
            print(f"[{trace_id}] 流式生成出错: {str(e)}")
            import traceback
            error_traceback = traceback.format_exc()
            print(f"[{trace_id}] 详细错误堆栈:\n{error_traceback}")
            
            error_event = {
                'type': 'error',
                'content': f'配置生成失败: {str(e)}',
                'error_type': type(e).__name__,
                'error_detail': str(e),
                'suggestion': '请检查输入参数或重试请求',
                'trace_id': trace_id,
                'debug_info': error_traceback if os.environ.get('DEBUG') == 'true' else None
            }
            yield f"data: {json.dumps(error_event)}\n\n"
        finally:
            # 🔥 关键：流式请求结束时也要清理日志上下文
            try:
                detach_session_file_handler(file_handler)
                reset_log_context(log_context_tokens)
            except Exception as cleanup_error:
                print(f"[{trace_id}] 流式请求清理失败: {cleanup_error}")
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用nginx缓冲
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "*"
        }
    )

# 🔥 新增：流式执行LangGraph并发送实时事件
async def execute_langgraph_with_streaming(app, initial_state, trace_id):
    """
    流式执行LangGraph并实时发送节点执行事件
    🔥 性能优化版本：支持异步处理，减轻服务器负担
    
    Args:
        app: LangGraph应用实例
        initial_state: 初始状态字典
        trace_id: 跟踪ID
    
    Yields:
        dict: SSE事件字典
    """
    import time
    # psutil 是可选依赖，系统监控功能
    try:
        import psutil
        PSUTIL_AVAILABLE = True
    except ImportError:
        PSUTIL_AVAILABLE = False
    
    start_time = time.time()
    try:
        print(f"[{trace_id}] 开始异步流式执行LangGraph...")
        
        # 🔥 性能监控：发送系统状态信息（可选功能，纯异步）
        if PSUTIL_AVAILABLE:
            try:
                # 🔥 关键优化：所有 psutil 调用使用 to_thread 避免阻塞事件循环
                cpu_percent = await asyncio.to_thread(psutil.cpu_percent, interval=0.1)
                # 🔥 修复：virtual_memory() 也可能阻塞（系统调用），使用 to_thread
                memory_info = await asyncio.to_thread(psutil.virtual_memory)
                memory_percent = memory_info.percent
                yield {
                    'type': 'system_info',
                    'content': f'系统状态 - CPU: {cpu_percent:.1f}%, 内存: {memory_percent:.1f}%',
                    'metadata': {
                        'cpu_percent': cpu_percent,
                        'memory_percent': memory_percent,
                        'trace_id': trace_id
                    }
                }
            except Exception as e:
                print(f"[{trace_id}] 系统监控获取失败: {e}")
        else:
            print(f"[{trace_id}] psutil未安装，跳过系统监控")
        
        # 发送开始执行事件
        yield {
            'type': 'progress',
            'content': '🚀 异步LangGraph图开始执行',
            'metadata': {'trace_id': trace_id, 'start_time': start_time}
        }
        
        # 🔥 关键：使用LangGraph的stream方法获取中间状态
        final_result = None
        step_count = 0
        
        # 🔥 优化：使用异步DirectGraphExecutor的astream方法，配置递归限制
        config = {"recursion_limit": 100}
        async for output in app.astream(initial_state, config=config):
            step_count += 1
            print(f"[{trace_id}] 异步流式步骤 {step_count}: {list(output.keys())}")
            
            # 处理每个节点的输出
            for node_name, node_data in output.items():
                
                # 处理节点开始事件
                if isinstance(node_data, dict) and node_data.get('node_started'):
                    yield {
                        'type': 'node_start',
                        'node_name': node_name,
                        'content': f'🚀 节点 {node_name} 开始执行',
                        'metadata': {
                            'iteration': node_data.get('iteration', step_count),
                            'trace_id': trace_id
                        }
                    }
                
                # 处理节点完成事件
                elif isinstance(node_data, dict) and node_data.get('node_completed'):
                    state_update = node_data.get('state_update', {})
                    
                    # 发送节点完成事件
                    yield {
                        'type': 'node_complete',
                        'node_name': node_name,
                        'content': f'✅ 节点 {node_name} 执行完成',
                        'metadata': {
                            'iteration': node_data.get('iteration', step_count),
                            'trace_id': trace_id
                        }
                    }
                    
                    # 发送状态更新事件
                    if state_update.get('next_step'):
                        yield {
                            'type': 'progress',
                            'content': f'📋 下一步规划: {state_update["next_step"]}',
                            'metadata': {
                                'next_step': state_update['next_step'],
                                'trace_id': trace_id
                            }
                        }
                    
                    if state_update.get('locked_components'):
                        components = state_update['locked_components']
                        if components:
                            yield {
                                'type': 'progress',
                                'content': f'🔒 已锁定组件: {", ".join(components)}',
                                'metadata': {
                                    'locked_components': components,
                                    'trace_id': trace_id
                                }
                            }
                    
                    if state_update.get('remaining_budget') is not None:
                        budget = state_update['remaining_budget']
                        yield {
                            'type': 'progress',
                            'content': f'💰 剩余预算: ¥{budget:.0f}',
                            'metadata': {
                                'remaining_budget': budget,
                                'trace_id': trace_id
                            }
                        }
                    
                    # 如果有错误日志，发送错误信息
                    if state_update.get('error_logs'):
                        for error in state_update['error_logs']:
                            yield {
                                'type': 'warning',
                                'content': f'⚠️ {error}',
                                'metadata': {'trace_id': trace_id}
                            }
                
                # 处理节点错误事件
                elif isinstance(node_data, dict) and node_data.get('node_error'):
                    yield {
                        'type': 'error',
                        'node_name': node_name,
                        'content': f'❌ 节点 {node_name} 执行失败: {node_data.get("error", "未知错误")}',
                        'metadata': {
                            'iteration': node_data.get('iteration', step_count),
                            'error': node_data.get('error'),
                            'trace_id': trace_id
                        }
                    }
                
                # 处理最终完成事件
                elif node_name == 'final_result' and isinstance(node_data, dict):
                    final_state = node_data.get('final_state', {})
                    final_result = final_state
                    
                    yield {
                        'type': 'completion',
                        'content': f'🎉 配置生成完成，总计 {node_data.get("total_iterations", step_count)} 个步骤',
                        'metadata': {
                            'total_iterations': node_data.get('total_iterations'),
                            'locked_components': list(final_state.get('locked_components', {}).keys()),
                            'remaining_budget': final_state.get('remaining_budget'),
                            'current_spent': final_state.get('current_spent'),
                            'trace_id': trace_id
                        }
                    }
                
                # 保存最终输出作为结果（向后兼容）
                if node_name == 'final_result':
                    final_result = node_data.get('final_state', node_data)
        
        print(f"[{trace_id}] LangGraph执行完成，共 {step_count} 步")
        
        # 处理最终结果
        if final_result:
            # 格式化最终配置（复用现有逻辑）
            try:
                formatted_result = format_final_configuration(final_result)
                
                # 发送最终结果事件
                yield {
                    'type': 'final_result',
                    'content': '配置生成完成',
                    'data': {
                        'success': True,
                        'message': '配置生成成功',
                        'budget_info': {
                            'total_budget': final_result.get('total_budget', 0),
                            'current_spent': final_result.get('current_spent', 0),
                            'remaining_budget': final_result.get('remaining_budget', 0)
                        },
                        'locked_components': final_result.get('locked_components', {}),
                        'final_explanation': final_result.get('final_explanation', ''),
                        'error_logs': final_result.get('error_logs', []),
                        'formatted_output': formatted_result
                    },
                    'metadata': {
                        'steps_executed': step_count,
                        'execution_time': time.time() - start_time,
                        'trace_id': trace_id
                    }
                }
                
                # 🔥 性能统计：发送执行性能报告
                execution_time = time.time() - start_time
                yield {
                    'type': 'performance_report',
                    'content': f'⚡ 执行完成 - 用时 {execution_time:.2f}秒，共 {step_count} 步',
                    'metadata': {
                        'execution_time': execution_time,
                        'steps_executed': step_count,
                        'average_step_time': execution_time / max(step_count, 1),
                        'trace_id': trace_id
                    }
                }
            except Exception as format_error:
                print(f"[{trace_id}] 格式化结果失败: {format_error}")
                
                # 发送原始结果
                yield {
                    'type': 'final_result',
                    'content': '配置生成完成（格式化失败）',
                    'data': {
                        'success': True,
                        'message': '配置生成成功，但格式化失败',
                        'raw_result': final_result,
                        'format_error': str(format_error)
                    },
                    'metadata': {
                        'steps_executed': step_count,
                        'trace_id': trace_id
                    }
                }
        else:
            # 没有结果的情况
            yield {
                'type': 'error',
                'content': 'LangGraph执行完成但没有返回结果',
                'metadata': {
                    'steps_executed': step_count,
                    'trace_id': trace_id
                }
            }
            
    except ImportError as import_error:
        print(f"[{trace_id}] 导入模块失败: {str(import_error)}")
        # 发送模块导入错误事件
        yield {
            'type': 'error',
            'content': f'系统模块导入失败: {str(import_error)}',
            'metadata': {
                'error_type': 'ImportError',
                'error_detail': str(import_error),
                'suggestion': '请检查系统依赖项是否正确安装',
                'trace_id': trace_id
            }
        }
    except asyncio.TimeoutError as timeout_error:
        print(f"[{trace_id}] 执行超时: {str(timeout_error)}")
        # 发送超时错误事件
        yield {
            'type': 'error',
            'content': f'执行超时: {str(timeout_error)}',
            'metadata': {
                'error_type': 'TimeoutError',
                'suggestion': '请尝试减少配置复杂度或重新提交请求',
                'trace_id': trace_id
            }
        }
    except Exception as e:
        print(f"[{trace_id}] 流式执行出错: {str(e)}")
        import traceback
        error_traceback = traceback.format_exc()
        print(f"[{trace_id}] 详细错误信息:\n{error_traceback}")
        
        # 发送通用错误事件，包含更多调试信息
        yield {
            'type': 'error',
            'content': f'LangGraph执行失败: {str(e)}',
            'metadata': {
                'error_type': type(e).__name__,
                'error_detail': str(e),
                'suggestion': '请检查输入参数或联系技术支持',
                'trace_id': trace_id,
                'debug_info': error_traceback if os.environ.get('DEBUG') == 'true' else None
            }
        }

# 🔥 增强的健康检查接口，包含异步性能监控
@app.get("/health", response_model=HealthResponse)
async def enhanced_health_check():
    """
    增强的健康检查，包含异步性能监控
    """
    import time
    start_time = time.time()
    
    # 数据库连接检查（纯异步）
    database_connected = False
    try:
        # 使用异步查询助手进行数据库连接测试
        test_result = await async_execute_query("MATCH (n) RETURN count(n) as total LIMIT 1", {})
        database_connected = isinstance(test_result, list) and len(test_result) > 0
    except Exception as e:
        print(f"数据库连接检查失败: {e}")
        database_connected = False
    
    # 异步缓存连接检查
    cache_connected = False
    try:
        from async_cache_manager import async_cache_health_check
        cache_connected = await async_cache_health_check()
    except Exception as e:
        print(f"异步缓存连接检查失败: {e}")
        cache_connected = False
    
    # 异步性能测试
    async_test_time = time.time() - start_time
    
    # 系统资源监控（可选功能，纯异步）
    system_info = {}
    try:
        import psutil
        # 🔥 关键优化：所有 psutil 调用使用 to_thread 避免阻塞事件循环
        cpu_percent = await asyncio.to_thread(psutil.cpu_percent, interval=0.1)
        # 🔥 修复：virtual_memory() 也可能阻塞（系统调用），使用 to_thread
        memory_info = await asyncio.to_thread(psutil.virtual_memory)
        memory_percent = memory_info.percent
        # 🔥 修复：disk_usage() 也可能阻塞（文件系统调用），使用 to_thread
        disk_path = 'C:' if os.name == 'nt' else '/'
        disk_info = await asyncio.to_thread(psutil.disk_usage, disk_path)
        disk_percent = disk_info.percent
        system_info = {
            'cpu_percent': cpu_percent,
            'memory_percent': memory_percent,
            'disk_percent': disk_percent
        }
    except ImportError:
        system_info = {'note': 'psutil not installed - system monitoring disabled'}
    except Exception as e:
        system_info = {'error': f'system monitoring failed: {str(e)}'}
    
    status = "healthy" if database_connected and cache_connected else "degraded"
    
    return HealthResponse(
        status=status,
        database_connected=database_connected,
        cache_connected=cache_connected,
        version="1.1.0-async-optimized"
    )

@app.get("/performance-stats")
async def get_performance_stats():
    """
    获取异步性能统计信息
    """
    # 尝试获取详细系统信息
    try:
        import psutil

        # 🔥 关键优化：所有 psutil 调用使用 to_thread 避免阻塞事件循环
        # CPU信息（使用线程池执行阻塞调用，纯异步）
        cpu_percent_list = await asyncio.to_thread(psutil.cpu_percent, interval=0.1, percpu=True)
        # 🔥 修复：cpu_count() 可能阻塞（系统调用），使用 to_thread
        physical_cores = await asyncio.to_thread(psutil.cpu_count, logical=False)
        logical_cores = await asyncio.to_thread(psutil.cpu_count, logical=True)
        # 🔥 修复：cpu_freq() 可能阻塞（读取 /proc 或 sysfs），使用 to_thread
        cpu_freq_raw = await asyncio.to_thread(psutil.cpu_freq)
        cpu_info = {
            'physical_cores': physical_cores,
            'logical_cores': logical_cores,
            'cpu_percent': cpu_percent_list,
            'cpu_freq': cpu_freq_raw._asdict() if cpu_freq_raw else None
        }

        # 🔥 修复：virtual_memory() 也可能阻塞（系统调用），使用 to_thread
        memory = await asyncio.to_thread(psutil.virtual_memory)
        memory_info = {
            'total': memory.total,
            'available': memory.available,
            'percent': memory.percent,
            'used': memory.used
        }

        # 🔥 修复：disk_usage() 也可能阻塞（文件系统调用），使用 to_thread
        disk_path = 'C:' if os.name == 'nt' else '/'
        disk = await asyncio.to_thread(psutil.disk_usage, disk_path)
        disk_info = {
            'total': disk.total,
            'used': disk.used,
            'free': disk.free,
            'percent': (disk.used / disk.total) * 100,
            'path': disk_path
        }
        
        # 异步缓存统计（安全获取）
        cache_stats = {}
        try:
            from async_cache_manager import get_async_cache_stats
            cache_stats = await get_async_cache_stats()
        except Exception as cache_error:
            cache_stats = {'error': f'async cache stats unavailable: {str(cache_error)}'}
        
        return {
            'timestamp': datetime.now().isoformat(),
            'system': {
                'cpu': cpu_info,
                'memory': memory_info,
                'disk': disk_info
            },
            'cache': cache_stats,
            'async_optimizations': {
                'enabled': True,
                'thread_pool_enabled': True,
                'streaming_enabled': True,
                'psutil_available': True
            }
        }
    except ImportError:
        # psutil 不可用时的基础信息
        return {
            'timestamp': datetime.now().isoformat(),
            'system': {
                'note': 'psutil not installed - detailed system monitoring unavailable',
                'basic_info': {
                    'platform': os.name,
                    'python_version': sys.version
                }
            },
            'cache': {'note': 'cache stats require psutil for full monitoring'},
            'async_optimizations': {
                'enabled': True,
                'thread_pool_enabled': True,
                'streaming_enabled': True,
                'psutil_available': False
            }
        }
    except Exception as e:
        # 其他错误的安全处理
        return {
            'timestamp': datetime.now().isoformat(),
            'error': f'performance stats collection failed: {str(e)}',
            'async_optimizations': {
                'enabled': True,
                'thread_pool_enabled': True,
                'streaming_enabled': True,
                'psutil_available': False
            }
        }

if __name__ == "__main__":
    print("🚀 启动AI装机系统API服务...")
    print("📖 API文档: http://localhost:8001/docs")
    print("🔄 Redoc文档: http://localhost:8001/redoc")
    
    # 启动uvicorn服务器
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8001,
        reload=False,
        log_level="info"
    )