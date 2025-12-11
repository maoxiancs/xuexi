# -*- coding: utf-8 -*-
"""
异步基础设施
Phase 1: 核心异步组件的基础设施实现
遵循技术风险评估报告中的安全设计原则
"""

import asyncio
import json
import time
import uuid
import logging
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol, Set
from enum import Enum

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ================================
# 1. 状态管理基础设施
# ================================

class StateUpdateStrategy(Enum):
    """状态更新策略"""
    IMMUTABLE = "immutable"  # 不可变状态（推荐）
    COPY_ON_WRITE = "copy_on_write"  # 写时复制
    ATOMIC_LOCK = "atomic_lock"  # 原子锁

@dataclass(frozen=True)
class ImmutableGraphState:
    """
    不可变状态设计 - 解决竞态条件问题
    按照风险评估报告的建议实现
    """
    # 核心状态字段
    user_request: str = ""
    component_plan: List[str] = field(default_factory=list)
    locked_components: Dict[str, Any] = field(default_factory=dict)
    current_step_index: int = 0
    error_logs: List[str] = field(default_factory=list)
    remaining_budget: float = 0.0
    next_step: str = ""
    
    # 预算相关字段
    total_budget: float = 0.0
    current_spent: float = 0.0
    budget_mode: str = "normal"
    
    # 个性化数据
    personalization_data: Dict[str, Any] = field(default_factory=dict)
    
    # 元数据
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    state_version: int = 1
    
    def update(self, **changes) -> 'ImmutableGraphState':
        """创建新的状态实例，保持不可变性"""
        # 更新时间戳和版本
        changes['updated_at'] = datetime.now().isoformat()
        changes['state_version'] = self.state_version + 1
        
        # 创建新实例
        current_data = {
            'user_request': self.user_request,
            'component_plan': self.component_plan,
            'locked_components': self.locked_components,
            'current_step_index': self.current_step_index,
            'error_logs': self.error_logs,
            'remaining_budget': self.remaining_budget,
            'next_step': self.next_step,
            'total_budget': self.total_budget,
            'current_spent': self.current_spent,
            'budget_mode': self.budget_mode,
            'personalization_data': self.personalization_data,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'state_version': self.state_version
        }
        current_data.update(changes)
        
        return ImmutableGraphState(**current_data)
    
    def add_component(self, component_type: str, component_data: Dict[str, Any]) -> 'ImmutableGraphState':
        """添加组件的便捷方法"""
        new_components = self.locked_components.copy()
        new_components[component_type] = component_data
        return self.update(locked_components=new_components)
    
    def add_error(self, error_message: str) -> 'ImmutableGraphState':
        """添加错误日志的便捷方法"""
        new_errors = self.error_logs.copy()
        new_errors.append(error_message)
        return self.update(error_logs=new_errors)
    
    def spend_budget(self, amount: float) -> 'ImmutableGraphState':
        """花费预算的便捷方法"""
        new_spent = self.current_spent + amount
        new_remaining = self.remaining_budget - amount
        return self.update(current_spent=new_spent, remaining_budget=new_remaining)

class AsyncStateManager:
    """
    异步状态管理器 - 提供原子操作和锁机制
    """
    def __init__(self):
        self._lock = asyncio.Lock()
        self._state_history: List[ImmutableGraphState] = []
        self._max_history = 50  # 保留最近50个状态版本
    
    async def atomic_update(self, current_state: ImmutableGraphState, 
                          update_func: callable) -> ImmutableGraphState:
        """原子状态更新操作"""
        async with self._lock:
            try:
                # 执行更新函数
                new_state = await update_func(current_state)
                
                # 记录状态历史
                self._state_history.append(new_state)
                if len(self._state_history) > self._max_history:
                    self._state_history.pop(0)
                
                return new_state
            except Exception as e:
                logger.error(f"状态原子更新失败: {e}")
                raise
    
    async def rollback_to_version(self, target_version: int) -> Optional[ImmutableGraphState]:
        """回滚到指定版本"""
        async with self._lock:
            for state in reversed(self._state_history):
                if state.state_version == target_version:
                    return state
            return None
    
    def get_state_history(self) -> List[Dict[str, Any]]:
        """获取状态历史摘要"""
        return [
            {
                "version": state.state_version,
                "updated_at": state.updated_at,
                "components_count": len(state.locked_components),
                "remaining_budget": state.remaining_budget
            }
            for state in self._state_history
        ]

# ================================
# 2. 连接池管理基础设施  
# ================================

class ConnectionPoolConfig:
    """连接池配置"""
    def __init__(self, max_pool_size: int = 50, connection_timeout: int = 30, 
                 max_idle_time: int = 300, health_check_interval: int = 60):
        self.max_pool_size = max_pool_size
        self.connection_timeout = connection_timeout
        self.max_idle_time = max_idle_time
        self.health_check_interval = health_check_interval

class AsyncConnectionPool(ABC):
    """异步连接池抽象基类"""
    
    def __init__(self, config: ConnectionPoolConfig):
        self.config = config
        self._active_connections: Set[Any] = set()
        self._connection_semaphore = asyncio.Semaphore(config.max_pool_size)
        self._health_check_task: Optional[asyncio.Task] = None
        self._shutdown_event = asyncio.Event()
    
    @abstractmethod
    async def create_connection(self) -> Any:
        """创建新连接（子类实现）"""
        pass
    
    @abstractmethod
    async def close_connection(self, connection: Any) -> None:
        """关闭连接（子类实现）"""
        pass
    
    @abstractmethod
    async def is_connection_healthy(self, connection: Any) -> bool:
        """检查连接健康状态（子类实现）"""
        pass
    
    @asynccontextmanager
    async def get_connection(self):
        """获取连接的上下文管理器"""
        async with self._connection_semaphore:
            connection = None
            try:
                connection = await asyncio.wait_for(
                    self.create_connection(), 
                    timeout=self.config.connection_timeout
                )
                self._active_connections.add(connection)
                yield connection
            except asyncio.TimeoutError:
                logger.error("连接获取超时")
                raise
            except Exception as e:
                logger.error(f"连接获取失败: {e}")
                raise
            finally:
                if connection:
                    try:
                        await self.close_connection(connection)
                        self._active_connections.discard(connection)
                    except Exception as e:
                        logger.error(f"连接关闭失败: {e}")
    
    async def start_health_check(self):
        """启动健康检查任务"""
        self._health_check_task = asyncio.create_task(self._health_check_loop())
    
    async def _health_check_loop(self):
        """健康检查循环"""
        while not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(self.config.health_check_interval)
                unhealthy_connections = []
                
                for connection in list(self._active_connections):
                    if not await self.is_connection_healthy(connection):
                        unhealthy_connections.append(connection)
                
                # 清理不健康的连接
                for connection in unhealthy_connections:
                    try:
                        await self.close_connection(connection)
                        self._active_connections.discard(connection)
                        logger.info(f"清理了不健康连接")
                    except Exception as e:
                        logger.error(f"清理连接失败: {e}")
                        
            except Exception as e:
                logger.error(f"健康检查异常: {e}")
    
    async def shutdown(self):
        """优雅关闭连接池"""
        self._shutdown_event.set()
        
        # 停止健康检查
        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass
        
        # 关闭所有活跃连接
        for connection in list(self._active_connections):
            try:
                await self.close_connection(connection)
            except Exception as e:
                logger.error(f"关闭连接失败: {e}")
        
        self._active_connections.clear()
    
    def get_pool_stats(self) -> Dict[str, Any]:
        """获取连接池统计信息"""
        return {
            "active_connections": len(self._active_connections),
            "max_pool_size": self.config.max_pool_size,
            "available_slots": self._connection_semaphore._value,
            "utilization": len(self._active_connections) / self.config.max_pool_size * 100
        }

# ================================
# 3. 速率限制和背压控制
# ================================

class RateLimitConfig:
    """速率限制配置"""
    def __init__(self, max_concurrent: int = 10, requests_per_second: float = 100.0,
                 burst_size: int = 20, backoff_factor: float = 2.0):
        self.max_concurrent = max_concurrent
        self.requests_per_second = requests_per_second
        self.burst_size = burst_size
        self.backoff_factor = backoff_factor

class AsyncRateLimiter:
    """异步速率限制器"""
    
    def __init__(self, config: RateLimitConfig):
        self.config = config
        self._concurrent_semaphore = asyncio.Semaphore(config.max_concurrent)
        self._rate_semaphore = asyncio.Semaphore(config.burst_size)
        self._last_request_time = time.time()
        self._request_count = 0
        self._reset_time = time.time() + 1.0  # 每秒重置
        
    async def acquire(self):
        """获取执行许可"""
        # 并发控制
        await self._concurrent_semaphore.acquire()
        
        try:
            # 速率控制
            current_time = time.time()
            
            # 重置速率计数器
            if current_time >= self._reset_time:
                self._rate_semaphore = asyncio.Semaphore(self.config.burst_size)
                self._request_count = 0
                self._reset_time = current_time + 1.0
            
            # 检查是否超过速率限制
            if self._request_count >= self.config.requests_per_second:
                wait_time = self._reset_time - current_time
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
                    # 重置后重新获取
                    self._rate_semaphore = asyncio.Semaphore(self.config.burst_size)
                    self._request_count = 0
                    self._reset_time = time.time() + 1.0
            
            await self._rate_semaphore.acquire()
            self._request_count += 1
            
        except Exception:
            # 如果速率控制失败，释放并发信号量
            self._concurrent_semaphore.release()
            raise
    
    def release(self):
        """释放执行许可"""
        try:
            self._rate_semaphore.release()
        except ValueError:
            pass  # 已经释放
        
        try:
            self._concurrent_semaphore.release()
        except ValueError:
            pass  # 已经释放
    
    @asynccontextmanager
    async def limit(self):
        """速率限制上下文管理器"""
        await self.acquire()
        try:
            yield
        finally:
            self.release()

# ================================
# 4. 任务生命周期管理
# ================================

class TaskStatus(Enum):
    """任务状态"""
    PENDING = "pending"
    RUNNING = "running" 
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

@dataclass
class TaskInfo:
    """任务信息"""
    task_id: str
    name: str
    status: TaskStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    result: Optional[Any] = None

class AsyncTaskManager:
    """异步任务生命周期管理器"""
    
    def __init__(self, max_concurrent_tasks: int = 50):
        self.max_concurrent_tasks = max_concurrent_tasks
        self._tasks: Dict[str, asyncio.Task] = {}
        self._task_info: Dict[str, TaskInfo] = {}
        self._semaphore = asyncio.Semaphore(max_concurrent_tasks)
        self._cleanup_task: Optional[asyncio.Task] = None
        self._shutdown_event = asyncio.Event()
    
    async def create_task(self, coro, name: str = None) -> str:
        """创建并跟踪异步任务"""
        task_id = str(uuid.uuid4())
        task_name = name or f"task_{task_id[:8]}"
        
        # 创建任务信息
        task_info = TaskInfo(
            task_id=task_id,
            name=task_name,
            status=TaskStatus.PENDING,
            created_at=datetime.now()
        )
        self._task_info[task_id] = task_info
        
        # 包装协程以进行生命周期管理
        async def managed_coro():
            async with self._semaphore:
                task_info.status = TaskStatus.RUNNING
                task_info.started_at = datetime.now()
                
                try:
                    result = await coro
                    task_info.status = TaskStatus.COMPLETED
                    task_info.result = result
                    task_info.completed_at = datetime.now()
                    return result
                except asyncio.CancelledError:
                    task_info.status = TaskStatus.CANCELLED
                    task_info.completed_at = datetime.now()
                    raise
                except Exception as e:
                    task_info.status = TaskStatus.FAILED
                    task_info.error = str(e)
                    task_info.completed_at = datetime.now()
                    raise
        
        # 创建任务
        task = asyncio.create_task(managed_coro(), name=task_name)
        self._tasks[task_id] = task
        
        # 添加完成回调
        task.add_done_callback(lambda t: self._on_task_complete(task_id))
        
        return task_id
    
    def _on_task_complete(self, task_id: str):
        """任务完成回调"""
        # 从活跃任务中移除
        self._tasks.pop(task_id, None)
        
        # 保留任务信息用于查询，但可以定期清理
        logger.info(f"任务完成: {task_id}")
    
    async def get_task_result(self, task_id: str) -> Any:
        """获取任务结果"""
        if task_id in self._tasks:
            task = self._tasks[task_id]
            return await task
        elif task_id in self._task_info:
            task_info = self._task_info[task_id]
            if task_info.status == TaskStatus.COMPLETED:
                return task_info.result
            elif task_info.status == TaskStatus.FAILED:
                raise RuntimeError(f"任务失败: {task_info.error}")
            else:
                raise RuntimeError(f"任务未完成: {task_info.status}")
        else:
            raise KeyError(f"任务不存在: {task_id}")
    
    async def cancel_task(self, task_id: str) -> bool:
        """取消任务"""
        if task_id in self._tasks:
            task = self._tasks[task_id]
            task.cancel()
            return True
        return False
    
    async def wait_for_task(self, task_id: str, timeout: float = None) -> Any:
        """等待任务完成"""
        if task_id in self._tasks:
            task = self._tasks[task_id]
            return await asyncio.wait_for(task, timeout=timeout)
        else:
            return await self.get_task_result(task_id)
    
    def get_task_info(self, task_id: str) -> Optional[TaskInfo]:
        """获取任务信息"""
        return self._task_info.get(task_id)
    
    def list_tasks(self, status_filter: List[TaskStatus] = None) -> List[TaskInfo]:
        """列出任务"""
        tasks = list(self._task_info.values())
        
        if status_filter:
            tasks = [t for t in tasks if t.status in status_filter]
        
        return sorted(tasks, key=lambda t: t.created_at, reverse=True)
    
    async def shutdown(self, timeout: float = 30.0):
        """优雅关闭任务管理器"""
        self._shutdown_event.set()
        
        # 取消所有活跃任务
        for task_id in list(self._tasks.keys()):
            await self.cancel_task(task_id)
        
        # 等待所有任务完成
        if self._tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._tasks.values(), return_exceptions=True),
                    timeout=timeout
                )
            except asyncio.TimeoutError:
                logger.warning("任务管理器关闭超时，强制终止剩余任务")
        
        # 清理
        self._tasks.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取任务管理器统计信息"""
        status_counts = {}
        for task_info in self._task_info.values():
            status = task_info.status.value
            status_counts[status] = status_counts.get(status, 0) + 1
        
        return {
            "active_tasks": len(self._tasks),
            "total_tasks": len(self._task_info),
            "max_concurrent": self.max_concurrent_tasks,
            "available_slots": self._semaphore._value,
            "status_breakdown": status_counts
        }

# ================================
# 5. 错误处理和重试机制
# ================================

class RetryConfig:
    """重试配置"""
    def __init__(self, max_retries: int = 3, base_delay: float = 1.0,
                 max_delay: float = 60.0, exponential_backoff: bool = True,
                 jitter: bool = True):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_backoff = exponential_backoff
        self.jitter = jitter

async def async_retry(config: RetryConfig = None):
    """异步重试装饰器"""
    if config is None:
        config = RetryConfig()
    
    def decorator(func):
        async def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(config.max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    
                    if attempt == config.max_retries:
                        # 最后一次尝试失败
                        logger.error(f"重试{config.max_retries}次后仍然失败: {e}")
                        raise
                    
                    # 计算延迟时间
                    if config.exponential_backoff:
                        delay = config.base_delay * (2 ** attempt)
                    else:
                        delay = config.base_delay
                    
                    delay = min(delay, config.max_delay)
                    
                    # 添加抖动
                    if config.jitter:
                        import random
                        delay *= (0.5 + random.random() * 0.5)
                    
                    logger.warning(f"第{attempt + 1}次尝试失败: {e}，{delay:.2f}秒后重试")
                    await asyncio.sleep(delay)
            
            raise last_exception
        
        return wrapper
    return decorator

# ================================
# 6. 基础设施整合类
# ================================

class AsyncInfrastructure:
    """异步基础设施整合管理器"""
    
    def __init__(self):
        # 状态管理
        self.state_manager = AsyncStateManager()
        
        # 任务管理
        self.task_manager = AsyncTaskManager()
        
        # 速率限制
        self.rate_limiter = AsyncRateLimiter(RateLimitConfig())
        
        # 连接池配置
        self.connection_pools: Dict[str, AsyncConnectionPool] = {}
        
        # 基础设施状态
        self._initialized = False
        self._shutdown_event = asyncio.Event()
    
    async def initialize(self):
        """初始化基础设施"""
        if self._initialized:
            return
        
        logger.info("初始化异步基础设施...")
        
        # 启动各个组件
        for pool in self.connection_pools.values():
            await pool.start_health_check()
        
        self._initialized = True
        logger.info("异步基础设施初始化完成")
    
    async def shutdown(self):
        """关闭基础设施"""
        if not self._initialized:
            return
        
        logger.info("关闭异步基础设施...")
        self._shutdown_event.set()
        
        # 关闭任务管理器
        await self.task_manager.shutdown()
        
        # 关闭连接池
        for pool in self.connection_pools.values():
            await pool.shutdown()
        
        self._initialized = False
        logger.info("异步基础设施关闭完成")
    
    def register_connection_pool(self, name: str, pool: AsyncConnectionPool):
        """注册连接池"""
        self.connection_pools[name] = pool
        logger.info(f"注册连接池: {name}")
    
    def get_connection_pool(self, name: str) -> Optional[AsyncConnectionPool]:
        """获取连接池"""
        return self.connection_pools.get(name)
    
    async def health_check(self) -> Dict[str, Any]:
        """系统健康检查"""
        health_status = {
            "timestamp": datetime.now().isoformat(),
            "infrastructure_initialized": self._initialized,
            "task_manager": self.task_manager.get_stats(),
            "connection_pools": {},
            "overall_healthy": True
        }
        
        # 检查连接池健康状态
        for name, pool in self.connection_pools.items():
            pool_stats = pool.get_pool_stats()
            health_status["connection_pools"][name] = pool_stats
            
            # 如果连接池利用率过高，标记为不健康
            if pool_stats["utilization"] > 90:
                health_status["overall_healthy"] = False
        
        # 检查任务管理器
        task_stats = health_status["task_manager"]
        if task_stats["active_tasks"] >= task_stats["max_concurrent"]:
            health_status["overall_healthy"] = False
        
        return health_status

# ================================
# 7. 测试和演示
# ================================

async def demo_infrastructure():
    """演示异步基础设施的使用"""
    print("[DEMO] 异步基础设施演示")
    print("=" * 50)
    
    # 创建基础设施
    infrastructure = AsyncInfrastructure()
    
    try:
        # 初始化
        await infrastructure.initialize()
        print("[INFO] 基础设施初始化完成")
        
        # 演示状态管理
        print("\n[TEST] 状态管理演示:")
        initial_state = ImmutableGraphState(
            user_request="演示请求",
            total_budget=10000.0,
            remaining_budget=10000.0
        )
        
        # 添加组件
        updated_state = initial_state.add_component("cpu", {"name": "Intel i5", "price": 2000})
        updated_state = updated_state.spend_budget(2000)
        
        print(f"初始状态: 预算={initial_state.remaining_budget}")
        print(f"更新状态: 预算={updated_state.remaining_budget}, 组件数={len(updated_state.locked_components)}")
        
        # 演示任务管理
        print("\n[TEST] 任务管理演示:")
        
        async def demo_task(task_name: str, delay: float):
            print(f"任务 {task_name} 开始")
            await asyncio.sleep(delay)
            print(f"任务 {task_name} 完成")
            return f"result_of_{task_name}"
        
        # 创建多个任务
        task_ids = []
        for i in range(3):
            task_id = await infrastructure.task_manager.create_task(
                demo_task(f"task_{i}", 0.5),
                name=f"demo_task_{i}"
            )
            task_ids.append(task_id)
        
        # 等待所有任务完成
        for task_id in task_ids:
            result = await infrastructure.task_manager.wait_for_task(task_id)
            print(f"任务 {task_id} 结果: {result}")
        
        # 健康检查
        print("\n[TEST] 健康检查:")
        health = await infrastructure.health_check()
        print(f"系统健康: {health['overall_healthy']}")
        print(f"活跃任务: {health['task_manager']['active_tasks']}")
        
    finally:
        # 清理
        await infrastructure.shutdown()
        print("\n[INFO] 基础设施已关闭")

if __name__ == "__main__":
    print("[INFO] 异步基础设施模块测试")
    
    # 运行演示
    asyncio.run(demo_infrastructure())