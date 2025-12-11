# -*- coding: utf-8 -*-
"""
异步Neo4j管理器
Phase 1: 实现安全的异步Neo4j连接池和查询管理
遵循技术风险评估报告中的连接池管理最佳实践
"""

import asyncio
import json
import logging
import os
import time
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

from async_infrastructure import AsyncConnectionPool, ConnectionPoolConfig, async_retry, RetryConfig

# Windows 控制台编码修正（避免中文输出乱码）
if os.name == 'nt':
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 尝试导入Neo4j异步驱动
try:
    from neo4j import AsyncGraphDatabase, AsyncResult, AsyncSession
    from neo4j.exceptions import ServiceUnavailable, TransientError, ClientError
    NEO4J_ASYNC_AVAILABLE = True
except ImportError:
    logger.error("Neo4j异步驱动不可用，系统无法正常工作")
    NEO4J_ASYNC_AVAILABLE = False
    raise ImportError("Neo4j异步驱动必须安装才能使用系统功能")


@dataclass
class QueryMetrics:
    """查询性能指标"""
    query_hash: str
    execution_time: float
    result_count: int
    cache_hit: bool
    timestamp: datetime
    error: Optional[str] = None

class AsyncNeo4jConnectionPool(AsyncConnectionPool):
    """Neo4j异步连接池"""
    
    def __init__(self, uri: str, username: str, password: str, 
                 config: ConnectionPoolConfig = None):
        if config is None:
            config = ConnectionPoolConfig()
        super().__init__(config)
        
        self.uri = uri
        self.username = username
        self.password = password
        self._driver: Optional[Any] = None
        self._driver_lock = asyncio.Lock()
        self._connection_created_count = 0
        self._connection_closed_count = 0
    
    async def _ensure_driver(self):
        """确保驱动器已创建"""
        if self._driver is None:
            async with self._driver_lock:
                if self._driver is None:
                    if not NEO4J_ASYNC_AVAILABLE:
                        raise ImportError("Neo4j异步驱动未安装")
                        
                    # 只使用真实的Neo4j驱动
                    self._driver = AsyncGraphDatabase.driver(
                        self.uri, 
                        auth=(self.username, self.password),
                        max_connection_pool_size=self.config.max_pool_size,
                        connection_timeout=self.config.connection_timeout,
                        max_transaction_retry_time=15
                    )
                    await self._driver.verify_connectivity()
                    logger.info(f"Neo4j驱动器已创建: {self.uri}")
    
    async def create_connection(self) -> Any:
        """创建Neo4j会话"""
        await self._ensure_driver()
        session = self._driver.session()
        self._connection_created_count += 1
        logger.debug(f"创建Neo4j会话 (总计: {self._connection_created_count})")
        return session
    
    async def close_connection(self, connection: Any) -> None:
        """关闭Neo4j会话"""
        try:
            if hasattr(connection, 'close'):
                await connection.close()
            elif hasattr(connection, '__aexit__'):
                await connection.__aexit__(None, None, None)
            self._connection_closed_count += 1
            logger.debug(f"关闭Neo4j会话 (总计: {self._connection_closed_count})")
        except Exception as e:
            logger.error(f"关闭Neo4j会话失败: {e}")
    
    async def is_connection_healthy(self, connection: Any) -> bool:
        """
        使用独立会话进行健康检查，避免干扰活跃会话。
        忽略传入的 connection 参数，最小化修改对外接口。
        健康检查使用固定5秒超时。
        """
        try:
            async def _check():
                await self._ensure_driver()
                async with self._driver.session() as session:
                    result = await session.run("RETURN 1 as health_check")
                    data = await result.data()
                    return len(data) > 0 and data[0].get("health_check") == 1

            return await asyncio.wait_for(_check(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("连接健康检查超时（5秒）")
            return False
        except Exception as e:
            logger.warning(f"连接健康检查失败: {e}")
            return False
    
    async def shutdown(self):
        """关闭连接池和驱动器"""
        await super().shutdown()
        
        if self._driver:
            try:
                await self._driver.close()
                logger.info("Neo4j驱动器已关闭")
            except Exception as e:
                logger.error(f"Neo4j驱动器关闭失败: {e}")
            finally:
                self._driver = None
    
    def get_pool_stats(self) -> Dict[str, Any]:
        """获取Neo4j连接池统计"""
        base_stats = super().get_pool_stats()
        neo4j_stats = {
            "connections_created": self._connection_created_count,
            "connections_closed": self._connection_closed_count,
            "driver_initialized": self._driver is not None
        }
        return {**base_stats, **neo4j_stats}

class AsyncNeo4jQueryCache:
    """异步Neo4j查询缓存"""
    
    def __init__(self, max_cache_size: int = 1000, ttl_seconds: int = 300):
        self.max_cache_size = max_cache_size
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[str, Dict] = {}
        self._access_times: Dict[str, float] = {}
        self._cache_lock = asyncio.Lock()
    
    def _generate_cache_key(self, query: str, params: Dict[str, Any] = None) -> str:
        """生成缓存键"""
        import hashlib
        content = query + json.dumps(params or {}, sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()
    
    async def get(self, query: str, params: Dict[str, Any] = None) -> Optional[List[Dict]]:
        """获取缓存结果"""
        cache_key = self._generate_cache_key(query, params)
        
        async with self._cache_lock:
            if cache_key in self._cache:
                cache_entry = self._cache[cache_key]
                current_time = time.time()
                
                # 检查TTL
                if current_time - cache_entry["timestamp"] < self.ttl_seconds:
                    self._access_times[cache_key] = current_time
                    logger.debug(f"缓存命中: {cache_key}")
                    return cache_entry["data"]
                else:
                    # 过期，删除
                    del self._cache[cache_key]
                    del self._access_times[cache_key]
                    logger.debug(f"缓存过期: {cache_key}")
        
        return None
    
    async def set(self, query: str, data: List[Dict], params: Dict[str, Any] = None):
        """设置缓存"""
        cache_key = self._generate_cache_key(query, params)
        current_time = time.time()
        
        async with self._cache_lock:
            # 如果缓存已满，删除最旧的条目
            if len(self._cache) >= self.max_cache_size and cache_key not in self._cache:
                oldest_key = min(self._access_times.keys(), key=self._access_times.get)
                del self._cache[oldest_key]
                del self._access_times[oldest_key]
                logger.debug(f"缓存已满，删除最旧条目: {oldest_key}")
            
            self._cache[cache_key] = {
                "data": data,
                "timestamp": current_time
            }
            self._access_times[cache_key] = current_time
            logger.debug(f"缓存设置: {cache_key}")
    
    async def clear(self):
        """清空缓存"""
        async with self._cache_lock:
            self._cache.clear()
            self._access_times.clear()
            logger.info("缓存已清空")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        return {
            "cache_size": len(self._cache),
            "max_cache_size": self.max_cache_size,
            "cache_utilization": len(self._cache) / self.max_cache_size * 100,
            "ttl_seconds": self.ttl_seconds
        }

class AsyncNeo4jManager:
    """异步Neo4j管理器"""
    
    def __init__(self, uri: str = None, username: str = None, password: str = None,
                 enable_cache: bool = True, enable_metrics: bool = True):
        # 从环境变量获取连接信息
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.username = username or os.getenv("NEO4J_USERNAME", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "password")
        
        # 创建连接池
        pool_config = ConnectionPoolConfig(
            max_pool_size=50,
            connection_timeout=30,
            max_idle_time=300,
            health_check_interval=60
        )
        self.connection_pool = AsyncNeo4jConnectionPool(
            self.uri, self.username, self.password, pool_config
        )
        
        # 缓存和指标
        self.enable_cache = enable_cache
        self.enable_metrics = enable_metrics
        
        if enable_cache:
            self.cache = AsyncNeo4jQueryCache()
        
        if enable_metrics:
            self.metrics: List[QueryMetrics] = []
            self.metrics_lock = asyncio.Lock()
        
        # 重试配置
        self.retry_config = RetryConfig(
            max_retries=3,
            base_delay=1.0,
            max_delay=10.0,
            exponential_backoff=True
        )

        # 统一查询超时配置（环境变量 DB_QUERY_TIMEOUT，默认30秒）
        self.default_timeout = float(os.getenv("DB_QUERY_TIMEOUT", "30"))

        self._initialized = False
    
    async def initialize(self):
        """初始化Neo4j管理器"""
        # 线程安全的初始化检查
        if self._initialized:
            logger.debug("AsyncNeo4jManager已初始化，跳过重复初始化")
            return

        # 使用锁确保只初始化一次
        if not hasattr(self, '_init_lock'):
            self._init_lock = asyncio.Lock()

        async with self._init_lock:
            if self._initialized:
                logger.debug("AsyncNeo4jManager已在其他协程中完成初始化")
                return

            logger.info("初始化AsyncNeo4jManager...")

            # 启动连接池健康检查
            await self.connection_pool.start_health_check()

            # 测试连接
            try:
                await self.health_check()
                logger.info("Neo4j连接测试成功")
            except Exception as e:
                logger.error(f"Neo4j连接测试失败: {e}")
                raise

            self._initialized = True
            logger.info("AsyncNeo4jManager初始化完成")
    
    async def shutdown(self):
        """关闭Neo4j管理器"""
        if not self._initialized:
            return
        
        logger.info("关闭AsyncNeo4jManager...")
        
        # 关闭连接池
        await self.connection_pool.shutdown()
        
        # 清空缓存
        if self.enable_cache:
            await self.cache.clear()
        
        self._initialized = False
        logger.info("AsyncNeo4jManager已关闭")
    
    async def execute_query(self, query: str, params: Dict[str, Any] = None,
                          use_cache: bool = True, timeout: float | None = None) -> List[Dict[str, Any]]:
        """执行Cypher查询（带重试机制和统一超时控制）"""
        if not self._initialized:
            await self.initialize()

        params = params or {}
        start_time = time.time()
        cache_hit = False
        result_data = []
        error_msg = None

        # 使用默认超时（如果未指定）
        if timeout is None:
            timeout = self.default_timeout

        # 重试机制
        last_exception = None
        for attempt in range(self.retry_config.max_retries + 1):
            try:
                # 尝试从缓存获取（仅第一次尝试）
                if attempt == 0 and self.enable_cache and use_cache:
                    cached_result = await self.cache.get(query, params)
                    if cached_result is not None:
                        result_data = cached_result
                        cache_hit = True
                        logger.debug(f"查询缓存命中: {query[:50]}...")
                        return result_data

                # 执行查询
                logger.debug(f"执行Neo4j查询 (尝试 {attempt + 1}/{self.retry_config.max_retries + 1}): {query}")
                logger.debug(f"查询参数: {params}")

                async with self.connection_pool.get_connection() as session:

                    async def _run_query_with_results():
                        """执行查询并收集结果（内部统一超时控制）"""
                        result = await session.run(query, params)
                        # 关键：result.data() 是获取完整结果集的操作，也需要超时保护
                        return await result.data()

                    # 统一超时控制：无论是否传入 timeout，都使用 default_timeout 作为保底
                    effective_timeout = timeout if timeout is not None else self.default_timeout

                    try:
                        result_data = await asyncio.wait_for(_run_query_with_results(), timeout=effective_timeout)
                        logger.debug(f"查询返回 {len(result_data)} 条记录")
                    except asyncio.TimeoutError:
                        # 立即抛出，让外层重试逻辑捕获
                        logger.warning(f"查询超时（有效超时={effective_timeout}秒）: {query[:80]}...")
                        raise

                # 缓存结果
                if self.enable_cache and use_cache and result_data:
                    await self.cache.set(query, result_data, params)

                return result_data
                
            except asyncio.TimeoutError as e:
                last_exception = e
                # 专门处理超时异常
                logger.warning(f"Neo4j查询超时 (timeout={timeout}s) - 尝试 {attempt + 1}/{self.retry_config.max_retries + 1}")

                if attempt == self.retry_config.max_retries:
                    error_msg = f"查询超时 ({timeout}秒)"
                    logger.error(f"Neo4j查询超时，重试{self.retry_config.max_retries}次后仍失败")
                    logger.error(f"查询: {query}")
                    logger.error(f"参数: {params}")
                    logger.error(f"超时设置: {timeout}秒")
                    break

                # 超时后快速重试
                delay = self.retry_config.base_delay
                logger.warning(f"查询超时，{delay:.2f}秒后重试")
                await asyncio.sleep(delay)

            except Exception as e:
                last_exception = e

                if attempt == self.retry_config.max_retries:
                    # 最后一次尝试失败
                    error_msg = str(e)
                    logger.error(f"Neo4j查询失败，重试{self.retry_config.max_retries}次后仍失败: {e}")
                    logger.error(f"查询: {query}")
                    logger.error(f"参数: {params}")
                    break

                # 计算延迟时间
                if self.retry_config.exponential_backoff:
                    delay = self.retry_config.base_delay * (2 ** attempt)
                else:
                    delay = self.retry_config.base_delay

                delay = min(delay, self.retry_config.max_delay)

                # 添加抖动
                if self.retry_config.jitter:
                    import random
                    delay *= (0.5 + random.random() * 0.5)

                logger.warning(f"第{attempt + 1}次查询尝试失败: {e}，{delay:.2f}秒后重试")
                await asyncio.sleep(delay)
        
        # 记录指标并抛出异常
        if self.enable_metrics:
            execution_time = time.time() - start_time
            await self._record_metrics(
                query, params, execution_time, 
                len(result_data), cache_hit, error_msg
            )
        
        raise last_exception
    
    async def _record_metrics(self, query: str, params: Dict, execution_time: float,
                            result_count: int, cache_hit: bool, error: Optional[str]):
        """记录查询指标"""
        import hashlib
        query_hash = hashlib.md5(query.encode()).hexdigest()[:8]
        
        metric = QueryMetrics(
            query_hash=query_hash,
            execution_time=execution_time,
            result_count=result_count,
            cache_hit=cache_hit,
            timestamp=datetime.now(),
            error=error
        )
        
        async with self.metrics_lock:
            self.metrics.append(metric)
            
            # 保留最近1000个指标
            if len(self.metrics) > 1000:
                self.metrics.pop(0)
    
    async def health_check(self) -> Dict[str, Any]:
        """健康检查（带超时保护）"""
        try:
            # 健康检查使用较短的超时时间（5秒）
            async def _health_check_query():
                async with self.connection_pool.get_connection() as session:
                    result = await session.run("RETURN 1 as health")
                    result_data = await result.data()
                    return len(result_data) > 0 and result_data[0]["health"] == 1

            connection_test = await asyncio.wait_for(_health_check_query(), timeout=5.0)
            
            health_status = {
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "connection_test": connection_test,
                "pool_stats": self.connection_pool.get_pool_stats()
            }
            
            if self.enable_cache:
                health_status["cache_stats"] = self.cache.get_cache_stats()
            
            if self.enable_metrics:
                health_status["metrics_count"] = len(self.metrics)
            
            return health_status
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "timestamp": datetime.now().isoformat(),
                "error": str(e),
                "pool_stats": self.connection_pool.get_pool_stats()
            }
    
    async def get_metrics_summary(self, last_n_minutes: int = 60) -> Dict[str, Any]:
        """获取指标摘要"""
        if not self.enable_metrics:
            return {"error": "指标收集未启用"}
        
        cutoff_time = datetime.now().timestamp() - (last_n_minutes * 60)
        
        async with self.metrics_lock:
            recent_metrics = [
                m for m in self.metrics 
                if m.timestamp.timestamp() > cutoff_time
            ]
        
        if not recent_metrics:
            return {"message": f"最近{last_n_minutes}分钟内无查询"}
        
        # 计算统计信息
        total_queries = len(recent_metrics)
        cache_hits = sum(1 for m in recent_metrics if m.cache_hit)
        errors = sum(1 for m in recent_metrics if m.error)
        
        execution_times = [m.execution_time for m in recent_metrics if not m.error]
        avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0
        max_execution_time = max(execution_times) if execution_times else 0
        
        return {
            "time_range_minutes": last_n_minutes,
            "total_queries": total_queries,
            "successful_queries": total_queries - errors,
            "failed_queries": errors,
            "cache_hits": cache_hits,
            "cache_hit_rate": cache_hits / total_queries * 100 if total_queries > 0 else 0,
            "avg_execution_time": avg_execution_time,
            "max_execution_time": max_execution_time,
            "queries_per_minute": total_queries / last_n_minutes
        }
    
    async def execute_batch_queries(self, queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """批量执行查询（每个查询可单独配置超时）"""
        results = []

        # 使用信号量控制并发数
        semaphore = asyncio.Semaphore(10)  # 最多10个并发查询

        async def execute_single_query(query_info: Dict[str, Any]):
            async with semaphore:
                try:
                    result = await self.execute_query(
                        query_info["query"],
                        query_info.get("params", {}),
                        query_info.get("use_cache", True),
                        timeout=query_info.get("timeout")  # 支持单个查询自定义超时
                    )
                    return {
                        "query_id": query_info.get("query_id", ""),
                        "success": True,
                        "result": result,
                        "result_count": len(result)
                    }
                except Exception as e:
                    return {
                        "query_id": query_info.get("query_id", ""),
                        "success": False,
                        "error": str(e),
                        "result_count": 0
                    }
        
        # 并发执行所有查询
        tasks = [execute_single_query(query_info) for query_info in queries]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理异常结果
        processed_results = []
        for result in results:
            if isinstance(result, Exception):
                processed_results.append({
                    "success": False,
                    "error": str(result),
                    "result_count": 0
                })
            else:
                processed_results.append(result)
        
        return processed_results

# ================================
# 集成工具函数
# ================================

# 全局异步Neo4j管理器实例
_global_neo4j_manager: Optional[AsyncNeo4jManager] = None
_global_manager_lock = asyncio.Lock()

async def get_async_neo4j_manager() -> AsyncNeo4jManager:
    """获取全局异步Neo4j管理器实例（线程安全）"""
    global _global_neo4j_manager

    # 双重检查锁定模式，避免竞态条件
    if _global_neo4j_manager is None:
        async with _global_manager_lock:
            if _global_neo4j_manager is None:
                _global_neo4j_manager = AsyncNeo4jManager()
                await _global_neo4j_manager.initialize()

    return _global_neo4j_manager

async def async_execute_query(query: str, params: Dict[str, Any] = None,
                            use_cache: bool = True, timeout: float | None = None) -> List[Dict[str, Any]]:
    """异步执行Neo4j查询的便捷函数（支持统一超时控制）"""
    manager = await get_async_neo4j_manager()
    return await manager.execute_query(query, params, use_cache, timeout=timeout)

async def shutdown_global_neo4j_manager():
    """关闭全局Neo4j管理器（线程安全）"""
    global _global_neo4j_manager

    if _global_neo4j_manager:
        async with _global_manager_lock:
            if _global_neo4j_manager:
                await _global_neo4j_manager.shutdown()
                _global_neo4j_manager = None

# ================================
# 演示和测试
# ================================

async def demo_async_neo4j():
    """演示异步Neo4j管理器"""
    print("[DEMO] 异步Neo4j管理器演示")
    print("=" * 50)
    
    # 创建管理器
    manager = AsyncNeo4jManager()
    
    try:
        # 初始化
        await manager.initialize()
        print("[INFO] Neo4j管理器初始化完成")
        
        # 健康检查
        health = await manager.health_check()
        print(f"[HEALTH] 状态: {health['status']}")
        
        # 执行单个查询
        print("\n[TEST] 执行单个查询:")
        cpu_results = await manager.execute_query(
            "MATCH (n:CPU) RETURN n LIMIT 3"
        )
        print(f"CPU查询结果: {len(cpu_results)} 条记录")
        for result in cpu_results:
            if 'cpu' in result:
                cpu = result['cpu']
                print(f"  - {cpu.get('name', 'N/A')}: ¥{cpu.get('price', 0)}")
        
        # 执行带参数的查询
        print("\n[TEST] 执行带参数查询:")
        gpu_results = await manager.execute_query(
            "MATCH (n:GPU) WHERE n.price <= $max_price RETURN n LIMIT 2",
            {"max_price": 5000}
        )
        print(f"GPU查询结果: {len(gpu_results)} 条记录")
        
        # 批量查询
        print("\n[TEST] 批量查询:")
        batch_queries = [
            {
                "query_id": "cpu_count",
                "query": "MATCH (n:CPU) RETURN count(n) as total",
                "use_cache": True
            },
            {
                "query_id": "gpu_count", 
                "query": "MATCH (n:GPU) RETURN count(n) as total",
                "use_cache": True
            }
        ]
        
        batch_results = await manager.execute_batch_queries(batch_queries)
        for result in batch_results:
            print(f"  查询 {result.get('query_id')}: {'成功' if result['success'] else '失败'}")
        
        # 指标摘要
        print("\n[METRICS] 查询指标:")
        metrics = await manager.get_metrics_summary(5)  # 最近5分钟
        if "error" not in metrics:
            print(f"  总查询数: {metrics['total_queries']}")
            print(f"  缓存命中率: {metrics['cache_hit_rate']:.1f}%") 
            print(f"  平均执行时间: {metrics['avg_execution_time']:.3f}s")
        
        # 连接池统计
        print("\n[POOL] 连接池统计:")
        pool_stats = manager.connection_pool.get_pool_stats()
        print(f"  活跃连接: {pool_stats['active_connections']}")
        print(f"  池利用率: {pool_stats['utilization']:.1f}%")
        
    finally:
        # 清理
        await manager.shutdown()
        print("\n[INFO] Neo4j管理器已关闭")

if __name__ == "__main__":
    print("[INFO] 异步Neo4j管理器测试")
    
    # 运行演示
    asyncio.run(demo_async_neo4j())
