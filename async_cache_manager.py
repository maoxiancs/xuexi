# -*- coding: utf-8 -*-
"""
异步缓存管理器模块
为数据库查询和市场快照提供30分钟TTL的异步Redis缓存
设计重点：异步性能、健壮性、错误恢复、性能监控
支持redis.asyncio优先，aioredis兼容兜底
"""

import asyncio
import json
import hashlib
import os
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

class AsyncCacheManager:
    """异步缓存管理器 - 专注于数据库查询和市场快照缓存"""

    def __init__(self):
        self.ttl = 1800  # 30分钟TTL
        self.redis_client = None
        self.cache_enabled = False
        self.redis_type = None  # 'redis.asyncio' 或 'aioredis'
        self._stats = {
            'hits': 0,
            'misses': 0,
            'errors': 0,
            'total_requests': 0
        }
        self._init_lock = asyncio.Lock()
        self._initialized = False

    async def _init_redis(self):
        """异步初始化Redis连接，优先使用redis.asyncio，失败则回退到aioredis"""
        async with self._init_lock:
            if self._initialized:
                return

            redis_host = os.getenv('REDIS_HOST', 'localhost')
            redis_port = int(os.getenv('REDIS_PORT', 6379))
            redis_db = int(os.getenv('REDIS_DB', 0))

            # 方案1: 尝试redis.asyncio (推荐)
            try:
                import redis.asyncio as redis

                self.redis_client = redis.Redis(
                    host=redis_host,
                    port=redis_port,
                    db=redis_db,
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5,
                    retry_on_timeout=True,
                    health_check_interval=30,
                    max_connections=20
                )

                await self.redis_client.ping()
                self.cache_enabled = True
                self.redis_type = 'redis.asyncio'
                self._initialized = True
                print("[SUCCESS] Redis异步缓存连接成功 (redis.asyncio)")
                return

            except ImportError:
                print("[INFO] redis.asyncio不可用，尝试aioredis兜底")
            except Exception as e:
                print(f"[WARNING] redis.asyncio连接失败: {e}，尝试aioredis兜底")

            # 方案2: 回退到aioredis
            try:
                import aioredis

                # 兼容aioredis 1.x和2.x API
                try:
                    # aioredis 2.x
                    self.redis_client = aioredis.from_url(
                        f"redis://{redis_host}:{redis_port}/{redis_db}",
                        encoding='utf-8',
                        decode_responses=True,
                        socket_timeout=5,
                        socket_connect_timeout=5
                    )
                except AttributeError:
                    # aioredis 1.x
                    self.redis_client = await aioredis.create_redis_pool(
                        (redis_host, redis_port),
                        db=redis_db,
                        timeout=5,
                        encoding='utf-8'
                    )

                await self.redis_client.ping()
                self.cache_enabled = True
                self.redis_type = 'aioredis'
                self._initialized = True
                print("[SUCCESS] Redis异步缓存连接成功 (aioredis兜底)")
                return

            except ImportError:
                print("[ERROR] aioredis也不可用，缓存功能禁用")
            except Exception as e:
                print(f"[WARNING] aioredis连接失败: {e}")

            # 所有方案都失败，禁用缓存
            await self._disable_cache()

    async def _disable_cache(self):
        """禁用缓存功能"""
        self.cache_enabled = False
        if self.redis_client and hasattr(self.redis_client, 'close'):
            try:
                if self.redis_type == 'redis.asyncio':
                    await self.redis_client.aclose()
                else:  # aioredis
                    if hasattr(self.redis_client, 'close'):
                        await self.redis_client.close()
                    elif hasattr(self.redis_client, 'wait_closed'):
                        self.redis_client.close()
                        await self.redis_client.wait_closed()
            except:
                pass
        self.redis_client = None
        self._initialized = True

    async def _ensure_initialized(self):
        """确保Redis连接已初始化"""
        if not self._initialized:
            await self._init_redis()

    async def _safe_redis_operation(self, operation_func, *args, **kwargs):
        """安全执行Redis操作，包含错误处理和统计"""
        await self._ensure_initialized()

        if not self.cache_enabled or not self.redis_client:
            return None

        try:
            return await operation_func(*args, **kwargs)
        except Exception as e:
            print(f"[WARNING] Redis操作异常: {type(e).__name__}: {e}")
            self._stats['errors'] += 1
            return None

    def _make_query_key(self, query: str, params: dict) -> str:
        """生成数据库查询缓存键"""
        try:
            # 规范化查询字符串和参数
            normalized_query = ' '.join(query.split())  # 标准化空格
            normalized_params = json.dumps(params, sort_keys=True, ensure_ascii=False)
            content = f"query:{normalized_query}:params:{normalized_params}"

            # 生成hash键，避免键名过长
            hash_key = hashlib.md5(content.encode('utf-8')).hexdigest()
            return f"computer_builder_db_query:{hash_key}"
        except Exception as e:
            print(f"[WARNING] 缓存键生成失败: {e}")
            return f"computer_builder_db_query:fallback_{hash(query)}"

    def _make_snapshot_key(self, components: List[str], snapshot_type: str = "standard") -> str:
        """生成市场快照缓存键"""
        try:
            # 确保组件列表顺序一致
            sorted_components = sorted(set(components)) if components else []
            components_str = '-'.join(sorted_components)
            return f"computer_builder_market_snapshot:{snapshot_type}:{components_str}"
        except Exception as e:
            print(f"[WARNING] 快照键生成失败: {e}")
            return f"computer_builder_market_snapshot:fallback_{hash(str(components))}"

    # === 数据库查询缓存（新增核心功能） ===
    async def get_query_result(self, query: str, params: dict = None) -> Optional[List[Dict]]:
        """异步获取缓存的数据库查询结果"""
        if params is None:
            params = {}

        self._stats['total_requests'] += 1

        await self._ensure_initialized()
        if not self.cache_enabled:
            self._stats['misses'] += 1
            return None

        try:
            key = self._make_query_key(query, params)

            async def _get_operation():
                return await self.redis_client.get(key)

            cached_data = await self._safe_redis_operation(_get_operation)

            if cached_data:
                try:
                    result = json.loads(cached_data)
                    self._stats['hits'] += 1
                    print("[ASYNC CACHE] 使用缓存的数据库查询结果")
                    return result
                except json.JSONDecodeError as e:
                    print(f"[WARNING] 缓存数据解析失败: {e}")
                    self._stats['errors'] += 1
                    # 清理损坏的缓存条目
                    try:
                        await self.redis_client.delete(key)
                    except:
                        pass
                    self._stats['misses'] += 1
                    return None
            else:
                self._stats['misses'] += 1
                return None

        except Exception as e:
            print(f"[WARNING] 异步查询缓存读取失败: {e}")
            self._stats['errors'] += 1
            self._stats['misses'] += 1
            return None

    async def cache_query_result(self, query: str, params: dict = None, result: List[Dict] = None):
        """异步缓存数据库查询结果"""
        if params is None:
            params = {}
        if result is None:
            result = []

        await self._ensure_initialized()
        if not self.cache_enabled or not result:
            return

        try:
            key = self._make_query_key(query, params)

            # 限制缓存结果大小，避免内存过大
            serialized_result = json.dumps(result, ensure_ascii=False)
            if len(serialized_result) > 1024 * 1024:  # 1MB限制
                print("[WARNING] 查询结果过大，跳过缓存")
                return

            async def _set_operation():
                return await self.redis_client.setex(key, self.ttl, serialized_result)

            success = await self._safe_redis_operation(_set_operation)
            if success:
                print("[ASYNC CACHE] 数据库查询结果已缓存")

        except Exception as e:
            print(f"[WARNING] 异步查询缓存写入失败: {e}")
            self._stats['errors'] += 1

    # === 市场快照缓存（保持兼容） ===
    async def get_market_snapshot(self, components: List[str], snapshot_type: str = "standard") -> Optional[Dict]:
        """异步获取缓存的市场快照"""
        self._stats['total_requests'] += 1

        await self._ensure_initialized()
        if not self.cache_enabled:
            self._stats['misses'] += 1
            return None

        try:
            key = self._make_snapshot_key(components, snapshot_type)

            async def _get_operation():
                return await self.redis_client.get(key)

            cached_data = await self._safe_redis_operation(_get_operation)

            if cached_data:
                try:
                    result = json.loads(cached_data)
                    self._stats['hits'] += 1
                    print("[ASYNC CACHE] 使用缓存的市场快照数据")
                    return result
                except json.JSONDecodeError as e:
                    print(f"[WARNING] 市场快照缓存数据解析失败: {e}")
                    self._stats['errors'] += 1
                    # 清理损坏的缓存条目
                    try:
                        await self.redis_client.delete(key)
                    except:
                        pass
                    self._stats['misses'] += 1
                    return None
            else:
                self._stats['misses'] += 1
                return None

        except Exception as e:
            print(f"[WARNING] 异步市场快照缓存读取失败: {e}")
            self._stats['errors'] += 1
            self._stats['misses'] += 1
            return None

    async def cache_market_snapshot(self, components: List[str], snapshot: Dict, snapshot_type: str = "standard"):
        """异步缓存市场快照"""
        await self._ensure_initialized()
        if not self.cache_enabled or not snapshot:
            return

        try:
            key = self._make_snapshot_key(components, snapshot_type)

            # 限制快照大小
            serialized_snapshot = json.dumps(snapshot, ensure_ascii=False)
            if len(serialized_snapshot) > 2 * 1024 * 1024:  # 2MB限制
                print("[WARNING] 市场快照过大，跳过缓存")
                return

            async def _set_operation():
                return await self.redis_client.setex(key, self.ttl, serialized_snapshot)

            success = await self._safe_redis_operation(_set_operation)
            if success:
                print("[ASYNC CACHE] 市场快照已缓存")

        except Exception as e:
            print(f"[WARNING] 异步市场快照缓存写入失败: {e}")
            self._stats['errors'] += 1

    # === 监控和管理 ===
    async def get_cache_stats(self) -> Dict[str, Any]:
        """异步获取缓存统计信息"""
        stats = self._stats.copy()
        stats['cache_enabled'] = self.cache_enabled
        stats['redis_type'] = self.redis_type

        await self._ensure_initialized()
        if self.cache_enabled and self.redis_client:
            try:
                async def _info_operation():
                    return await self.redis_client.info()

                info = await self._safe_redis_operation(_info_operation)
                if info:
                    stats['redis_info'] = {
                        'used_memory_human': info.get('used_memory_human', 'N/A'),
                        'connected_clients': info.get('connected_clients', 0),
                        'total_commands_processed': info.get('total_commands_processed', 0),
                        'keyspace_hits': info.get('keyspace_hits', 0),
                        'keyspace_misses': info.get('keyspace_misses', 0)
                    }
            except:
                stats['redis_info'] = {'status': 'error'}

        # 计算命中率
        if stats['total_requests'] > 0:
            stats['hit_rate'] = stats['hits'] / stats['total_requests']
        else:
            stats['hit_rate'] = 0.0

        return stats

    async def clear_cache(self, pattern: str = "computer_builder_*"):
        """异步清除缓存（谨慎使用）"""
        await self._ensure_initialized()
        if not self.cache_enabled:
            return 0

        try:
            async def _clear_operation():
                keys = await self.redis_client.keys(pattern)
                if keys:
                    return await self.redis_client.delete(*keys)
                return 0

            cleared = await self._safe_redis_operation(_clear_operation)
            if cleared:
                print(f"[ASYNC CACHE] 已清除 {cleared} 个缓存键")
                return cleared
            return 0

        except Exception as e:
            print(f"[WARNING] 异步清除缓存失败: {e}")
            return 0

    async def health_check(self) -> bool:
        """异步健康检查"""
        await self._ensure_initialized()

        if not self.cache_enabled:
            return False

        try:
            async def _ping_operation():
                return await self.redis_client.ping()

            result = await self._safe_redis_operation(_ping_operation)
            return result is True
        except:
            return False

    def get_stats(self) -> Dict[str, Any]:
        """同步获取缓存统计信息（兼容接口）"""
        stats = self._stats.copy()
        stats['cache_enabled'] = self.cache_enabled
        stats['redis_type'] = self.redis_type

        # 计算命中率
        if stats['total_requests'] > 0:
            hit_rate = (stats['hits'] / stats['total_requests']) * 100
        else:
            hit_rate = 0.0

        stats['hit_rate'] = f"{hit_rate:.1f}%"
        return stats

    def print_stats(self):
        """打印缓存统计信息"""
        stats = self.get_stats()
        print(f"""
📊 异步缓存统计:
   - 总请求: {stats['total_requests']}
   - 缓存命中: {stats['hits']}
   - 缓存丢失: {stats['misses']}
   - 命中率: {stats['hit_rate']}
   - 错误次数: {stats['errors']}
   - Redis类型: {stats['redis_type']}
   - 状态: {'启用' if stats['cache_enabled'] else '禁用'}
""")

    async def close(self):
        """异步关闭连接"""
        if self.redis_client:
            try:
                if self.redis_type == 'redis.asyncio':
                    await self.redis_client.aclose()
                else:  # aioredis
                    if hasattr(self.redis_client, 'close'):
                        await self.redis_client.close()
                    elif hasattr(self.redis_client, 'wait_closed'):
                        self.redis_client.close()
                        await self.redis_client.wait_closed()
                print("🔌 异步Redis连接已关闭")
            except Exception as e:
                print(f"[WARNING] 异步缓存连接关闭失败: {e}")
            finally:
                self.redis_client = None
                self.cache_enabled = False
                self._initialized = False

# 创建全局异步缓存管理器实例
async_cache_manager = AsyncCacheManager()

# === 查询结果缓存便捷函数（新增核心接口） ===
async def get_async_query_result(query: str, params: dict = None) -> Optional[List[Dict]]:
    """便捷函数：异步获取缓存的数据库查询结果"""
    return await async_cache_manager.get_query_result(query, params)

async def cache_async_query_result(query: str, params: dict = None, result: List[Dict] = None):
    """便捷函数：异步缓存数据库查询结果"""
    await async_cache_manager.cache_query_result(query, params, result)

# === 市场快照缓存便捷函数（保持兼容） ===
async def get_async_market_snapshot(components: List[str], snapshot_type: str = "standard") -> Optional[Dict]:
    """便捷函数：获取市场快照缓存"""
    return await async_cache_manager.get_market_snapshot(components, snapshot_type)

async def cache_async_market_snapshot(components: List[str], data: Dict, snapshot_type: str = "standard"):
    """便捷函数：缓存市场快照数据"""
    await async_cache_manager.cache_market_snapshot(components, data, snapshot_type)

# === 管理和监控便捷函数 ===
async def clear_async_cache(pattern: str = "computer_builder_*"):
    """便捷函数：清理缓存"""
    return await async_cache_manager.clear_cache(pattern)

async def get_async_cache_stats() -> Dict[str, Any]:
    """便捷函数：异步获取缓存统计"""
    return await async_cache_manager.get_cache_stats()

def get_sync_cache_stats() -> Dict[str, Any]:
    """便捷函数：同步获取缓存统计（兼容接口）"""
    return async_cache_manager.get_stats()

async def print_async_cache_stats():
    """便捷函数：打印缓存统计"""
    async_cache_manager.print_stats()

async def async_cache_health_check() -> bool:
    """便捷函数：健康检查"""
    return await async_cache_manager.health_check()

# 用于清理资源
async def close_async_cache():
    """便捷函数：关闭缓存连接"""
    await async_cache_manager.close()

# === 向后兼容接口 ===
# 兼容原有的market snapshot接口名
async def invalidate_async_cache(cache_type: Optional[str] = None):
    """便捷函数：清理特定类型缓存（兼容接口）"""
    if cache_type:
        pattern = f"computer_builder_{cache_type}_*"
    else:
        pattern = "computer_builder_*"
    return await clear_async_cache(pattern)