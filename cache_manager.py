# -*- coding: utf-8 -*-
"""
缓存管理器模块
为数据库查询和市场快照提供30分钟TTL的Redis缓存
设计重点：健壮性、错误恢复、性能监控
"""

import redis
import json
import hashlib
import os
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

class CacheManager:
    """缓存管理器 - 专注于数据库查询和市场快照缓存"""
    
    def __init__(self):
        self.ttl = 1800  # 30分钟TTL
        self.redis_client = None
        self.cache_enabled = False
        self._stats = {
            'hits': 0,
            'misses': 0,
            'errors': 0,
            'total_requests': 0
        }
        
        self._init_redis()
    
    def _init_redis(self):
        """初始化Redis连接，包含完整的错误处理"""
        try:
            redis_host = os.getenv('REDIS_HOST', 'localhost')
            redis_port = int(os.getenv('REDIS_PORT', 6379))
            redis_db = int(os.getenv('REDIS_DB', 0))
            
            self.redis_client = redis.Redis(
                host=redis_host,
                port=redis_port,
                db=redis_db,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True,
                health_check_interval=30
            )
            
            # 测试连接
            self.redis_client.ping()
            self.cache_enabled = True
            print("[SUCCESS] Redis缓存连接成功")
            
        except redis.ConnectionError as e:
            print(f"[WARNING] Redis连接失败: {e}")
            print("   缓存功能已禁用，系统将正常运行但无缓存加速")
            self._disable_cache()
        except Exception as e:
            print(f"[WARNING] Redis初始化异常: {e}")
            print("   缓存功能已禁用，系统将正常运行")
            self._disable_cache()
    
    def _disable_cache(self):
        """禁用缓存功能"""
        self.cache_enabled = False
        self.redis_client = None
    
    def _safe_redis_operation(self, operation_func, *args, **kwargs):
        """安全执行Redis操作，包含错误处理和统计"""
        if not self.cache_enabled or not self.redis_client:
            return None
        
        try:
            return operation_func(*args, **kwargs)
        except redis.ConnectionError:
            print("[WARNING] Redis连接中断，尝试重连...")
            self._stats['errors'] += 1
            try:
                self._init_redis()
                if self.cache_enabled:
                    return operation_func(*args, **kwargs)
            except:
                self._disable_cache()
                return None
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
            return f"db_query:{hash_key}"
        except Exception as e:
            print(f"[WARNING] 缓存键生成失败: {e}")
            return f"db_query:fallback_{hash(query)}"
    
    def _make_snapshot_key(self, components: List[str], snapshot_type: str = "standard") -> str:
        """生成市场快照缓存键"""
        try:
            # 确保组件列表顺序一致
            sorted_components = sorted(set(components)) if components else []
            components_str = '-'.join(sorted_components)
            return f"market_snapshot:{snapshot_type}:{components_str}"
        except Exception as e:
            print(f"[WARNING] 快照键生成失败: {e}")
            return f"market_snapshot:fallback_{hash(str(components))}"
    
    # === 数据库查询缓存 ===
    def get_query_result(self, query: str, params: dict = None) -> Optional[List[Dict]]:
        """获取缓存的数据库查询结果"""
        if params is None:
            params = {}
        
        self._stats['total_requests'] += 1
        
        if not self.cache_enabled:
            self._stats['misses'] += 1
            return None
        
        try:
            key = self._make_query_key(query, params)
            
            def _get_operation():
                cached_data = self.redis_client.get(key)
                if cached_data:
                    return json.loads(cached_data)
                return None
            
            result = self._safe_redis_operation(_get_operation)
            
            if result is not None:
                self._stats['hits'] += 1
                print("[CACHE] 使用缓存的数据库查询结果")
                return result
            else:
                self._stats['misses'] += 1
                return None
                
        except Exception as e:
            print(f"[WARNING] 查询缓存读取失败: {e}")
            self._stats['errors'] += 1
            self._stats['misses'] += 1
            return None
    
    def cache_query_result(self, query: str, params: dict = None, result: List[Dict] = None):
        """缓存数据库查询结果"""
        if params is None:
            params = {}
        if result is None:
            result = []
        
        if not self.cache_enabled or not result:
            return
        
        try:
            key = self._make_query_key(query, params)
            
            def _set_operation():
                # 限制缓存结果大小，避免内存过大
                serialized_result = json.dumps(result, ensure_ascii=False)
                if len(serialized_result) > 1024 * 1024:  # 1MB限制
                    print("[WARNING] 查询结果过大，跳过缓存")
                    return False
                
                return self.redis_client.setex(key, self.ttl, serialized_result)
            
            success = self._safe_redis_operation(_set_operation)
            if success:
                print("[CACHE] 数据库查询结果已缓存")
            
        except Exception as e:
            print(f"[WARNING] 查询缓存写入失败: {e}")
            self._stats['errors'] += 1
    
    # === 市场快照缓存 ===
    def get_market_snapshot(self, components: List[str], snapshot_type: str = "standard") -> Optional[Dict]:
        """获取缓存的市场快照"""
        self._stats['total_requests'] += 1
        
        if not self.cache_enabled:
            self._stats['misses'] += 1
            return None
        
        try:
            key = self._make_snapshot_key(components, snapshot_type)
            
            def _get_operation():
                cached_data = self.redis_client.get(key)
                if cached_data:
                    return json.loads(cached_data)
                return None
            
            result = self._safe_redis_operation(_get_operation)
            
            if result is not None:
                self._stats['hits'] += 1
                print("[CACHE] 使用缓存的市场快照数据")
                return result
            else:
                self._stats['misses'] += 1
                return None
                
        except Exception as e:
            print(f"[WARNING] 市场快照缓存读取失败: {e}")
            self._stats['errors'] += 1
            self._stats['misses'] += 1
            return None
    
    def cache_market_snapshot(self, components: List[str], snapshot: Dict, snapshot_type: str = "standard"):
        """缓存市场快照"""
        if not self.cache_enabled or not snapshot:
            return
        
        try:
            key = self._make_snapshot_key(components, snapshot_type)
            
            def _set_operation():
                # 限制快照大小
                serialized_snapshot = json.dumps(snapshot, ensure_ascii=False)
                if len(serialized_snapshot) > 2 * 1024 * 1024:  # 2MB限制
                    print("[WARNING] 市场快照过大，跳过缓存")
                    return False
                
                return self.redis_client.setex(key, self.ttl, serialized_snapshot)
            
            success = self._safe_redis_operation(_set_operation)
            if success:
                print("[CACHE] 市场快照已缓存")
            
        except Exception as e:
            print(f"[WARNING] 市场快照缓存写入失败: {e}")
            self._stats['errors'] += 1
    
    # === 监控和管理 ===
    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        stats = self._stats.copy()
        stats['cache_enabled'] = self.cache_enabled
        
        if self.cache_enabled and self.redis_client:
            try:
                info = self.redis_client.info()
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
    
    def clear_cache(self, pattern: str = "*"):
        """清除缓存（谨慎使用）"""
        if not self.cache_enabled:
            return 0
        
        try:
            def _clear_operation():
                keys = self.redis_client.keys(pattern)
                if keys:
                    return self.redis_client.delete(*keys)
                return 0
            
            cleared = self._safe_redis_operation(_clear_operation)
            if cleared:
                print(f"[CACHE] 已清除 {cleared} 个缓存键")
                return cleared
            return 0
            
        except Exception as e:
            print(f"[WARNING] 清除缓存失败: {e}")
            return 0
    
    def health_check(self) -> bool:
        """健康检查"""
        if not self.cache_enabled:
            return False
        
        try:
            def _ping_operation():
                return self.redis_client.ping()
            
            result = self._safe_redis_operation(_ping_operation)
            return result is True
        except:
            return False

# 全局缓存管理器实例
cache_manager = CacheManager()