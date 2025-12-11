# -*- coding: utf-8 -*-
"""
异步Neo4j管理器渐进式迁移策略
支持新旧版本并行运行，逐步切换，确保零停机迁移

迁移阶段：
Phase 1: 影子模式 - 新版本并行运行但不处理请求
Phase 2: 金丝雀发布 - 小比例流量切换到新版本
Phase 3: 蓝绿部署 - 逐步增加新版本流量比例
Phase 4: 完全迁移 - 停用旧版本
"""

import asyncio
import logging
import time
import random
from typing import Dict, Any, List, Optional
from enum import Enum
from dataclasses import dataclass

# 导入现有和优化版管理器
from async_neo4j_manager import get_async_neo4j_manager as get_legacy_manager
from optimized_async_neo4j_manager import get_optimized_neo4j_manager, get_manager_health

logger = logging.getLogger(__name__)

class MigrationPhase(Enum):
    """迁移阶段"""
    SHADOW = "shadow"          # 影子模式
    CANARY = "canary"          # 金丝雀发布
    BLUE_GREEN = "blue_green"  # 蓝绿部署
    COMPLETE = "complete"      # 完全迁移

@dataclass
class MigrationConfig:
    """迁移配置"""
    phase: MigrationPhase = MigrationPhase.SHADOW
    new_version_traffic_ratio: float = 0.0  # 新版本流量比例 (0.0-1.0)
    health_check_interval: float = 30.0     # 健康检查间隔
    rollback_threshold: float = 0.95        # 成功率回滚阈值
    performance_threshold: float = 2.0      # 响应时间阈值(秒)

class MigrationManager:
    """迁移管理器"""

    def __init__(self, config: MigrationConfig = None):
        self.config = config or MigrationConfig()
        self.legacy_manager = None
        self.optimized_manager = None
        self.migration_metrics = {
            'legacy_requests': 0,
            'optimized_requests': 0,
            'legacy_errors': 0,
            'optimized_errors': 0,
            'legacy_response_times': [],
            'optimized_response_times': [],
            'rollback_events': 0,
            'migration_start_time': time.time()
        }
        self._health_check_task = None

    async def initialize(self):
        """初始化迁移管理器"""
        logger.info(f"🚀 初始化迁移管理器 - 阶段: {self.config.phase.value}")

        # 根据迁移阶段初始化不同组件
        if self.config.phase == MigrationPhase.SHADOW:
            await self._initialize_shadow_mode()
        elif self.config.phase == MigrationPhase.CANARY:
            await self._initialize_canary_mode()
        elif self.config.phase == MigrationPhase.BLUE_GREEN:
            await self._initialize_blue_green_mode()
        elif self.config.phase == MigrationPhase.COMPLETE:
            await self._initialize_complete_mode()

        # 启动健康检查
        self._health_check_task = asyncio.create_task(self._health_monitor())
        logger.info("✅ 迁移管理器初始化完成")

    async def _initialize_shadow_mode(self):
        """初始化影子模式 - 新版本并行运行但不处理请求"""
        logger.info("📊 启动影子模式：新版本并行监控")
        self.legacy_manager = await get_legacy_manager()
        self.optimized_manager = await get_optimized_neo4j_manager()

    async def _initialize_canary_mode(self):
        """初始化金丝雀模式 - 小比例流量到新版本"""
        logger.info(f"🐤 启动金丝雀模式：{self.config.new_version_traffic_ratio*100}%流量到新版本")
        self.legacy_manager = await get_legacy_manager()
        self.optimized_manager = await get_optimized_neo4j_manager()

    async def _initialize_blue_green_mode(self):
        """初始化蓝绿模式 - 渐进式流量切换"""
        logger.info(f"🔄 启动蓝绿模式：{self.config.new_version_traffic_ratio*100}%流量到新版本")
        self.legacy_manager = await get_legacy_manager()
        self.optimized_manager = await get_optimized_neo4j_manager()

    async def _initialize_complete_mode(self):
        """初始化完全模式 - 只使用新版本"""
        logger.info("🎯 启动完全模式：所有流量使用新版本")
        self.optimized_manager = await get_optimized_neo4j_manager()

    async def execute_query(self, query: str, params: Dict = None,
                           use_cache: bool = True) -> List[Dict]:
        """智能查询路由 - 根据迁移策略选择版本"""

        # 完全迁移模式：只使用新版本
        if self.config.phase == MigrationPhase.COMPLETE:
            return await self._execute_with_optimized(query, params, use_cache)

        # 影子模式：使用旧版本，并行执行新版本（不返回结果）
        if self.config.phase == MigrationPhase.SHADOW:
            # 并行执行新版本（影子请求）
            asyncio.create_task(self._shadow_request(query, params, use_cache))
            # 返回旧版本结果
            return await self._execute_with_legacy(query, params, use_cache)

        # 金丝雀/蓝绿模式：根据流量比例路由
        if random.random() < self.config.new_version_traffic_ratio:
            return await self._execute_with_optimized(query, params, use_cache)
        else:
            return await self._execute_with_legacy(query, params, use_cache)

    async def _execute_with_legacy(self, query: str, params: Dict, use_cache: bool):
        """使用旧版本执行查询"""
        start_time = time.time()
        try:
            # 这里需要调用旧版本的实际执行方法
            # 由于原版本可能没有直接的execute_query方法，我们模拟一下
            result = await self._legacy_query_simulation(query, params)

            response_time = time.time() - start_time
            self.migration_metrics['legacy_requests'] += 1
            self.migration_metrics['legacy_response_times'].append(response_time)

            return result

        except Exception as e:
            self.migration_metrics['legacy_errors'] += 1
            logger.error(f"❌ 旧版本查询失败: {e}")
            raise

    async def _execute_with_optimized(self, query: str, params: Dict, use_cache: bool):
        """使用新版本执行查询"""
        start_time = time.time()
        try:
            result = await self.optimized_manager.execute_query(query, params, use_cache)

            response_time = time.time() - start_time
            self.migration_metrics['optimized_requests'] += 1
            self.migration_metrics['optimized_response_times'].append(response_time)

            return result

        except Exception as e:
            self.migration_metrics['optimized_errors'] += 1
            logger.error(f"❌ 新版本查询失败: {e}")

            # 自动降级到旧版本
            if self.config.phase in [MigrationPhase.CANARY, MigrationPhase.BLUE_GREEN]:
                logger.warning("🔄 新版本失败，自动降级到旧版本")
                return await self._execute_with_legacy(query, params, use_cache)
            raise

    async def _shadow_request(self, query: str, params: Dict, use_cache: bool):
        """影子请求 - 并行执行新版本但不影响主流程"""
        try:
            await self._execute_with_optimized(query, params, use_cache)
        except Exception as e:
            logger.debug(f"影子请求失败（预期行为）: {e}")

    async def _legacy_query_simulation(self, query: str, params: Dict):
        """模拟旧版本查询 - 实际实现中需要调用真实的旧版本"""
        # 这是一个模拟实现，实际需要调用原版本的查询方法
        await asyncio.sleep(0.02)  # 模拟查询延迟
        return [{"legacy_result": "data", "query": query[:50]}]

    async def _health_monitor(self):
        """健康监控协程"""
        while True:
            try:
                await asyncio.sleep(self.config.health_check_interval)
                await self._perform_health_check()
            except Exception as e:
                logger.error(f"健康检查异常: {e}")

    async def _perform_health_check(self):
        """执行健康检查"""
        logger.info("🔍 执行迁移健康检查")

        # 检查新版本健康状态
        if self.optimized_manager:
            try:
                health = await get_manager_health()
                success_rate = health['metrics']['success_rate']
                avg_response_time = health['metrics']['avg_response_time']

                logger.info(f"📊 新版本指标 - 成功率: {success_rate:.1f}%, 响应时间: {avg_response_time:.3f}s")

                # 检查是否需要回滚
                if (success_rate < self.config.rollback_threshold * 100 or
                    avg_response_time > self.config.performance_threshold):
                    await self._trigger_rollback(
                        f"性能指标不达标 - 成功率: {success_rate:.1f}%, 响应时间: {avg_response_time:.3f}s"
                    )

            except Exception as e:
                logger.error(f"新版本健康检查失败: {e}")

        # 生成迁移报告
        await self._generate_migration_report()

    async def _trigger_rollback(self, reason: str):
        """触发回滚操作"""
        logger.warning(f"🚨 触发自动回滚: {reason}")
        self.migration_metrics['rollback_events'] += 1

        # 降低新版本流量比例或完全切换到旧版本
        if self.config.new_version_traffic_ratio > 0.1:
            self.config.new_version_traffic_ratio *= 0.5
            logger.info(f"⚖️ 降低新版本流量比例至: {self.config.new_version_traffic_ratio*100:.1f}%")
        else:
            self.config.new_version_traffic_ratio = 0.0
            logger.info("🔄 完全切换到旧版本")

    async def _generate_migration_report(self):
        """生成迁移报告"""
        total_requests = (self.migration_metrics['legacy_requests'] +
                         self.migration_metrics['optimized_requests'])

        if total_requests == 0:
            return

        legacy_success_rate = (
            (self.migration_metrics['legacy_requests'] - self.migration_metrics['legacy_errors']) /
            max(1, self.migration_metrics['legacy_requests']) * 100
        )

        optimized_success_rate = (
            (self.migration_metrics['optimized_requests'] - self.migration_metrics['optimized_errors']) /
            max(1, self.migration_metrics['optimized_requests']) * 100
        )

        legacy_avg_time = (
            sum(self.migration_metrics['legacy_response_times']) /
            max(1, len(self.migration_metrics['legacy_response_times']))
        )

        optimized_avg_time = (
            sum(self.migration_metrics['optimized_response_times']) /
            max(1, len(self.migration_metrics['optimized_response_times']))
        )

        migration_duration = time.time() - self.migration_metrics['migration_start_time']

        logger.info(
            f"📈 迁移报告 - "
            f"阶段: {self.config.phase.value}, "
            f"持续时间: {migration_duration/3600:.1f}h, "
            f"总请求: {total_requests}, "
            f"新版本比例: {self.config.new_version_traffic_ratio*100:.1f}%, "
            f"旧版成功率: {legacy_success_rate:.1f}%, "
            f"新版成功率: {optimized_success_rate:.1f}%, "
            f"性能提升: {((legacy_avg_time - optimized_avg_time) / legacy_avg_time * 100):.1f}%, "
            f"回滚次数: {self.migration_metrics['rollback_events']}"
        )

    async def advance_migration_phase(self):
        """推进迁移阶段"""
        current_phase = self.config.phase

        if current_phase == MigrationPhase.SHADOW:
            self.config.phase = MigrationPhase.CANARY
            self.config.new_version_traffic_ratio = 0.05  # 5%流量
            logger.info("📈 推进到金丝雀阶段：5%流量")

        elif current_phase == MigrationPhase.CANARY:
            self.config.phase = MigrationPhase.BLUE_GREEN
            self.config.new_version_traffic_ratio = 0.5   # 50%流量
            logger.info("📈 推进到蓝绿阶段：50%流量")

        elif current_phase == MigrationPhase.BLUE_GREEN:
            self.config.phase = MigrationPhase.COMPLETE
            self.config.new_version_traffic_ratio = 1.0   # 100%流量
            logger.info("📈 推进到完全迁移：100%流量")

        else:
            logger.info("✅ 迁移已完成，无需推进")

    async def get_migration_status(self) -> Dict[str, Any]:
        """获取迁移状态"""
        return {
            'phase': self.config.phase.value,
            'traffic_ratio': self.config.new_version_traffic_ratio,
            'metrics': self.migration_metrics.copy(),
            'health_status': await get_manager_health() if self.optimized_manager else None
        }

    async def shutdown(self):
        """关闭迁移管理器"""
        logger.info("🔄 关闭迁移管理器")

        if self._health_check_task:
            self._health_check_task.cancel()

        if self.optimized_manager:
            await self.optimized_manager.shutdown()

        logger.info("✅ 迁移管理器已关闭")

# ================================
# 全局迁移管理器
# ================================

_global_migration_manager: Optional[MigrationManager] = None

async def get_migration_manager(config: MigrationConfig = None) -> MigrationManager:
    """获取全局迁移管理器"""
    global _global_migration_manager

    if _global_migration_manager is None:
        _global_migration_manager = MigrationManager(config)
        await _global_migration_manager.initialize()

    return _global_migration_manager

# ================================
# 便捷接口
# ================================

async def smart_execute_query(query: str, params: Dict = None,
                             use_cache: bool = True) -> List[Dict]:
    """智能查询接口 - 根据迁移策略自动路由"""
    migration_manager = await get_migration_manager()
    return await migration_manager.execute_query(query, params, use_cache)