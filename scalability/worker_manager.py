"""
Scalable Worker Management and Load Balancing
Supports scaling from 1 to 100+ concurrent calls with failure recovery
"""

import asyncio
import logging
from typing import Dict, Optional, List, Any, Set
from datetime import datetime, timedelta
import structlog
import json
import uuid
from dataclasses import dataclass, field
from enum import Enum
import random
import os

import redis.asyncio as redis
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.voice_agent_manager import VoiceAgentManager
from media.livekit_manager import LiveKitManager
from monitoring.metrics import MetricsCollector
from config.settings import Settings

logger = structlog.get_logger(__name__)


class WorkerStatus(Enum):
    """Worker status states"""
    INITIALIZING = "initializing"
    READY = "ready"
    BUSY = "busy"
    OVERLOADED = "overloaded"
    FAILED = "failed"
    DRAINING = "draining"
    STOPPED = "stopped"


class FailureType(Enum):
    """Types of failures that can occur"""
    AGENT_CRASH = "agent_crash"
    NETWORK_ERROR = "network_error"
    LIVEKIT_DISCONNECT = "livekit_disconnect"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"


@dataclass
class WorkerInstance:
    """Individual worker instance"""
    worker_id: str
    instance_id: str
    status: WorkerStatus
    current_calls: int
    max_calls: int
    created_at: datetime
    last_heartbeat: datetime
    health_score: float = 1.0
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    active_call_sids: Set[str] = field(default_factory=set)
    failure_count: int = 0
    recovery_attempts: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadBalancingRule:
    """Load balancing configuration"""
    strategy: str = "least_connections"  # least_connections, round_robin, weighted
    health_threshold: float = 0.7
    max_calls_per_worker: int = 25
    scale_up_threshold: float = 0.8
    scale_down_threshold: float = 0.3
    min_workers: int = 2
    max_workers: int = 10


@dataclass
class FailureRecoveryConfig:
    """Failure recovery configuration"""
    max_retry_attempts: int = 3
    retry_delay_seconds: float = 2.0
    circuit_breaker_threshold: int = 5
    circuit_breaker_timeout: int = 60
    health_check_interval: int = 30
    auto_scale_enabled: bool = True


class CircuitBreaker:
    """Circuit breaker for failure handling"""
    
    def __init__(self, failure_threshold: int = 5, timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = "closed"  # closed, open, half_open
    
    async def call(self, func, *args, **kwargs):
        """Call function with circuit breaker protection"""
        if self.state == "open":
            if (datetime.utcnow() - self.last_failure_time).seconds > self.timeout:
                self.state = "half_open"
            else:
                raise Exception("Circuit breaker is open")
        
        try:
            result = await func(*args, **kwargs)
            if self.state == "half_open":
                self.state = "closed"
                self.failure_count = 0
            return result
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = datetime.utcnow()
            
            if self.failure_count >= self.failure_threshold:
                self.state = "open"
            
            raise e


class WorkerManager:
    """Manages worker instances and load balancing"""
    
    def __init__(self, redis_client: redis.Redis, settings: Settings):
        self.redis_client = redis_client
        self.settings = settings
        self.worker_id = f"worker-{uuid.uuid4().hex[:8]}"
        
        # Worker management
        self.workers: Dict[str, WorkerInstance] = {}
        self.local_worker: Optional[WorkerInstance] = None
        self.is_running = False
        
        # Configuration
        self.load_balancing = LoadBalancingRule()
        self.recovery_config = FailureRecoveryConfig()
        
        # Circuit breakers per worker
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        
        # Background tasks
        self.heartbeat_task: Optional[asyncio.Task] = None
        self.health_monitor_task: Optional[asyncio.Task] = None
        self.auto_scaler_task: Optional[asyncio.Task] = None
        
        logger.info("Worker manager initialized", worker_id=self.worker_id)
    
    async def start(self):
        """Start worker manager"""
        logger.info("Starting worker manager")
        
        try:
            self.is_running = True
            
            # Register this worker instance
            await self._register_worker()
            
            # Start background tasks
            self.heartbeat_task = asyncio.create_task(self._heartbeat_loop())
            self.health_monitor_task = asyncio.create_task(self._health_monitor_loop())
            
            if self.recovery_config.auto_scale_enabled:
                self.auto_scaler_task = asyncio.create_task(self._auto_scaler_loop())
            
            # Discover existing workers
            await self._discover_workers()
            
            logger.info("Worker manager started successfully")
            
        except Exception as e:
            logger.error("Failed to start worker manager", error=str(e))
            raise
    
    async def stop(self):
        """Stop worker manager"""
        logger.info("Stopping worker manager")
        
        self.is_running = False
        
        # Cancel background tasks
        for task in [self.heartbeat_task, self.health_monitor_task, self.auto_scaler_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        
        # Unregister worker
        if self.local_worker:
            await self._unregister_worker()
        
        logger.info("Worker manager stopped")
    
    async def assign_call(self, call_sid: str) -> Optional[str]:
        """Assign call to best available worker"""
        try:
            # Find best worker using load balancing strategy
            worker = await self._select_worker()
            
            if not worker:
                logger.warning("No available workers for call assignment", call_sid=call_sid)
                return None
            
            # Assign call to worker
            await self._assign_call_to_worker(worker.worker_id, call_sid)
            
            logger.info("Call assigned to worker", call_sid=call_sid, worker_id=worker.worker_id)
            return worker.worker_id
            
        except Exception as e:
            logger.error("Failed to assign call", call_sid=call_sid, error=str(e))
            return None
    
    async def handle_worker_failure(self, worker_id: str, failure_type: FailureType, 
                                  call_sid: Optional[str] = None):
        """Handle worker failure with recovery"""
        logger.error("Worker failure detected", worker_id=worker_id, 
                    failure_type=failure_type.value, call_sid=call_sid)
        
        worker = self.workers.get(worker_id)
        if not worker:
            return
        
        worker.failure_count += 1
        worker.status = WorkerStatus.FAILED
        
        # Store failure information
        await self._record_failure(worker_id, failure_type, call_sid)
        
        # Attempt recovery
        if worker.recovery_attempts < self.recovery_config.max_retry_attempts:
            await self._attempt_worker_recovery(worker)
        else:
            logger.warning("Max recovery attempts reached", worker_id=worker_id)
            await self._remove_failed_worker(worker)
        
        # Reassign calls if needed
        if call_sid and call_sid in worker.active_call_sids:
            await self._reassign_call(call_sid, worker_id)
    
    async def _register_worker(self):
        """Register this worker instance"""
        self.local_worker = WorkerInstance(
            worker_id=self.worker_id,
            instance_id=os.environ.get('HOSTNAME', f"instance-{uuid.uuid4().hex[:8]}"),
            status=WorkerStatus.READY,
            current_calls=0,
            max_calls=self.load_balancing.max_calls_per_worker,
            created_at=datetime.utcnow(),
            last_heartbeat=datetime.utcnow()
        )
        
        self.workers[self.worker_id] = self.local_worker
        
        # Register in Redis
        await self._store_worker_info(self.local_worker)
        
        logger.info("Worker registered", worker_id=self.worker_id)
    
    async def _unregister_worker(self):
        """Unregister this worker instance"""
        if self.local_worker:
            self.local_worker.status = WorkerStatus.STOPPED
            await self._store_worker_info(self.local_worker)
            
            # Remove from Redis after delay
            await asyncio.sleep(5)
            await self.redis_client.delete(f"worker:{self.worker_id}")
            
            logger.info("Worker unregistered", worker_id=self.worker_id)
    
    async def _heartbeat_loop(self):
        """Send periodic heartbeats"""
        while self.is_running:
            try:
                if self.local_worker:
                    self.local_worker.last_heartbeat = datetime.utcnow()
                    
                    # Update health metrics
                    await self._update_worker_health()
                    
                    # Store updated info
                    await self._store_worker_info(self.local_worker)
                
                await asyncio.sleep(self.recovery_config.health_check_interval)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in heartbeat loop", error=str(e))
                await asyncio.sleep(5)
    
    async def _health_monitor_loop(self):
        """Monitor health of all workers"""
        while self.is_running:
            try:
                await self._check_worker_health()
                await asyncio.sleep(self.recovery_config.health_check_interval)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in health monitor loop", error=str(e))
                await asyncio.sleep(10)
    
    async def _auto_scaler_loop(self):
        """Auto-scaling based on load"""
        while self.is_running:
            try:
                await self._evaluate_scaling_needs()
                await asyncio.sleep(60)  # Check every minute
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in auto-scaler loop", error=str(e))
                await asyncio.sleep(30)
    
    async def _select_worker(self) -> Optional[WorkerInstance]:
        """Select best worker using load balancing strategy"""
        available_workers = [
            worker for worker in self.workers.values()
            if (worker.status == WorkerStatus.READY and
                worker.current_calls < worker.max_calls and
                worker.health_score >= self.load_balancing.health_threshold)
        ]
        
        if not available_workers:
            return None
        
        strategy = self.load_balancing.strategy
        
        if strategy == "least_connections":
            return min(available_workers, key=lambda w: w.current_calls)
        elif strategy == "round_robin":
            return random.choice(available_workers)
        elif strategy == "weighted":
            # Weight by health score and available capacity
            weights = []
            for worker in available_workers:
                capacity = (worker.max_calls - worker.current_calls) / worker.max_calls
                weight = worker.health_score * capacity
                weights.append(weight)
            
            if weights:
                selected_idx = random.choices(range(len(available_workers)), weights=weights)[0]
                return available_workers[selected_idx]
        
        return available_workers[0]
    
    async def _assign_call_to_worker(self, worker_id: str, call_sid: str):
        """Assign call to specific worker"""
        worker = self.workers.get(worker_id)
        if not worker:
            raise Exception(f"Worker {worker_id} not found")
        
        worker.current_calls += 1
        worker.active_call_sids.add(call_sid)
        
        # Update status based on load
        if worker.current_calls >= worker.max_calls * 0.9:
            worker.status = WorkerStatus.OVERLOADED
        elif worker.current_calls > 0:
            worker.status = WorkerStatus.BUSY
        
        # Store assignment
        await self._store_call_assignment(call_sid, worker_id)
        await self._store_worker_info(worker)
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _attempt_worker_recovery(self, worker: WorkerInstance):
        """Attempt to recover failed worker"""
        logger.info("Attempting worker recovery", worker_id=worker.worker_id)
        
        worker.recovery_attempts += 1
        
        try:
            # Get circuit breaker for this worker
            if worker.worker_id not in self.circuit_breakers:
                self.circuit_breakers[worker.worker_id] = CircuitBreaker()
            
            circuit_breaker = self.circuit_breakers[worker.worker_id]
            
            # Attempt recovery through circuit breaker
            await circuit_breaker.call(self._recover_worker, worker)
            
            logger.info("Worker recovery successful", worker_id=worker.worker_id)
            
        except Exception as e:
            logger.error("Worker recovery failed", worker_id=worker.worker_id, error=str(e))
            raise
    
    async def _recover_worker(self, worker: WorkerInstance):
        """Perform actual worker recovery"""
        # Reset worker state
        worker.status = WorkerStatus.READY
        worker.current_calls = 0
        worker.active_call_sids.clear()
        worker.last_heartbeat = datetime.utcnow()
        worker.health_score = 0.5  # Start with reduced health
        
        # Store updated state
        await self._store_worker_info(worker)
        
        # Health check
        await asyncio.sleep(2)
        if not await self._verify_worker_health(worker):
            raise Exception("Worker health check failed after recovery")
    
    async def _reassign_call(self, call_sid: str, failed_worker_id: str):
        """Reassign call from failed worker to healthy worker"""
        logger.info("Reassigning call from failed worker", 
                   call_sid=call_sid, failed_worker_id=failed_worker_id)
        
        try:
            # Find new worker
            new_worker = await self._select_worker()
            
            if new_worker:
                await self._assign_call_to_worker(new_worker.worker_id, call_sid)
                
                # Update call assignment
                await self._store_call_assignment(call_sid, new_worker.worker_id)
                
                logger.info("Call reassigned successfully", 
                           call_sid=call_sid, new_worker_id=new_worker.worker_id)
            else:
                logger.error("No available workers for call reassignment", call_sid=call_sid)
                
        except Exception as e:
            logger.error("Failed to reassign call", call_sid=call_sid, error=str(e))
    
    async def _discover_workers(self):
        """Discover existing worker instances"""
        try:
            worker_keys = await self.redis_client.keys("worker:*")
            
            for key in worker_keys:
                worker_data = await self.redis_client.get(key)
                if worker_data:
                    worker_info = json.loads(worker_data)
                    
                    # Skip our own worker
                    if worker_info["worker_id"] == self.worker_id:
                        continue
                    
                    # Reconstruct worker instance
                    worker = WorkerInstance(
                        worker_id=worker_info["worker_id"],
                        instance_id=worker_info["instance_id"],
                        status=WorkerStatus(worker_info["status"]),
                        current_calls=worker_info["current_calls"],
                        max_calls=worker_info["max_calls"],
                        created_at=datetime.fromisoformat(worker_info["created_at"]),
                        last_heartbeat=datetime.fromisoformat(worker_info["last_heartbeat"]),
                        health_score=worker_info.get("health_score", 1.0),
                        cpu_usage=worker_info.get("cpu_usage", 0.0),
                        memory_usage=worker_info.get("memory_usage", 0.0),
                        active_call_sids=set(worker_info.get("active_call_sids", [])),
                        failure_count=worker_info.get("failure_count", 0),
                        recovery_attempts=worker_info.get("recovery_attempts", 0)
                    )
                    
                    self.workers[worker.worker_id] = worker
            
            logger.info("Discovered workers", count=len(self.workers) - 1)  # Exclude self
            
        except Exception as e:
            logger.error("Failed to discover workers", error=str(e))
    
    async def _check_worker_health(self):
        """Check health of all workers"""
        current_time = datetime.utcnow()
        
        for worker_id, worker in list(self.workers.items()):
            # Skip local worker
            if worker_id == self.worker_id:
                continue
            
            # Check heartbeat timeout
            time_since_heartbeat = current_time - worker.last_heartbeat
            if time_since_heartbeat.seconds > self.recovery_config.health_check_interval * 2:
                logger.warning("Worker heartbeat timeout", worker_id=worker_id)
                await self.handle_worker_failure(worker_id, FailureType.TIMEOUT)
    
    async def _evaluate_scaling_needs(self):
        """Evaluate if scaling up or down is needed"""
        active_workers = [
            w for w in self.workers.values() 
            if w.status in [WorkerStatus.READY, WorkerStatus.BUSY, WorkerStatus.OVERLOADED]
        ]
        
        if not active_workers:
            return
        
        # Calculate average load
        total_calls = sum(w.current_calls for w in active_workers)
        total_capacity = sum(w.max_calls for w in active_workers)
        
        if total_capacity == 0:
            return
        
        load_ratio = total_calls / total_capacity
        
        logger.debug("Evaluating scaling", 
                    active_workers=len(active_workers),
                    total_calls=total_calls,
                    total_capacity=total_capacity,
                    load_ratio=load_ratio)
        
        # Scale up if needed
        if (load_ratio > self.load_balancing.scale_up_threshold and
            len(active_workers) < self.load_balancing.max_workers):
            await self._request_scale_up()
        
        # Scale down if needed
        elif (load_ratio < self.load_balancing.scale_down_threshold and
              len(active_workers) > self.load_balancing.min_workers):
            await self._request_scale_down()
    
    async def _request_scale_up(self):
        """Request scaling up (would integrate with orchestrator)"""
        logger.info("Scale-up requested")
        
        # Store scale-up request
        scale_request = {
            "action": "scale_up",
            "timestamp": datetime.utcnow().isoformat(),
            "requested_by": self.worker_id,
            "current_workers": len(self.workers),
            "target_workers": min(len(self.workers) + 1, self.load_balancing.max_workers)
        }
        
        await self.redis_client.lpush("scale_requests", json.dumps(scale_request))
    
    async def _request_scale_down(self):
        """Request scaling down (would integrate with orchestrator)"""
        logger.info("Scale-down requested")
        
        # Find worker with least load for graceful shutdown
        candidate_workers = [
            w for w in self.workers.values()
            if w.worker_id != self.worker_id and w.current_calls == 0
        ]
        
        if candidate_workers:
            target_worker = min(candidate_workers, key=lambda w: w.failure_count)
            
            scale_request = {
                "action": "scale_down",
                "timestamp": datetime.utcnow().isoformat(),
                "requested_by": self.worker_id,
                "target_worker": target_worker.worker_id,
                "current_workers": len(self.workers),
                "target_workers": max(len(self.workers) - 1, self.load_balancing.min_workers)
            }
            
            await self.redis_client.lpush("scale_requests", json.dumps(scale_request))
    
    async def _update_worker_health(self):
        """Update local worker health metrics"""
        if not self.local_worker:
            return
        
        try:
            import psutil
            
            # Get system metrics
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            
            self.local_worker.cpu_usage = cpu_percent
            self.local_worker.memory_usage = memory.percent
            
            # Calculate health score
            cpu_factor = max(0, 1 - (cpu_percent / 100))
            memory_factor = max(0, 1 - (memory.percent / 100))
            load_factor = max(0, 1 - (self.local_worker.current_calls / self.local_worker.max_calls))
            
            self.local_worker.health_score = (cpu_factor + memory_factor + load_factor) / 3
            
        except ImportError:
            # Fallback if psutil not available
            load_factor = max(0, 1 - (self.local_worker.current_calls / self.local_worker.max_calls))
            self.local_worker.health_score = load_factor
    
    async def _verify_worker_health(self, worker: WorkerInstance) -> bool:
        """Verify worker health"""
        # Simple health check - could be more sophisticated
        return worker.health_score >= self.load_balancing.health_threshold
    
    async def _remove_failed_worker(self, worker: WorkerInstance):
        """Remove permanently failed worker"""
        logger.warning("Removing permanently failed worker", worker_id=worker.worker_id)
        
        # Reassign all active calls
        for call_sid in worker.active_call_sids.copy():
            await self._reassign_call(call_sid, worker.worker_id)
        
        # Remove from tracking
        if worker.worker_id in self.workers:
            del self.workers[worker.worker_id]
        
        # Remove from Redis
        await self.redis_client.delete(f"worker:{worker.worker_id}")
    
    async def _store_worker_info(self, worker: WorkerInstance):
        """Store worker information in Redis"""
        worker_data = {
            "worker_id": worker.worker_id,
            "instance_id": worker.instance_id,
            "status": worker.status.value,
            "current_calls": worker.current_calls,
            "max_calls": worker.max_calls,
            "created_at": worker.created_at.isoformat(),
            "last_heartbeat": worker.last_heartbeat.isoformat(),
            "health_score": worker.health_score,
            "cpu_usage": worker.cpu_usage,
            "memory_usage": worker.memory_usage,
            "active_call_sids": list(worker.active_call_sids),
            "failure_count": worker.failure_count,
            "recovery_attempts": worker.recovery_attempts,
            "metadata": worker.metadata
        }
        
        await self.redis_client.setex(
            f"worker:{worker.worker_id}",
            300,  # 5 minute TTL
            json.dumps(worker_data)
        )
    
    async def _store_call_assignment(self, call_sid: str, worker_id: str):
        """Store call assignment"""
        assignment_data = {
            "call_sid": call_sid,
            "worker_id": worker_id,
            "assigned_at": datetime.utcnow().isoformat()
        }
        
        await self.redis_client.setex(
            f"call_assignment:{call_sid}",
            3600,  # 1 hour TTL
            json.dumps(assignment_data)
        )
    
    async def _record_failure(self, worker_id: str, failure_type: FailureType, call_sid: Optional[str]):
        """Record failure for analysis"""
        failure_data = {
            "worker_id": worker_id,
            "failure_type": failure_type.value,
            "call_sid": call_sid,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        await self.redis_client.lpush("worker_failures", json.dumps(failure_data))
        await self.redis_client.ltrim("worker_failures", 0, 999)  # Keep last 1000
    
    async def get_cluster_status(self) -> Dict[str, Any]:
        """Get overall cluster status"""
        active_workers = [
            w for w in self.workers.values()
            if w.status in [WorkerStatus.READY, WorkerStatus.BUSY, WorkerStatus.OVERLOADED]
        ]
        
        total_calls = sum(w.current_calls for w in active_workers)
        total_capacity = sum(w.max_calls for w in active_workers)
        
        return {
            "total_workers": len(self.workers),
            "active_workers": len(active_workers),
            "total_calls": total_calls,
            "total_capacity": total_capacity,
            "utilization_percent": (total_calls / max(total_capacity, 1)) * 100,
            "average_health_score": sum(w.health_score for w in active_workers) / max(len(active_workers), 1),
            "failed_workers": len([w for w in self.workers.values() if w.status == WorkerStatus.FAILED]),
            "load_balancing_strategy": self.load_balancing.strategy,
            "auto_scaling_enabled": self.recovery_config.auto_scale_enabled
        }
