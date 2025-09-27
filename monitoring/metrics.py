"""
Metrics and Monitoring System
Comprehensive monitoring for the voice AI agent system
"""

import asyncio
import logging
from typing import Dict, Optional, List, Any
from datetime import datetime, timedelta
import structlog
import json
from dataclasses import dataclass
from enum import Enum
import time

import redis.asyncio as redis
from prometheus_client import (
    Counter, Histogram, Gauge, Info, 
    CollectorRegistry, generate_latest
)

logger = structlog.get_logger(__name__)


class MetricType(Enum):
    """Metric type enumeration"""
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    INFO = "info"


@dataclass
class MetricData:
    """Metric data structure"""
    name: str
    value: float
    labels: Dict[str, str]
    timestamp: datetime
    metric_type: MetricType


class MetricsCollector:
    """Collects and manages system metrics"""
    
    def __init__(self, redis_client: redis.Redis):
        """Initialize metrics collector"""
        self.redis_client = redis_client
        self.registry = CollectorRegistry()
        
        # Initialize Prometheus metrics
        self._init_prometheus_metrics()
        
        # Metrics storage
        self.metrics_cache: Dict[str, Any] = {}
        self.collection_task: Optional[asyncio.Task] = None
        self.is_running = False
        
        logger.info("Metrics collector initialized")
    
    def _init_prometheus_metrics(self):
        """Initialize Prometheus metrics"""
        # Call metrics
        self.call_total = Counter(
            'voice_calls_total',
            'Total number of voice calls',
            ['status', 'direction', 'source'],
            registry=self.registry
        )
        
        self.call_duration = Histogram(
            'call_duration_seconds',
            'Call duration in seconds',
            ['outcome'],
            registry=self.registry
        )
        
        self.active_calls = Gauge(
            'active_calls_current',
            'Current number of active calls',
            registry=self.registry
        )
        
        # Agent metrics
        self.agent_response_time = Histogram(
            'agent_response_time_seconds',
            'Agent response time in seconds',
            ['agent_type'],
            registry=self.registry
        )
        
        self.active_agents = Gauge(
            'active_agents_current',
            'Current number of active AI agents',
            registry=self.registry
        )
        
        self.conversation_turns = Histogram(
            'conversation_turns_total',
            'Number of conversation turns per call',
            ['outcome'],
            registry=self.registry
        )
        
        # System metrics
        self.cpu_usage = Gauge(
            'system_cpu_usage_percent',
            'System CPU usage percentage',
            registry=self.registry
        )
        
        self.memory_usage = Gauge(
            'system_memory_usage_bytes',
            'System memory usage in bytes',
            registry=self.registry
        )
        
        # LiveKit metrics
        self.livekit_rooms = Gauge(
            'livekit_rooms_current',
            'Current number of LiveKit rooms',
            registry=self.registry
        )
        
        self.livekit_participants = Gauge(
            'livekit_participants_current',
            'Current number of LiveKit participants',
            registry=self.registry
        )
        
        # Error metrics
        self.errors_total = Counter(
            'errors_total',
            'Total number of errors',
            ['component', 'error_type'],
            registry=self.registry
        )
        
        # Quality metrics
        self.audio_quality = Histogram(
            'audio_quality_score',
            'Audio quality score (0-100)',
            ['direction'],
            registry=self.registry
        )
        
        self.speech_recognition_accuracy = Histogram(
            'speech_recognition_accuracy',
            'Speech recognition accuracy percentage',
            registry=self.registry
        )
        
        # Business metrics
        self.customer_satisfaction = Histogram(
            'customer_satisfaction_score',
            'Customer satisfaction score (1-5)',
            registry=self.registry
        )
        
        self.call_resolution_rate = Gauge(
            'call_resolution_rate_percent',
            'Percentage of calls resolved by AI',
            registry=self.registry
        )
    
    async def start_collection(self):
        """Start metrics collection"""
        logger.info("Starting metrics collection")
        
        self.is_running = True
        self.collection_task = asyncio.create_task(self._collection_loop())
        
        logger.info("Metrics collection started")
    
    async def stop_collection(self):
        """Stop metrics collection"""
        logger.info("Stopping metrics collection")
        
        self.is_running = False
        
        if self.collection_task:
            self.collection_task.cancel()
            try:
                await self.collection_task
            except asyncio.CancelledError:
                pass
        
        logger.info("Metrics collection stopped")
    
    async def _collection_loop(self):
        """Main metrics collection loop"""
        logger.info("Metrics collection loop started")
        
        while self.is_running:
            try:
                await asyncio.sleep(30)  # Collect every 30 seconds
                
                # Collect system metrics
                await self._collect_system_metrics()
                
                # Store metrics in Redis
                await self._store_metrics_snapshot()
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in metrics collection", error=str(e))
        
        logger.info("Metrics collection loop ended")
    
    async def _collect_system_metrics(self):
        """Collect system-level metrics"""
        try:
            import psutil
            
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            self.cpu_usage.set(cpu_percent)
            
            # Memory usage
            memory = psutil.virtual_memory()
            self.memory_usage.set(memory.used)
            
            # Store in cache
            self.metrics_cache['system'] = {
                'cpu_percent': cpu_percent,
                'memory_used': memory.used,
                'memory_total': memory.total,
                'memory_percent': memory.percent,
                'timestamp': datetime.utcnow().isoformat()
            }
            
        except ImportError:
            logger.warning("psutil not available, skipping system metrics")
        except Exception as e:
            logger.error("Failed to collect system metrics", error=str(e))
    
    async def _store_metrics_snapshot(self):
        """Store current metrics snapshot in Redis"""
        try:
            snapshot = {
                'timestamp': datetime.utcnow().isoformat(),
                'metrics': self.metrics_cache.copy(),
                'prometheus_data': generate_latest(self.registry).decode('utf-8')
            }
            
            # Store with 1 hour expiration
            await self.redis_client.setex(
                f"metrics_snapshot:{int(time.time())}",
                3600,
                json.dumps(snapshot, default=str)
            )
            
        except Exception as e:
            logger.error("Failed to store metrics snapshot", error=str(e))
    
    async def increment_counter(self, metric_name: str, labels: Optional[Dict[str, str]] = None):
        """Increment a counter metric"""
        try:
            if hasattr(self, metric_name):
                metric = getattr(self, metric_name)
                if labels:
                    metric.labels(**labels).inc()
                else:
                    metric.inc()
            
            # Store in Redis for real-time tracking
            await self._store_metric_update(metric_name, 1, labels, MetricType.COUNTER)
            
        except Exception as e:
            logger.error("Failed to increment counter", metric=metric_name, error=str(e))
    
    async def decrement_counter(self, metric_name: str, labels: Optional[Dict[str, str]] = None):
        """Decrement a gauge metric (for counters that can go down)"""
        try:
            if hasattr(self, metric_name):
                metric = getattr(self, metric_name)
                if hasattr(metric, 'dec'):
                    if labels:
                        metric.labels(**labels).dec()
                    else:
                        metric.dec()
            
            await self._store_metric_update(metric_name, -1, labels, MetricType.GAUGE)
            
        except Exception as e:
            logger.error("Failed to decrement counter", metric=metric_name, error=str(e))
    
    async def set_gauge(self, metric_name: str, value: float, labels: Optional[Dict[str, str]] = None):
        """Set a gauge metric value"""
        try:
            if hasattr(self, metric_name):
                metric = getattr(self, metric_name)
                if labels:
                    metric.labels(**labels).set(value)
                else:
                    metric.set(value)
            
            await self._store_metric_update(metric_name, value, labels, MetricType.GAUGE)
            
        except Exception as e:
            logger.error("Failed to set gauge", metric=metric_name, error=str(e))
    
    async def observe_histogram(self, metric_name: str, value: float, labels: Optional[Dict[str, str]] = None):
        """Observe a value for a histogram metric"""
        try:
            if hasattr(self, metric_name):
                metric = getattr(self, metric_name)
                if labels:
                    metric.labels(**labels).observe(value)
                else:
                    metric.observe(value)
            
            await self._store_metric_update(metric_name, value, labels, MetricType.HISTOGRAM)
            
        except Exception as e:
            logger.error("Failed to observe histogram", metric=metric_name, error=str(e))
    
    async def _store_metric_update(self, metric_name: str, value: float, 
                                 labels: Optional[Dict[str, str]], metric_type: MetricType):
        """Store metric update in Redis"""
        try:
            metric_data = MetricData(
                name=metric_name,
                value=value,
                labels=labels or {},
                timestamp=datetime.utcnow(),
                metric_type=metric_type
            )
            
            # Store in Redis list for real-time updates
            await self.redis_client.lpush(
                "metrics_updates",
                json.dumps({
                    'name': metric_data.name,
                    'value': metric_data.value,
                    'labels': metric_data.labels,
                    'timestamp': metric_data.timestamp.isoformat(),
                    'type': metric_data.metric_type.value
                })
            )
            
            # Keep only last 1000 updates
            await self.redis_client.ltrim("metrics_updates", 0, 999)
            
        except Exception as e:
            logger.error("Failed to store metric update", error=str(e))
    
    async def record_call_started(self, call_sid: str, direction: str, source: str):
        """Record call start metrics"""
        await self.increment_counter('call_total', {
            'status': 'started',
            'direction': direction,
            'source': source
        })
        
        # Update active calls gauge
        current_active = await self.redis_client.incr("active_calls_count")
        await self.set_gauge('active_calls', float(current_active))
        
        logger.info("Call started recorded", call_sid=call_sid, direction=direction)
    
    async def record_call_ended(self, call_sid: str, duration: float, outcome: str):
        """Record call end metrics"""
        await self.increment_counter('call_total', {'status': 'ended'})
        await self.observe_histogram('call_duration', duration, {'outcome': outcome})
        
        # Update active calls gauge
        current_active = await self.redis_client.decr("active_calls_count")
        await self.set_gauge('active_calls', float(max(0, current_active)))
        
        logger.info("Call ended recorded", call_sid=call_sid, duration=duration, outcome=outcome)
    
    async def record_agent_response(self, agent_id: str, response_time: float, agent_type: str = "voice"):
        """Record agent response time"""
        await self.observe_histogram('agent_response_time', response_time, {
            'agent_type': agent_type
        })
        
        logger.debug("Agent response recorded", agent_id=agent_id, response_time=response_time)
    
    async def record_error(self, component: str, error_type: str, error_message: str):
        """Record system error"""
        await self.increment_counter('errors_total', {
            'component': component,
            'error_type': error_type
        })
        
        # Store error details in Redis
        error_data = {
            'component': component,
            'error_type': error_type,
            'message': error_message,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        await self.redis_client.lpush("error_log", json.dumps(error_data))
        await self.redis_client.ltrim("error_log", 0, 499)  # Keep last 500 errors
        
        logger.error("Error recorded", component=component, error_type=error_type)
    
    async def record_audio_quality(self, call_sid: str, quality_score: float, direction: str):
        """Record audio quality metrics"""
        await self.observe_histogram('audio_quality', quality_score, {
            'direction': direction
        })
        
        logger.debug("Audio quality recorded", call_sid=call_sid, 
                    quality_score=quality_score, direction=direction)
    
    async def record_customer_satisfaction(self, call_sid: str, score: int):
        """Record customer satisfaction score"""
        await self.observe_histogram('customer_satisfaction_score', float(score))
        
        logger.info("Customer satisfaction recorded", call_sid=call_sid, score=score)
    
    async def get_summary(self) -> Dict[str, Any]:
        """Get metrics summary"""
        try:
            # Get current active counts
            active_calls = await self.redis_client.get("active_calls_count") or "0"
            
            # Get recent errors
            recent_errors = await self.redis_client.lrange("error_log", 0, 9)
            error_list = []
            for error in recent_errors:
                try:
                    error_list.append(json.loads(error))
                except:
                    continue
            
            # Get system metrics
            system_metrics = self.metrics_cache.get('system', {})
            
            summary = {
                'timestamp': datetime.utcnow().isoformat(),
                'active_calls': int(active_calls),
                'system': system_metrics,
                'recent_errors': error_list,
                'prometheus_endpoint': '/metrics'
            }
            
            return summary
            
        except Exception as e:
            logger.error("Failed to get metrics summary", error=str(e))
            return {'error': str(e)}
    
    async def get_prometheus_metrics(self) -> str:
        """Get Prometheus formatted metrics"""
        try:
            return generate_latest(self.registry).decode('utf-8')
        except Exception as e:
            logger.error("Failed to generate Prometheus metrics", error=str(e))
            return f"# Error generating metrics: {str(e)}\n"
    
    async def health_check(self) -> Dict[str, Any]:
        """Health check for metrics system"""
        try:
            # Test Redis connection
            await self.redis_client.ping()
            
            # Check if collection is running
            collection_healthy = self.is_running and (
                self.collection_task is None or not self.collection_task.done()
            )
            
            return {
                'status': 'healthy' if collection_healthy else 'unhealthy',
                'redis_connected': True,
                'collection_running': collection_healthy,
                'last_update': self.metrics_cache.get('system', {}).get('timestamp', 'never')
            }
            
        except Exception as e:
            logger.error("Metrics health check failed", error=str(e))
            return {
                'status': 'unhealthy',
                'error': str(e)
            }
