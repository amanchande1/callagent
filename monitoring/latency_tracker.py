"""
End-to-End Latency Tracking and Quality Metrics
Tracks: Caller speech → STT → LLM → TTS → Caller ear
Target: <600ms average round-trip across 100 calls
"""

import asyncio
import time
import logging
from typing import Dict, Optional, List, Any, Tuple
from datetime import datetime, timedelta
import structlog
import json
import statistics
from dataclasses import dataclass, field
from enum import Enum
import uuid

import redis.asyncio as redis
from prometheus_client import Histogram, Counter, Gauge, Summary, REGISTRY, CollectorRegistry
import numpy as np

logger = structlog.get_logger(__name__)


class LatencyStage(Enum):
    """Latency measurement stages"""
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"
    STT_START = "stt_start"
    STT_COMPLETE = "stt_complete"
    LLM_START = "llm_start"
    LLM_COMPLETE = "llm_complete"
    TTS_START = "tts_start"
    TTS_COMPLETE = "tts_complete"
    AUDIO_START = "audio_start"
    AUDIO_COMPLETE = "audio_complete"


@dataclass
class LatencyMeasurement:
    """Individual latency measurement"""
    measurement_id: str
    call_sid: str
    stage: LatencyStage
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CallLatencyMetrics:
    """Complete call latency metrics"""
    call_sid: str
    measurements: List[LatencyMeasurement]
    
    # Calculated metrics
    speech_to_stt_ms: Optional[float] = None
    stt_to_llm_ms: Optional[float] = None
    llm_to_tts_ms: Optional[float] = None
    tts_to_audio_ms: Optional[float] = None
    total_roundtrip_ms: Optional[float] = None
    
    # Quality metrics
    mos_score: Optional[float] = None
    jitter_ms: Optional[float] = None
    packet_loss_percent: Optional[float] = None
    audio_quality_score: Optional[float] = None


@dataclass
class QualityMetrics:
    """Audio quality measurements"""
    call_sid: str
    timestamp: datetime
    mos_score: float  # Mean Opinion Score (1-5)
    jitter_ms: float  # Jitter in milliseconds
    packet_loss_percent: float  # Packet loss percentage
    rtt_ms: float  # Round-trip time
    bitrate_kbps: float  # Audio bitrate
    sample_rate_hz: int  # Audio sample rate
    codec: str  # Audio codec used


class LatencyTracker:
    """Tracks end-to-end latency across the voice pipeline"""
    
    def __init__(self, redis_client: redis.Redis):
        self.redis_client = redis_client
        self.active_measurements: Dict[str, List[LatencyMeasurement]] = {}
        self.quality_measurements: Dict[str, List[QualityMetrics]] = {}
        
        # Use a custom registry to avoid conflicts
        self.registry = CollectorRegistry()
        self._metrics_registered = False
        
        # Prometheus metrics
        self.latency_histogram = Histogram(
            'voice_latency_seconds',
            'Voice pipeline latency by stage',
            ['call_sid', 'stage', 'direction'],
            buckets=[0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 1.0, 2.0, 5.0],
            registry=self.registry
        )
        
        self.roundtrip_latency = Histogram(
            'voice_roundtrip_latency_seconds',
            'Complete roundtrip latency (speech to audio)',
            ['call_sid'],
            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 2.0],
            registry=self.registry
        )
        
        self.quality_metrics = {
            'mos_score': Histogram(
                'voice_mos_score',
                'Mean Opinion Score (1-5)',
                ['call_sid'],
                buckets=[1.0, 2.0, 3.0, 4.0, 4.5, 5.0],
                registry=self.registry
            ),
            'jitter': Histogram(
                'voice_jitter_ms',
                'Voice jitter in milliseconds',
                ['call_sid'],
                buckets=[1, 5, 10, 20, 50, 100],
                registry=self.registry
            ),
            'packet_loss': Histogram(
                'voice_packet_loss_percent',
                'Packet loss percentage',
                ['call_sid'],
                buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
                registry=self.registry
            )
        }
        
        self.failed_calls_counter = Counter(
            'failed_call_setup_total',
            'Failed call setup attempts',
            ['failure_reason', 'stage'],
            registry=self.registry
        )
        
        self.response_time_summary = Summary(
            'agent_response_time_seconds',
            'Agent response time percentiles',
            registry=self.registry
        )
        
        logger.info("Latency tracker initialized")
    
    async def start_measurement(self, call_sid: str, stage: LatencyStage, 
                               metadata: Optional[Dict[str, Any]] = None) -> str:
        """Start a latency measurement"""
        measurement_id = str(uuid.uuid4())
        timestamp = time.time()
        
        measurement = LatencyMeasurement(
            measurement_id=measurement_id,
            call_sid=call_sid,
            stage=stage,
            timestamp=timestamp,
            metadata=metadata or {}
        )
        
        # Store measurement
        if call_sid not in self.active_measurements:
            self.active_measurements[call_sid] = []
        
        self.active_measurements[call_sid].append(measurement)
        
        logger.debug("Started latency measurement", 
                    call_sid=call_sid, stage=stage.value, measurement_id=measurement_id)
        
        return measurement_id
    
    async def end_measurement(self, call_sid: str, stage: LatencyStage, 
                             measurement_id: Optional[str] = None) -> Optional[float]:
        """End a latency measurement and calculate duration"""
        end_timestamp = time.time()
        
        if call_sid not in self.active_measurements:
            logger.warning("No measurements found for call", call_sid=call_sid)
            return None
        
        measurements = self.active_measurements[call_sid]
        
        # Find the corresponding start measurement
        start_measurement = None
        for measurement in reversed(measurements):
            if (measurement.stage == stage and 
                (measurement_id is None or measurement.measurement_id == measurement_id)):
                start_measurement = measurement
                break
        
        if not start_measurement:
            logger.warning("No matching start measurement found", 
                          call_sid=call_sid, stage=stage.value)
            return None
        
        # Calculate duration
        duration_seconds = end_timestamp - start_measurement.timestamp
        duration_ms = duration_seconds * 1000
        
        # Record in Prometheus
        self.latency_histogram.labels(
            call_sid=call_sid,
            stage=stage.value,
            direction="processing"
        ).observe(duration_seconds)
        
        # Store in Redis for analysis
        await self._store_latency_measurement(call_sid, stage, duration_ms, start_measurement.metadata)
        
        logger.debug("Completed latency measurement", 
                    call_sid=call_sid, stage=stage.value, duration_ms=duration_ms)
        
        return duration_ms
    
    async def measure_roundtrip_latency(self, call_sid: str) -> Optional[CallLatencyMetrics]:
        """Calculate complete roundtrip latency for a call"""
        if call_sid not in self.active_measurements:
            return None
        
        measurements = self.active_measurements[call_sid]
        
        # Find key timestamps
        timestamps = {}
        for measurement in measurements:
            stage = measurement.stage
            if stage not in timestamps or measurement.timestamp < timestamps[stage]:
                timestamps[stage] = measurement.timestamp
        
        # Calculate stage durations
        metrics = CallLatencyMetrics(
            call_sid=call_sid,
            measurements=measurements.copy()
        )
        
        try:
            # Speech to STT
            if (LatencyStage.SPEECH_END in timestamps and 
                LatencyStage.STT_COMPLETE in timestamps):
                metrics.speech_to_stt_ms = (
                    timestamps[LatencyStage.STT_COMPLETE] - 
                    timestamps[LatencyStage.SPEECH_END]
                ) * 1000
            
            # STT to LLM
            if (LatencyStage.STT_COMPLETE in timestamps and 
                LatencyStage.LLM_COMPLETE in timestamps):
                metrics.stt_to_llm_ms = (
                    timestamps[LatencyStage.LLM_COMPLETE] - 
                    timestamps[LatencyStage.STT_COMPLETE]
                ) * 1000
            
            # LLM to TTS
            if (LatencyStage.LLM_COMPLETE in timestamps and 
                LatencyStage.TTS_COMPLETE in timestamps):
                metrics.llm_to_tts_ms = (
                    timestamps[LatencyStage.TTS_COMPLETE] - 
                    timestamps[LatencyStage.LLM_COMPLETE]
                ) * 1000
            
            # TTS to Audio
            if (LatencyStage.TTS_COMPLETE in timestamps and 
                LatencyStage.AUDIO_COMPLETE in timestamps):
                metrics.tts_to_audio_ms = (
                    timestamps[LatencyStage.AUDIO_COMPLETE] - 
                    timestamps[LatencyStage.TTS_COMPLETE]
                ) * 1000
            
            # Total roundtrip
            if (LatencyStage.SPEECH_END in timestamps and 
                LatencyStage.AUDIO_COMPLETE in timestamps):
                metrics.total_roundtrip_ms = (
                    timestamps[LatencyStage.AUDIO_COMPLETE] - 
                    timestamps[LatencyStage.SPEECH_END]
                ) * 1000
                
                # Record roundtrip latency
                self.roundtrip_latency.labels(call_sid=call_sid).observe(
                    metrics.total_roundtrip_ms / 1000
                )
            
            # Store complete metrics
            await self._store_call_metrics(metrics)
            
            logger.info("Calculated roundtrip latency", 
                       call_sid=call_sid, 
                       total_ms=metrics.total_roundtrip_ms)
            
            return metrics
            
        except Exception as e:
            logger.error("Error calculating roundtrip latency", 
                        call_sid=call_sid, error=str(e))
            return None
    
    async def record_quality_metrics(self, call_sid: str, mos_score: float, 
                                   jitter_ms: float, packet_loss_percent: float,
                                   rtt_ms: float = 0.0, bitrate_kbps: float = 64.0,
                                   sample_rate_hz: int = 16000, codec: str = "opus"):
        """Record audio quality metrics"""
        quality = QualityMetrics(
            call_sid=call_sid,
            timestamp=datetime.utcnow(),
            mos_score=mos_score,
            jitter_ms=jitter_ms,
            packet_loss_percent=packet_loss_percent,
            rtt_ms=rtt_ms,
            bitrate_kbps=bitrate_kbps,
            sample_rate_hz=sample_rate_hz,
            codec=codec
        )
        
        # Store quality measurement
        if call_sid not in self.quality_measurements:
            self.quality_measurements[call_sid] = []
        
        self.quality_measurements[call_sid].append(quality)
        
        # Record in Prometheus
        self.quality_metrics['mos_score'].labels(call_sid=call_sid).observe(mos_score)
        self.quality_metrics['jitter'].labels(call_sid=call_sid).observe(jitter_ms)
        self.quality_metrics['packet_loss'].labels(call_sid=call_sid).observe(packet_loss_percent)
        
        # Store in Redis
        await self._store_quality_metrics(quality)
        
        logger.info("Recorded quality metrics", 
                   call_sid=call_sid, mos_score=mos_score, 
                   jitter_ms=jitter_ms, packet_loss_percent=packet_loss_percent)
    
    async def record_failed_call_setup(self, call_sid: str, failure_reason: str, stage: str):
        """Record failed call setup"""
        self.failed_calls_counter.labels(
            failure_reason=failure_reason,
            stage=stage
        ).inc()
        
        # Store failure details
        failure_data = {
            "call_sid": call_sid,
            "failure_reason": failure_reason,
            "stage": stage,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        await self.redis_client.lpush("failed_call_setups", json.dumps(failure_data))
        await self.redis_client.ltrim("failed_call_setups", 0, 999)  # Keep last 1000
        
        logger.error("Call setup failed", 
                    call_sid=call_sid, failure_reason=failure_reason, stage=stage)
    
    async def record_agent_response_time(self, response_time_seconds: float):
        """Record agent response time"""
        self.response_time_summary.observe(response_time_seconds)
    
    async def get_latency_statistics(self, time_window_minutes: int = 60) -> Dict[str, Any]:
        """Get latency statistics for the specified time window"""
        try:
            # Get recent measurements from Redis
            cutoff_time = datetime.utcnow() - timedelta(minutes=time_window_minutes)
            
            # Retrieve latency data
            latency_keys = await self.redis_client.keys("latency:*")
            latency_data = []
            
            for key in latency_keys:
                data = await self.redis_client.get(key)
                if data:
                    measurement = json.loads(data)
                    measurement_time = datetime.fromisoformat(measurement["timestamp"])
                    if measurement_time >= cutoff_time:
                        latency_data.append(measurement)
            
            # Calculate statistics
            if not latency_data:
                return {"error": "No latency data available"}
            
            roundtrip_times = [
                m["total_roundtrip_ms"] for m in latency_data 
                if m.get("total_roundtrip_ms") is not None
            ]
            
            stats = {}
            
            if roundtrip_times:
                stats["roundtrip_latency"] = {
                    "count": len(roundtrip_times),
                    "average_ms": statistics.mean(roundtrip_times),
                    "median_ms": statistics.median(roundtrip_times),
                    "p95_ms": np.percentile(roundtrip_times, 95),
                    "p99_ms": np.percentile(roundtrip_times, 99),
                    "min_ms": min(roundtrip_times),
                    "max_ms": max(roundtrip_times),
                    "under_600ms_percent": len([t for t in roundtrip_times if t < 600]) / len(roundtrip_times) * 100
                }
            
            # Stage-specific latencies
            for stage in ["speech_to_stt_ms", "stt_to_llm_ms", "llm_to_tts_ms", "tts_to_audio_ms"]:
                stage_times = [
                    m[stage] for m in latency_data 
                    if m.get(stage) is not None
                ]
                
                if stage_times:
                    stats[stage.replace("_ms", "")] = {
                        "average_ms": statistics.mean(stage_times),
                        "p95_ms": np.percentile(stage_times, 95),
                        "max_ms": max(stage_times)
                    }
            
            return stats
            
        except Exception as e:
            logger.error("Error calculating latency statistics", error=str(e))
            return {"error": str(e)}
    
    async def get_quality_statistics(self, time_window_minutes: int = 60) -> Dict[str, Any]:
        """Get quality statistics for the specified time window"""
        try:
            # Get recent quality measurements
            cutoff_time = datetime.utcnow() - timedelta(minutes=time_window_minutes)
            
            quality_keys = await self.redis_client.keys("quality:*")
            quality_data = []
            
            for key in quality_keys:
                data = await self.redis_client.get(key)
                if data:
                    measurement = json.loads(data)
                    measurement_time = datetime.fromisoformat(measurement["timestamp"])
                    if measurement_time >= cutoff_time:
                        quality_data.append(measurement)
            
            if not quality_data:
                return {"error": "No quality data available"}
            
            # Calculate quality statistics
            mos_scores = [q["mos_score"] for q in quality_data]
            jitter_values = [q["jitter_ms"] for q in quality_data]
            packet_loss_values = [q["packet_loss_percent"] for q in quality_data]
            
            stats = {
                "mos_score": {
                    "average": statistics.mean(mos_scores),
                    "median": statistics.median(mos_scores),
                    "min": min(mos_scores),
                    "max": max(mos_scores),
                    "good_quality_percent": len([s for s in mos_scores if s >= 4.0]) / len(mos_scores) * 100
                },
                "jitter": {
                    "average_ms": statistics.mean(jitter_values),
                    "p95_ms": np.percentile(jitter_values, 95),
                    "max_ms": max(jitter_values)
                },
                "packet_loss": {
                    "average_percent": statistics.mean(packet_loss_values),
                    "p95_percent": np.percentile(packet_loss_values, 95),
                    "max_percent": max(packet_loss_values),
                    "low_loss_percent": len([p for p in packet_loss_values if p < 1.0]) / len(packet_loss_values) * 100
                },
                "total_calls": len(quality_data)
            }
            
            return stats
            
        except Exception as e:
            logger.error("Error calculating quality statistics", error=str(e))
            return {"error": str(e)}
    
    async def cleanup_call_measurements(self, call_sid: str):
        """Clean up measurements for a completed call"""
        if call_sid in self.active_measurements:
            del self.active_measurements[call_sid]
        
        if call_sid in self.quality_measurements:
            del self.quality_measurements[call_sid]
        
        logger.debug("Cleaned up measurements for call", call_sid=call_sid)
    
    async def _store_latency_measurement(self, call_sid: str, stage: LatencyStage, 
                                       duration_ms: float, metadata: Dict[str, Any]):
        """Store latency measurement in Redis"""
        measurement_data = {
            "call_sid": call_sid,
            "stage": stage.value,
            "duration_ms": duration_ms,
            "timestamp": datetime.utcnow().isoformat(),
            "metadata": metadata
        }
        
        key = f"latency:{call_sid}:{stage.value}:{int(time.time())}"
        await self.redis_client.setex(key, 3600, json.dumps(measurement_data))  # 1 hour TTL
    
    async def _store_call_metrics(self, metrics: CallLatencyMetrics):
        """Store complete call metrics in Redis"""
        metrics_data = {
            "call_sid": metrics.call_sid,
            "speech_to_stt_ms": metrics.speech_to_stt_ms,
            "stt_to_llm_ms": metrics.stt_to_llm_ms,
            "llm_to_tts_ms": metrics.llm_to_tts_ms,
            "tts_to_audio_ms": metrics.tts_to_audio_ms,
            "total_roundtrip_ms": metrics.total_roundtrip_ms,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        key = f"call_metrics:{metrics.call_sid}"
        await self.redis_client.setex(key, 86400, json.dumps(metrics_data))  # 24 hour TTL
    
    async def _store_quality_metrics(self, quality: QualityMetrics):
        """Store quality metrics in Redis"""
        quality_data = {
            "call_sid": quality.call_sid,
            "timestamp": quality.timestamp.isoformat(),
            "mos_score": quality.mos_score,
            "jitter_ms": quality.jitter_ms,
            "packet_loss_percent": quality.packet_loss_percent,
            "rtt_ms": quality.rtt_ms,
            "bitrate_kbps": quality.bitrate_kbps,
            "sample_rate_hz": quality.sample_rate_hz,
            "codec": quality.codec
        }
        
        key = f"quality:{quality.call_sid}:{int(time.time())}"
        await self.redis_client.setex(key, 86400, json.dumps(quality_data))  # 24 hour TTL
