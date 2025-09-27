"""
Production-ready Voice AI Agent System
Handles 100+ concurrent PSTN calls with real-time responsiveness
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Dict, Optional, List
import structlog
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn
from pydantic import BaseModel, Field
import redis.asyncio as redis
from prometheus_client import Counter, Histogram, Gauge, start_http_server

from agents.voice_agent_manager import VoiceAgentManager
from agents.conversational_agent import ConversationalAgent
from telephony.sip_handler import SipHandler
from telephony.twilio_integration import TwilioIntegration
from media.livekit_manager import LiveKitManager
from monitoring.metrics import MetricsCollector
from monitoring.latency_tracker import LatencyTracker
from scalability.worker_manager import WorkerManager
from knowledge.knowledge_base import KnowledgeBase
from config.settings import Settings

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)

# Global metrics
call_counter = Counter('voice_calls_total', 'Total number of voice calls', ['status'])
call_duration = Histogram('call_duration_seconds', 'Call duration in seconds')
active_calls = Gauge('active_calls', 'Number of currently active calls')
agent_response_time = Histogram('agent_response_time_seconds', 'Agent response time')

class CallRequest(BaseModel):
    """Request model for incoming calls"""
    call_sid: str = Field(..., description="Unique call identifier")
    from_number: str = Field(..., description="Caller's phone number")
    to_number: str = Field(..., description="Called phone number")
    direction: str = Field(..., description="Call direction (inbound/outbound)")
    call_status: str = Field(..., description="Current call status")

class CallResponse(BaseModel):
    """Response model for call operations"""
    success: bool
    message: str
    call_sid: Optional[str] = None
    session_id: Optional[str] = None

# Global components
settings = Settings()
voice_agent_manager: Optional[VoiceAgentManager] = None
sip_handler: Optional[SipHandler] = None
twilio_integration: Optional[TwilioIntegration] = None
livekit_manager: Optional[LiveKitManager] = None
metrics_collector: Optional[MetricsCollector] = None
latency_tracker: Optional[LatencyTracker] = None
worker_manager: Optional[WorkerManager] = None
knowledge_base: Optional[KnowledgeBase] = None
redis_client: Optional[redis.Redis] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    global voice_agent_manager, sip_handler, twilio_integration
    global livekit_manager, metrics_collector, latency_tracker
    global worker_manager, knowledge_base, redis_client
    
    logger.info("Starting Voice AI Agent System...")
    
    try:
        # Initialize Redis connection
        redis_client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            decode_responses=True
        )
        await redis_client.ping()
        logger.info("Redis connection established")
        
        # Initialize metrics collector
        metrics_collector = MetricsCollector(redis_client)
        
        # Initialize latency tracker
        latency_tracker = LatencyTracker(redis_client)
        await latency_tracker.start_collection()
        logger.info("Latency tracker initialized")
        
        # Initialize worker manager
        worker_manager = WorkerManager(redis_client, settings)
        await worker_manager.start()
        logger.info("Worker manager started")
        
        # Initialize knowledge base
        knowledge_base = KnowledgeBase(redis_client, settings)
        logger.info("Knowledge base initialized")
        
        # Start Prometheus metrics server
        start_http_server(settings.metrics_port)
        logger.info(f"Metrics server started on port {settings.metrics_port}")
        
        # Initialize LiveKit manager
        livekit_manager = LiveKitManager(
            api_key=settings.livekit_api_key,
            api_secret=settings.livekit_api_secret,
            url=settings.livekit_url
        )
        await livekit_manager.initialize()
        logger.info("LiveKit manager initialized")
        
        # Initialize Twilio integration
        twilio_integration = TwilioIntegration(
            account_sid=settings.twilio_account_sid,
            auth_token=settings.twilio_auth_token,
            livekit_manager=livekit_manager
        )
        logger.info("Twilio integration initialized")
        
        # Initialize SIP handler
        sip_handler = SipHandler(
            livekit_manager=livekit_manager,
            metrics_collector=metrics_collector
        )
        await sip_handler.start()
        logger.info("SIP handler started")
        
        # Initialize voice agent manager with enhanced features
        voice_agent_manager = VoiceAgentManager(
            livekit_manager=livekit_manager,
            redis_client=redis_client,
            metrics_collector=metrics_collector,
            latency_tracker=latency_tracker,
            worker_manager=worker_manager,
            knowledge_base=knowledge_base,
            max_concurrent_calls=settings.max_concurrent_calls
        )
        await voice_agent_manager.start()
        logger.info("Voice agent manager started")
        
        logger.info("✅ Voice AI Agent System started successfully")
        yield
        
    except Exception as e:
        logger.error("Failed to start system", error=str(e))
        raise
    
    finally:
        # Cleanup
        logger.info("Shutting down Voice AI Agent System...")
        
        if voice_agent_manager:
            await voice_agent_manager.stop()
        
        if worker_manager:
            await worker_manager.stop()
        
        if latency_tracker:
            await latency_tracker.stop_collection()
        
        if sip_handler:
            await sip_handler.stop()
            
        if livekit_manager:
            await livekit_manager.cleanup()
            
        if redis_client:
            await redis_client.close()
            
        logger.info("✅ Voice AI Agent System shutdown complete")

# Create FastAPI app
app = FastAPI(
    title="Voice AI Agent System",
    description="Production-ready voice AI agent system for 100+ concurrent PSTN calls",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def serve_demo():
    """Serve the demo frontend"""
    return FileResponse('static/index.html')

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check Redis connection
        if redis_client:
            await redis_client.ping()
        
        # Check active components
        components_status = {
            "voice_agent_manager": voice_agent_manager is not None and voice_agent_manager.is_running,
            "sip_handler": sip_handler is not None and sip_handler.is_running,
            "livekit_manager": livekit_manager is not None and livekit_manager.is_connected,
            "redis": redis_client is not None
        }
        
        all_healthy = all(components_status.values())
        
        return {
            "status": "healthy" if all_healthy else "degraded",
            "components": components_status,
            "active_calls": active_calls._value._value if active_calls else 0,
            "timestamp": asyncio.get_event_loop().time()
        }
        
    except Exception as e:
        logger.error("Health check failed", error=str(e))
        raise HTTPException(status_code=503, detail="Service unavailable")

@app.post("/calls/incoming", response_model=CallResponse)
async def handle_incoming_call(call_request: CallRequest, background_tasks: BackgroundTasks):
    """Handle incoming PSTN call"""
    logger.info("Incoming call received", call_sid=call_request.call_sid, 
                from_number=call_request.from_number)
    
    try:
        if not voice_agent_manager:
            raise HTTPException(status_code=503, detail="Voice agent manager not available")
        
        # Create LiveKit room for the call
        session_id = await livekit_manager.create_call_session(call_request.call_sid)
        
        # Start voice agent for this call
        background_tasks.add_task(
            voice_agent_manager.handle_call,
            call_request.call_sid,
            session_id,
            call_request.from_number,
            call_request.to_number
        )
        
        # Update metrics
        call_counter.labels(status='incoming').inc()
        active_calls.inc()
        
        logger.info("Call session created", call_sid=call_request.call_sid, 
                   session_id=session_id)
        
        return CallResponse(
            success=True,
            message="Call session created successfully",
            call_sid=call_request.call_sid,
            session_id=session_id
        )
        
    except Exception as e:
        logger.error("Failed to handle incoming call", call_sid=call_request.call_sid, 
                    error=str(e))
        call_counter.labels(status='failed').inc()
        raise HTTPException(status_code=500, detail=f"Failed to handle call: {str(e)}")

@app.post("/calls/{call_sid}/end")
async def end_call(call_sid: str):
    """End an active call"""
    logger.info("Ending call", call_sid=call_sid)
    
    try:
        if not voice_agent_manager:
            raise HTTPException(status_code=503, detail="Voice agent manager not available")
        
        await voice_agent_manager.end_call(call_sid)
        active_calls.dec()
        call_counter.labels(status='ended').inc()
        
        logger.info("Call ended successfully", call_sid=call_sid)
        
        return CallResponse(
            success=True,
            message="Call ended successfully",
            call_sid=call_sid
        )
        
    except Exception as e:
        logger.error("Failed to end call", call_sid=call_sid, error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to end call: {str(e)}")

@app.get("/calls/active")
async def get_active_calls():
    """Get list of active calls"""
    try:
        if not voice_agent_manager:
            return {"active_calls": []}
        
        active_call_list = await voice_agent_manager.get_active_calls()
        
        return {
            "active_calls": active_call_list,
            "count": len(active_call_list)
        }
        
    except Exception as e:
        logger.error("Failed to get active calls", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve active calls")

@app.get("/metrics/summary")
async def get_metrics_summary():
    """Get system metrics summary"""
    try:
        if not metrics_collector:
            return {"error": "Metrics collector not available"}
        
        summary = await metrics_collector.get_summary()
        return summary
        
    except Exception as e:
        logger.error("Failed to get metrics", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve metrics")

@app.post("/twilio/voice/webhook")
async def twilio_voice_webhook(request: dict):
    """Twilio voice webhook handler"""
    logger.info("Twilio webhook received", data=request)
    
    try:
        if not twilio_integration:
            raise HTTPException(status_code=503, detail="Twilio integration not available")
        
        response = await twilio_integration.handle_webhook(request)
        return response
        
    except Exception as e:
        logger.error("Failed to handle Twilio webhook", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to handle webhook")

@app.get("/latency/stats")
async def get_latency_statistics(time_window: int = 60):
    """Get latency statistics for specified time window (minutes)"""
    try:
        if not latency_tracker:
            raise HTTPException(status_code=503, detail="Latency tracker not available")
        
        stats = await latency_tracker.get_latency_statistics(time_window)
        return stats
        
    except Exception as e:
        logger.error("Failed to get latency statistics", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve latency statistics")

@app.get("/quality/stats")
async def get_quality_statistics(time_window: int = 60):
    """Get quality statistics (MOS, jitter, packet loss) for specified time window"""
    try:
        if not latency_tracker:
            raise HTTPException(status_code=503, detail="Latency tracker not available")
        
        stats = await latency_tracker.get_quality_statistics(time_window)
        return stats
        
    except Exception as e:
        logger.error("Failed to get quality statistics", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve quality statistics")

@app.get("/cluster/status")
async def get_cluster_status():
    """Get cluster scaling and worker status"""
    try:
        if not worker_manager:
            raise HTTPException(status_code=503, detail="Worker manager not available")
        
        status = await worker_manager.get_cluster_status()
        return status
        
    except Exception as e:
        logger.error("Failed to get cluster status", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve cluster status")

@app.post("/knowledge/query")
async def query_knowledge_base(query: dict):
    """Query the knowledge base for domain questions"""
    try:
        if not knowledge_base:
            raise HTTPException(status_code=503, detail="Knowledge base not available")
        
        question = query.get("question", "")
        context = query.get("context", {})
        
        if not question:
            raise HTTPException(status_code=400, detail="Question is required")
        
        response = await knowledge_base.answer_question(question, context)
        return response
        
    except Exception as e:
        logger.error("Failed to query knowledge base", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to query knowledge base")

@app.get("/knowledge/stats")
async def get_knowledge_statistics():
    """Get knowledge base statistics"""
    try:
        if not knowledge_base:
            raise HTTPException(status_code=503, detail="Knowledge base not available")
        
        stats = await knowledge_base.get_knowledge_stats()
        return stats
        
    except Exception as e:
        logger.error("Failed to get knowledge statistics", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve knowledge statistics")

@app.post("/calls/{call_sid}/quality")
async def record_call_quality(call_sid: str, quality_data: dict):
    """Record quality metrics for a call"""
    try:
        if not latency_tracker:
            raise HTTPException(status_code=503, detail="Latency tracker not available")
        
        await latency_tracker.record_quality_metrics(
            call_sid=call_sid,
            mos_score=quality_data.get("mos_score", 4.0),
            jitter_ms=quality_data.get("jitter_ms", 10.0),
            packet_loss_percent=quality_data.get("packet_loss_percent", 0.1),
            rtt_ms=quality_data.get("rtt_ms", 50.0),
            bitrate_kbps=quality_data.get("bitrate_kbps", 64.0),
            sample_rate_hz=quality_data.get("sample_rate_hz", 16000),
            codec=quality_data.get("codec", "opus")
        )
        
        return {"success": True, "message": "Quality metrics recorded"}
        
    except Exception as e:
        logger.error("Failed to record quality metrics", call_sid=call_sid, error=str(e))
        raise HTTPException(status_code=500, detail="Failed to record quality metrics")

@app.get("/performance/dashboard")
async def get_performance_dashboard():
    """Get comprehensive performance dashboard data"""
    try:
        dashboard_data = {}
        
        # Latency metrics
        if latency_tracker:
            dashboard_data["latency"] = await latency_tracker.get_latency_statistics(60)
            dashboard_data["quality"] = await latency_tracker.get_quality_statistics(60)
        
        # Cluster status
        if worker_manager:
            dashboard_data["cluster"] = await worker_manager.get_cluster_status()
        
        # Knowledge base stats
        if knowledge_base:
            dashboard_data["knowledge"] = await knowledge_base.get_knowledge_stats()
        
        # System metrics
        if metrics_collector:
            dashboard_data["system"] = await metrics_collector.get_summary()
        
        return dashboard_data
        
    except Exception as e:
        logger.error("Failed to get dashboard data", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve dashboard data")

if __name__ == "__main__":
    # Load environment variables
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--dev":
        # Development mode
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
    else:
        # Production mode
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8000,
            workers=4,
            loop="uvloop",
            http="httptools",
            log_level="info"
        )