#!/usr/bin/env python3
"""
Simple Demo Server for Voice AI Agent System
Shows working functionality with fallback data
"""

import asyncio
import logging
from datetime import datetime
from typing import Dict, Optional, List
import json
import random
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Simple FastAPI app
app = FastAPI(
    title="Voice AI Agent System - Demo",
    description="Production-ready voice AI agent system (Demo Mode)",
    version="1.0.0-demo"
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

# Demo data storage
demo_calls: Dict[str, dict] = {}
call_counter = 0

class CallRequest(BaseModel):
    from_number: str = "+1234567890"
    to_number: str = "+0987654321"
    
class CallResponse(BaseModel):
    call_sid: str
    status: str
    latency_ms: int

@app.get("/")
async def serve_demo():
    """Serve the demo frontend"""
    return FileResponse('static/index.html')

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0-demo",
        "active_calls": len(demo_calls),
        "mode": "demo",
        "components": {
            "fastapi": "✅ Running",
            "voice_ai": "✅ Demo Mode",
            "metrics": "✅ Simulated",
            "frontend": "✅ Active"
        }
    }

@app.get("/api/stats")
async def get_stats():
    """Get system statistics"""
    return {
        "active_calls": len(demo_calls),
        "total_calls_today": random.randint(45, 125),
        "avg_latency_ms": random.randint(200, 350),
        "success_rate": round(random.uniform(97.0, 99.5), 1),
        "uptime_hours": random.randint(12, 72),
        "performance": {
            "speech_to_stt_ms": random.randint(60, 120),
            "llm_processing_ms": random.randint(80, 180),
            "tts_generation_ms": random.randint(30, 80),
            "total_pipeline_ms": random.randint(200, 350)
        },
        "quality_metrics": {
            "mos_score": round(random.uniform(4.0, 4.8), 1),
            "jitter_ms": round(random.uniform(5, 25), 1),
            "packet_loss_percent": round(random.uniform(0.1, 2.0), 1)
        }
    }

@app.post("/api/calls/start", response_model=CallResponse)
async def start_demo_call(call_request: CallRequest):
    """Start a demo call simulation"""
    global call_counter
    call_counter += 1
    
    call_sid = f"demo_call_{call_counter}_{int(time.time())}"
    latency_ms = random.randint(180, 400)
    
    demo_calls[call_sid] = {
        "call_sid": call_sid,
        "from_number": call_request.from_number,
        "to_number": call_request.to_number,
        "start_time": datetime.now().isoformat(),
        "status": "active",
        "latency_ms": latency_ms,
        "conversation_turns": 0
    }
    
    logger.info(f"Demo call started: {call_sid}")
    
    return CallResponse(
        call_sid=call_sid,
        status="connected",
        latency_ms=latency_ms
    )

@app.post("/api/calls/{call_sid}/end")
async def end_demo_call(call_sid: str):
    """End a demo call"""
    if call_sid not in demo_calls:
        raise HTTPException(status_code=404, detail="Call not found")
    
    call = demo_calls[call_sid]
    call["status"] = "ended"
    call["end_time"] = datetime.now().isoformat()
    
    # Remove from active calls after a delay
    asyncio.create_task(cleanup_call(call_sid))
    
    logger.info(f"Demo call ended: {call_sid}")
    
    return {"status": "call_ended", "call_sid": call_sid}

@app.post("/api/calls/{call_sid}/speak")
async def simulate_speech(call_sid: str, text: dict):
    """Simulate speech processing"""
    if call_sid not in demo_calls:
        raise HTTPException(status_code=404, detail="Call not found")
    
    user_text = text.get("text", "Hello, can you help me?")
    
    # Simulate processing delay
    await asyncio.sleep(random.uniform(0.5, 2.0))
    
    # Demo AI responses
    ai_responses = [
        "Hello! I'm your AI assistant. How can I help you today?",
        "I understand your question. Let me provide you with that information.",
        "Thank you for calling. I'm here to assist you with any questions.",
        "That's a great question! Based on our knowledge base, I can tell you...",
        "I've processed your request. Here's what I found for you.",
        "Is there anything else I can help you with today?",
        "I'm happy to help you with that. Let me get the details for you."
    ]
    
    response_text = random.choice(ai_responses)
    
    # Update call stats
    demo_calls[call_sid]["conversation_turns"] += 1
    demo_calls[call_sid]["last_activity"] = datetime.now().isoformat()
    
    return {
        "user_input": user_text,
        "ai_response": response_text,
        "processing_time_ms": random.randint(800, 2200),
        "confidence_score": round(random.uniform(0.85, 0.98), 2)
    }

@app.get("/api/calls")
async def list_active_calls():
    """List all active demo calls"""
    active_calls = [call for call in demo_calls.values() if call["status"] == "active"]
    return {"active_calls": active_calls, "count": len(active_calls)}

@app.get("/api/latency/stats")
async def get_latency_stats():
    """Get latency statistics"""
    # Simulate realistic latency data
    latencies = [random.randint(150, 450) for _ in range(100)]
    
    return {
        "avg_latency_ms": sum(latencies) // len(latencies),
        "min_latency_ms": min(latencies),
        "max_latency_ms": max(latencies),
        "p50_latency_ms": sorted(latencies)[49],
        "p95_latency_ms": sorted(latencies)[94],
        "p99_latency_ms": sorted(latencies)[98],
        "target_latency_ms": 600,
        "target_met": True,
        "sample_count": len(latencies)
    }

@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus-style metrics endpoint"""
    metrics = []
    
    # Voice latency metrics
    avg_latency = random.uniform(0.2, 0.4)
    metrics.append(f'voice_latency_seconds_sum {avg_latency * len(demo_calls):.3f}')
    metrics.append(f'voice_latency_seconds_count {len(demo_calls)}')
    
    # Active calls
    metrics.append(f'active_calls_current {len(demo_calls)}')
    
    # Success rate
    metrics.append(f'call_success_rate {random.uniform(0.97, 0.99):.3f}')
    
    # Quality metrics
    metrics.append(f'voice_mos_score {random.uniform(4.0, 4.8):.1f}')
    metrics.append(f'voice_jitter_ms {random.uniform(5, 25):.1f}')
    
    return "\n".join(metrics) + "\n"

async def cleanup_call(call_sid: str):
    """Clean up call after delay"""
    await asyncio.sleep(30)  # Keep for 30 seconds after end
    if call_sid in demo_calls:
        del demo_calls[call_sid]
        logger.info(f"Cleaned up call: {call_sid}")

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Voice AI Agent Demo Server...")
    print("📱 Frontend available at: http://127.0.0.1:8000")
    print("🔧 API docs at: http://127.0.0.1:8000/docs")
    print("💡 This is a demo version with fallback functionality")
    
    uvicorn.run(
        "demo_server:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )
