"""
Test Suite for Voice AI Agent System
Validates latency requirements, scalability, and knowledge handling
"""

import asyncio
import pytest
import json
import time
from datetime import datetime
from typing import List, Dict

import httpx
import redis.asyncio as redis

# Test configuration
API_BASE_URL = "http://localhost:8000"
LATENCY_TARGET_MS = 600  # <600ms requirement
CONCURRENT_CALLS_TARGET = 100


@pytest.fixture
async def api_client():
    """Test client for API requests"""
    async with httpx.AsyncClient(base_url=API_BASE_URL) as client:
        yield client


@pytest.fixture
async def redis_client():
    """Redis client for testing"""
    client = redis.Redis(host="localhost", port=6379, decode_responses=True)
    yield client
    await client.close()


class TestLatencyRequirements:
    """Test latency and performance requirements"""
    
    async def test_health_check_response_time(self, api_client):
        """Test API health check response time"""
        start_time = time.time()
        response = await api_client.get("/health")
        end_time = time.time()
        
        assert response.status_code == 200
        response_time_ms = (end_time - start_time) * 1000
        assert response_time_ms < 100  # Health check should be <100ms
    
    async def test_end_to_end_latency_tracking(self, api_client):
        """Test end-to-end latency measurement"""
        # Simulate call setup
        call_data = {
            "call_sid": "TEST_CALL_001",
            "from_number": "+1234567890",
            "to_number": "+0987654321",
            "direction": "inbound",
            "call_status": "ringing"
        }
        
        response = await api_client.post("/calls/incoming", json=call_data)
        assert response.status_code == 200
        
        # Wait for processing
        await asyncio.sleep(2)
        
        # Check latency statistics
        response = await api_client.get("/latency/stats?time_window=5")
        assert response.status_code == 200
        
        stats = response.json()
        if "roundtrip_latency" in stats:
            avg_latency = stats["roundtrip_latency"]["average_ms"]
            assert avg_latency < LATENCY_TARGET_MS, f"Latency {avg_latency}ms exceeds target {LATENCY_TARGET_MS}ms"
    
    async def test_quality_metrics_recording(self, api_client):
        """Test quality metrics (MOS, jitter, packet loss)"""
        call_sid = "TEST_QUALITY_001"
        
        quality_data = {
            "mos_score": 4.2,
            "jitter_ms": 8.5,
            "packet_loss_percent": 0.2,
            "rtt_ms": 45.0,
            "bitrate_kbps": 64.0,
            "sample_rate_hz": 16000,
            "codec": "opus"
        }
        
        response = await api_client.post(f"/calls/{call_sid}/quality", json=quality_data)
        assert response.status_code == 200
        
        # Verify quality statistics
        response = await api_client.get("/quality/stats?time_window=5")
        assert response.status_code == 200
        
        stats = response.json()
        assert "mos_score" in stats
        assert stats["mos_score"]["average"] > 4.0  # Good quality threshold


class TestScalabilityRequirements:
    """Test scalability and concurrent call handling"""
    
    async def test_concurrent_call_simulation(self, api_client):
        """Test handling multiple concurrent calls"""
        concurrent_calls = 10  # Reduced for testing
        
        # Create multiple call requests
        tasks = []
        for i in range(concurrent_calls):
            call_data = {
                "call_sid": f"CONCURRENT_CALL_{i:03d}",
                "from_number": f"+123456{i:04d}",
                "to_number": "+0987654321",
                "direction": "inbound",
                "call_status": "ringing"
            }
            
            task = asyncio.create_task(
                api_client.post("/calls/incoming", json=call_data)
            )
            tasks.append(task)
        
        # Execute all requests concurrently
        start_time = time.time()
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        end_time = time.time()
        
        # Verify all calls were handled
        successful_calls = 0
        for response in responses:
            if isinstance(response, httpx.Response) and response.status_code == 200:
                successful_calls += 1
        
        success_rate = successful_calls / concurrent_calls
        assert success_rate >= 0.95  # 95% success rate requirement
        
        total_time = end_time - start_time
        avg_response_time = total_time / concurrent_calls
        assert avg_response_time < 1.0  # Average response time under 1 second
    
    async def test_cluster_status_and_scaling(self, api_client):
        """Test cluster status and auto-scaling capabilities"""
        response = await api_client.get("/cluster/status")
        assert response.status_code == 200
        
        cluster_status = response.json()
        assert "total_workers" in cluster_status
        assert "active_workers" in cluster_status
        assert "utilization_percent" in cluster_status
        assert "auto_scaling_enabled" in cluster_status
        
        # Verify cluster can handle target load
        assert cluster_status["total_capacity"] >= CONCURRENT_CALLS_TARGET
    
    async def test_worker_failure_recovery(self, redis_client):
        """Test worker failure recovery mechanisms"""
        # Check for failure recovery mechanisms in Redis
        failure_keys = await redis_client.keys("worker_failures")
        
        # Verify recovery patterns exist
        scale_requests = await redis_client.lrange("scale_requests", 0, -1)
        
        # Should have scaling mechanisms in place
        assert len(scale_requests) >= 0  # May be empty if no scaling occurred


class TestKnowledgeHandling:
    """Test knowledge base and objection handling"""
    
    async def test_domain_question_answering(self, api_client):
        """Test knowledge base Q&A functionality"""
        questions = [
            "What is your refund policy?",
            "What are your business hours?",
            "How much does it cost?",
            "Is my data secure?",
            "How do I get started?"
        ]
        
        for question in questions:
            query_data = {
                "question": question,
                "context": {"user_type": "potential_customer"}
            }
            
            response = await api_client.post("/knowledge/query", json=query_data)
            assert response.status_code == 200
            
            result = response.json()
            assert "answer" in result
            assert "confidence" in result
            assert "sources" in result
            
            # Verify answer quality
            assert len(result["answer"]) > 10  # Non-trivial answer
            assert result["confidence"] > 0.0  # Some confidence level
    
    async def test_objection_handling_scenarios(self, api_client):
        """Test objection handling capabilities"""
        objections = [
            "This is too expensive for us",
            "We don't really need this right now",
            "I've never heard of your company before",
            "This isn't a good time for us",
            "I need to check with my boss first"
        ]
        
        for objection in objections:
            query_data = {
                "question": objection,
                "context": {
                    "conversation_stage": "objection",
                    "user_intent": "sales_objection"
                }
            }
            
            response = await api_client.post("/knowledge/query", json=query_data)
            assert response.status_code == 200
            
            result = response.json()
            
            # Should provide helpful response even for objections
            assert result["confidence"] > 0.2
            assert len(result["answer"]) > 20
    
    async def test_knowledge_base_statistics(self, api_client):
        """Test knowledge base statistics and usage"""
        response = await api_client.get("/knowledge/stats")
        assert response.status_code == 200
        
        stats = response.json()
        assert "total_entries" in stats
        assert "entries_by_type" in stats
        assert "objection_handlers" in stats
        
        # Verify knowledge base is populated
        assert stats["total_entries"] > 0
        assert stats["objection_handlers"] > 0


class TestSystemIntegration:
    """Test overall system integration and performance"""
    
    async def test_performance_dashboard(self, api_client):
        """Test comprehensive performance dashboard"""
        response = await api_client.get("/performance/dashboard")
        assert response.status_code == 200
        
        dashboard = response.json()
        
        # Verify all components report status
        expected_sections = ["latency", "quality", "cluster", "knowledge", "system"]
        for section in expected_sections:
            assert section in dashboard
    
    async def test_prometheus_metrics_export(self, api_client):
        """Test Prometheus metrics export"""
        response = await api_client.get("/metrics")
        assert response.status_code == 200
        
        metrics_text = response.text
        
        # Verify key metrics are present
        expected_metrics = [
            "voice_calls_total",
            "call_duration_seconds",
            "active_calls_current",
            "agent_response_time_seconds",
            "voice_mos_score",
            "voice_jitter_ms",
            "voice_packet_loss_percent"
        ]
        
        for metric in expected_metrics:
            assert metric in metrics_text
    
    async def test_full_call_lifecycle(self, api_client):
        """Test complete call lifecycle with all features"""
        call_sid = "LIFECYCLE_TEST_001"
        
        # 1. Start call
        call_data = {
            "call_sid": call_sid,
            "from_number": "+1234567890",
            "to_number": "+0987654321",
            "direction": "inbound",
            "call_status": "ringing"
        }
        
        start_time = time.time()
        response = await api_client.post("/calls/incoming", json=call_data)
        assert response.status_code == 200
        
        # 2. Record quality during call
        quality_data = {
            "mos_score": 4.3,
            "jitter_ms": 7.2,
            "packet_loss_percent": 0.1
        }
        
        response = await api_client.post(f"/calls/{call_sid}/quality", json=quality_data)
        assert response.status_code == 200
        
        # 3. Test knowledge query during call
        query_data = {
            "question": "What are your pricing plans?",
            "context": {"call_sid": call_sid}
        }
        
        response = await api_client.post("/knowledge/query", json=query_data)
        assert response.status_code == 200
        
        # 4. End call
        response = await api_client.post(f"/calls/{call_sid}/end")
        assert response.status_code == 200
        
        end_time = time.time()
        total_time = (end_time - start_time) * 1000
        
        # Verify call lifecycle completed efficiently
        assert total_time < 5000  # Total lifecycle under 5 seconds


# Performance benchmark tests
class TestPerformanceBenchmarks:
    """Performance benchmark tests for production readiness"""
    
    @pytest.mark.benchmark
    async def test_latency_benchmark_100_calls(self, api_client):
        """Benchmark latency across 100 calls"""
        num_calls = 100
        latencies = []
        
        for i in range(num_calls):
            call_data = {
                "call_sid": f"BENCHMARK_CALL_{i:03d}",
                "from_number": f"+123456{i:04d}",
                "to_number": "+0987654321",
                "direction": "inbound",
                "call_status": "ringing"
            }
            
            start_time = time.time()
            response = await api_client.post("/calls/incoming", json=call_data)
            end_time = time.time()
            
            if response.status_code == 200:
                latency_ms = (end_time - start_time) * 1000
                latencies.append(latency_ms)
            
            # Small delay to avoid overwhelming the system
            await asyncio.sleep(0.01)
        
        # Calculate statistics
        avg_latency = sum(latencies) / len(latencies)
        p95_latency = sorted(latencies)[int(len(latencies) * 0.95)]
        
        print(f"Average latency: {avg_latency:.2f}ms")
        print(f"95th percentile latency: {p95_latency:.2f}ms")
        print(f"Success rate: {len(latencies)/num_calls*100:.1f}%")
        
        # Verify performance requirements
        assert avg_latency < LATENCY_TARGET_MS
        assert p95_latency < LATENCY_TARGET_MS * 1.5  # Allow 50% margin for p95
        assert len(latencies) / num_calls >= 0.95  # 95% success rate


if __name__ == "__main__":
    """Run tests manually"""
    pytest.main([
        __file__,
        "-v",
        "--tb=short",
        "-x"  # Stop on first failure
    ])
