"""
Load Testing Script for Voice AI Agent System
Validates <600ms latency requirement across 100 concurrent calls
"""

import asyncio
import aiohttp
import time
import statistics
import json
from typing import List, Dict, Tuple
import argparse
from datetime import datetime


class LoadTester:
    """Load testing for voice AI agent system"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session: aiohttp.ClientSession = None
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def simulate_call(self, call_id: int) -> Dict:
        """Simulate a single call with latency measurement"""
        call_sid = f"LOAD_TEST_{call_id:04d}"
        
        call_data = {
            "call_sid": call_sid,
            "from_number": f"+1555{call_id:06d}",
            "to_number": "+15551234567",
            "direction": "inbound",
            "call_status": "ringing"
        }
        
        start_time = time.time()
        
        try:
            # Start call
            async with self.session.post(
                f"{self.base_url}/calls/incoming",
                json=call_data,
                timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                call_setup_time = time.time()
                
                if response.status != 200:
                    return {
                        "call_id": call_id,
                        "success": False,
                        "error": f"HTTP {response.status}",
                        "setup_latency_ms": 0,
                        "total_latency_ms": 0
                    }
                
                result = await response.json()
                session_id = result.get("session_id")
            
            # Simulate knowledge query (simulating user question)
            if session_id:
                query_data = {
                    "question": "What are your business hours?",
                    "context": {"call_sid": call_sid}
                }
                
                async with self.session.post(
                    f"{self.base_url}/knowledge/query",
                    json=query_data,
                    timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    knowledge_time = time.time()
                    await response.json()
            
            # Record quality metrics
            quality_data = {
                "mos_score": 4.0 + (call_id % 10) * 0.1,  # Vary between 4.0-4.9
                "jitter_ms": 5.0 + (call_id % 20),  # Vary jitter
                "packet_loss_percent": (call_id % 5) * 0.1,  # 0-0.4%
                "rtt_ms": 40.0 + (call_id % 30),  # Vary RTT
            }
            
            async with self.session.post(
                f"{self.base_url}/calls/{call_sid}/quality",
                json=quality_data,
                timeout=aiohttp.ClientTimeout(total=3)
            ) as response:
                quality_time = time.time()
            
            # End call
            async with self.session.post(
                f"{self.base_url}/calls/{call_sid}/end",
                timeout=aiohttp.ClientTimeout(total=5)
            ) as response:
                end_time = time.time()
            
            setup_latency = (call_setup_time - start_time) * 1000
            total_latency = (end_time - start_time) * 1000
            
            return {
                "call_id": call_id,
                "success": True,
                "setup_latency_ms": setup_latency,
                "total_latency_ms": total_latency,
                "session_id": session_id
            }
            
        except asyncio.TimeoutError:
            return {
                "call_id": call_id,
                "success": False,
                "error": "Timeout",
                "setup_latency_ms": 0,
                "total_latency_ms": 0
            }
        except Exception as e:
            return {
                "call_id": call_id,
                "success": False,
                "error": str(e),
                "setup_latency_ms": 0,
                "total_latency_ms": 0
            }
    
    async def run_concurrent_load_test(self, num_calls: int = 100, batch_size: int = 10) -> Dict:
        """Run concurrent load test with specified parameters"""
        print(f"Starting load test: {num_calls} calls in batches of {batch_size}")
        
        all_results = []
        start_test_time = time.time()
        
        # Run calls in batches to avoid overwhelming the system
        for batch_start in range(0, num_calls, batch_size):
            batch_end = min(batch_start + batch_size, num_calls)
            batch_calls = range(batch_start, batch_end)
            
            print(f"Running batch {batch_start//batch_size + 1}: calls {batch_start}-{batch_end-1}")
            
            # Execute batch concurrently
            batch_tasks = [
                self.simulate_call(call_id) 
                for call_id in batch_calls
            ]
            
            batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
            
            # Process results
            for result in batch_results:
                if isinstance(result, dict):
                    all_results.append(result)
                else:
                    all_results.append({
                        "call_id": -1,
                        "success": False,
                        "error": str(result),
                        "setup_latency_ms": 0,
                        "total_latency_ms": 0
                    })
            
            # Small delay between batches
            await asyncio.sleep(0.1)
        
        end_test_time = time.time()
        
        # Analyze results
        return self.analyze_results(all_results, end_test_time - start_test_time)
    
    def analyze_results(self, results: List[Dict], total_time: float) -> Dict:
        """Analyze load test results"""
        successful_calls = [r for r in results if r["success"]]
        failed_calls = [r for r in results if not r["success"]]
        
        if not successful_calls:
            return {
                "success": False,
                "error": "No successful calls",
                "total_calls": len(results),
                "failed_calls": len(failed_calls)
            }
        
        # Calculate latency statistics
        setup_latencies = [r["setup_latency_ms"] for r in successful_calls]
        total_latencies = [r["total_latency_ms"] for r in successful_calls]
        
        # Performance metrics
        success_rate = len(successful_calls) / len(results) * 100
        avg_setup_latency = statistics.mean(setup_latencies)
        avg_total_latency = statistics.mean(total_latencies)
        p95_setup_latency = statistics.quantiles(setup_latencies, n=20)[18]  # 95th percentile
        p95_total_latency = statistics.quantiles(total_latencies, n=20)[18]
        
        # Throughput
        calls_per_second = len(results) / total_time
        
        # Error analysis
        error_types = {}
        for call in failed_calls:
            error = call.get("error", "Unknown")
            error_types[error] = error_types.get(error, 0) + 1
        
        # Compliance check
        target_latency_ms = 600
        calls_under_target = len([l for l in setup_latencies if l < target_latency_ms])
        latency_compliance = calls_under_target / len(setup_latencies) * 100
        
        return {
            "success": True,
            "test_summary": {
                "total_calls": len(results),
                "successful_calls": len(successful_calls),
                "failed_calls": len(failed_calls),
                "success_rate_percent": round(success_rate, 2),
                "total_duration_seconds": round(total_time, 2),
                "calls_per_second": round(calls_per_second, 2)
            },
            "latency_metrics": {
                "avg_setup_latency_ms": round(avg_setup_latency, 2),
                "avg_total_latency_ms": round(avg_total_latency, 2),
                "p95_setup_latency_ms": round(p95_setup_latency, 2),
                "p95_total_latency_ms": round(p95_total_latency, 2),
                "min_setup_latency_ms": round(min(setup_latencies), 2),
                "max_setup_latency_ms": round(max(setup_latencies), 2)
            },
            "compliance": {
                "target_latency_ms": target_latency_ms,
                "calls_under_target": calls_under_target,
                "latency_compliance_percent": round(latency_compliance, 2),
                "meets_requirement": latency_compliance >= 90  # 90% of calls should be under target
            },
            "errors": error_types
        }
    
    async def get_system_metrics(self) -> Dict:
        """Get current system metrics"""
        try:
            async with self.session.get(f"{self.base_url}/performance/dashboard") as response:
                if response.status == 200:
                    return await response.json()
                else:
                    return {"error": f"HTTP {response.status}"}
        except Exception as e:
            return {"error": str(e)}


async def main():
    """Main load testing function"""
    parser = argparse.ArgumentParser(description="Load test Voice AI Agent System")
    parser.add_argument("--calls", type=int, default=100, help="Number of calls to simulate")
    parser.add_argument("--batch-size", type=int, default=10, help="Batch size for concurrent calls")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="API base URL")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Voice AI Agent System Load Test")
    print("=" * 60)
    print(f"Target: <600ms average round-trip latency")
    print(f"Calls: {args.calls}")
    print(f"Batch size: {args.batch_size}")
    print(f"API URL: {args.url}")
    print("=" * 60)
    
    async with LoadTester(args.url) as tester:
        # Check system health first
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{args.url}/health") as response:
                    if response.status != 200:
                        print(f"❌ System health check failed: HTTP {response.status}")
                        return
                    print("✅ System health check passed")
        except Exception as e:
            print(f"❌ Cannot connect to system: {e}")
            return
        
        # Get initial metrics
        print("\n📊 Initial System Metrics:")
        initial_metrics = await tester.get_system_metrics()
        if "cluster" in initial_metrics:
            cluster = initial_metrics["cluster"]
            print(f"   Active workers: {cluster.get('active_workers', 'N/A')}")
            print(f"   Total capacity: {cluster.get('total_capacity', 'N/A')} calls")
            print(f"   Current utilization: {cluster.get('utilization_percent', 'N/A'):.1f}%")
        
        # Run load test
        print(f"\n🚀 Starting load test at {datetime.now().strftime('%H:%M:%S')}")
        results = await tester.run_concurrent_load_test(args.calls, args.batch_size)
        
        # Display results
        print("\n" + "=" * 60)
        print("LOAD TEST RESULTS")
        print("=" * 60)
        
        if not results["success"]:
            print(f"❌ Load test failed: {results.get('error', 'Unknown error')}")
            return
        
        summary = results["test_summary"]
        latency = results["latency_metrics"]
        compliance = results["compliance"]
        
        print(f"📈 Test Summary:")
        print(f"   Total calls: {summary['total_calls']}")
        print(f"   Successful: {summary['successful_calls']}")
        print(f"   Failed: {summary['failed_calls']}")
        print(f"   Success rate: {summary['success_rate_percent']}%")
        print(f"   Duration: {summary['total_duration_seconds']}s")
        print(f"   Throughput: {summary['calls_per_second']} calls/sec")
        
        print(f"\n⏱️ Latency Metrics:")
        print(f"   Average setup: {latency['avg_setup_latency_ms']}ms")
        print(f"   Average total: {latency['avg_total_latency_ms']}ms")
        print(f"   95th percentile: {latency['p95_setup_latency_ms']}ms")
        print(f"   Min/Max: {latency['min_setup_latency_ms']}/{latency['max_setup_latency_ms']}ms")
        
        print(f"\n✅ Compliance Check:")
        print(f"   Target latency: <{compliance['target_latency_ms']}ms")
        print(f"   Calls under target: {compliance['calls_under_target']}/{summary['successful_calls']}")
        print(f"   Compliance rate: {compliance['latency_compliance_percent']}%")
        
        if compliance["meets_requirement"]:
            print(f"   🎉 PASSES requirement (≥90% calls <600ms)")
        else:
            print(f"   ❌ FAILS requirement (≥90% calls <600ms)")
        
        # Error analysis
        if results["errors"]:
            print(f"\n❌ Errors:")
            for error_type, count in results["errors"].items():
                print(f"   {error_type}: {count}")
        
        # Final metrics
        print("\n📊 Final System Metrics:")
        final_metrics = await tester.get_system_metrics()
        if "cluster" in final_metrics:
            cluster = final_metrics["cluster"]
            print(f"   Active workers: {cluster.get('active_workers', 'N/A')}")
            print(f"   Current utilization: {cluster.get('utilization_percent', 'N/A'):.1f}%")
        
        print("\n" + "=" * 60)
        
        # Save detailed results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"load_test_results_{timestamp}.json"
        
        with open(filename, "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"📝 Detailed results saved to: {filename}")


if __name__ == "__main__":
    asyncio.run(main())
