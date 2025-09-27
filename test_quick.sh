#!/bin/bash
echo "🚀 Quick Test Guide for Voice AI Agent System"
echo "=============================================="

echo "1. 📋 Prerequisites Check"
if command -v docker &> /dev/null; then
    echo "   ✅ Docker installed: $(docker --version)"
else
    echo "   ❌ Docker not found - please install Docker first"
    exit 1
fi

if command -v docker-compose &> /dev/null; then
    echo "   ✅ Docker Compose available"
else
    echo "   ❌ Docker Compose not found"
    exit 1
fi

echo ""
echo "2. 🔧 Setup Environment"
if [ ! -f .env ]; then
    echo "   📝 Creating .env from template..."
    cp env.template .env
    echo "   ⚠️  Please edit .env with your API keys:"
    echo "      - LIVEKIT_API_KEY=your_key"
    echo "      - TWILIO_ACCOUNT_SID=your_sid" 
    echo "      - GEMINI_API_KEY=your_key"
    echo ""
    echo "   Press Enter after editing .env file..."
    read -r
fi

echo "3. 🐳 Starting Services"
echo "   Starting Docker services..."
docker-compose up -d

echo ""
echo "4. ⏳ Waiting for services to start..."
sleep 10

echo ""
echo "5. 🔍 Health Check"
curl -f http://localhost:8000/health || echo "❌ API not ready yet"

echo ""
echo "6. 📊 Available Tests:"
echo "   Run these commands to test different features:"
echo ""
echo "   # Basic API test"
echo "   curl http://localhost:8000/health"
echo ""
echo "   # Test knowledge base"
echo "   curl -X POST http://localhost:8000/knowledge/query \\"
echo "     -H 'Content-Type: application/json' \\"
echo "     -d '{\"question\": \"What is your refund policy?\"}'"
echo ""
echo "   # Test call simulation"
echo "   curl -X POST http://localhost:8000/calls/incoming \\"
echo "     -H 'Content-Type: application/json' \\"
echo "     -d '{\"call_sid\": \"TEST123\", \"from_number\": \"+1234567890\", \"to_number\": \"+0987654321\", \"direction\": \"inbound\", \"call_status\": \"ringing\"}'"
echo ""
echo "   # Performance dashboard"
echo "   curl http://localhost:8000/performance/dashboard"
echo ""
echo "   # Full demo (if Python available)"
echo "   python3 demo.py"
echo ""
echo "   # Load test (validates <600ms requirement)"
echo "   python3 scripts/load_test.py --calls 10"

