#!/bin/bash

# Voice AI Agent System Setup Script
# Production-ready voice AI agent for 100+ concurrent PSTN calls

set -e

echo "🚀 Setting up Voice AI Agent System..."

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker and Docker Compose first."
    echo "   Visit: https://docs.docker.com/get-docker/"
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    echo "   Visit: https://docs.docker.com/compose/install/"
    exit 1
fi

# Check if environment file exists
if [ ! -f .env ]; then
    echo "📝 Creating environment file from template..."
    cp env.template .env
    echo "⚠️  Please edit .env file with your API keys and configuration before starting!"
    echo "   Required: LIVEKIT_API_KEY, TWILIO_ACCOUNT_SID, GEMINI_API_KEY"
    read -p "Press Enter to continue after configuring .env file..."
fi

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p logs/nginx
mkdir -p monitoring/grafana/dashboards
mkdir -p monitoring/grafana/datasources
mkdir -p nginx/ssl
mkdir -p sip

# Set proper permissions
chmod 755 logs
chmod 755 monitoring
chmod 755 nginx
chmod 755 sip

echo "🔧 Building and starting services..."

# Build and start the services
docker-compose up -d --build

echo "⏳ Waiting for services to start..."
sleep 30

# Check service health
echo "🔍 Checking service health..."

# Check main API
if curl -f http://localhost:8000/health > /dev/null 2>&1; then
    echo "✅ Voice Agent API is healthy"
else
    echo "❌ Voice Agent API is not responding"
fi

# Check Redis
if docker-compose exec -T redis redis-cli ping > /dev/null 2>&1; then
    echo "✅ Redis is healthy"
else
    echo "❌ Redis is not responding"
fi

# Check Prometheus
if curl -f http://localhost:9091/-/healthy > /dev/null 2>&1; then
    echo "✅ Prometheus is healthy"
else
    echo "❌ Prometheus is not responding"
fi

echo "🎉 Setup complete!"
echo ""
echo "📊 Service URLs:"
echo "   • API Documentation: http://localhost:8000/docs"
echo "   • Health Check: http://localhost:8000/health"
echo "   • Prometheus Metrics: http://localhost:9091"
echo "   • Grafana Dashboard: http://localhost:3000 (admin/admin)"
echo ""
echo "📋 Next Steps:"
echo "   1. Configure your Twilio webhooks to point to your domain"
echo "   2. Set up LiveKit rooms and tokens"
echo "   3. Test with a sample call: curl -X POST http://localhost:8000/calls/incoming"
echo "   4. Monitor metrics and logs"
echo ""
echo "📚 Documentation: See README.md for detailed configuration"
echo "🐛 Troubleshooting: docker-compose logs -f voice-agent-api"
