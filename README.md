# Voice AI Agent System

A production-ready voice AI agent system capable of handling 100+ concurrent PSTN calls with real-time responsiveness. Built with FastAPI, LiveKit, Twilio, and Google Gemini AI.

## 🏗️ Architecture Overview

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   PSTN/SIP      │────│  Twilio/Vonage   │────│   Voice AI      │
│   Network       │    │   Integration    │    │   Agent System  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  LiveKit SFU    │────│   Media Stream   │────│  Gemini AI      │
│  (WebRTC)       │    │   Processing     │    │  Integration    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │
                                ▼
                ┌──────────────────────────────────┐
                │        Monitoring & Metrics      │
                │    (Prometheus + Grafana)        │
                └──────────────────────────────────┘
```

## 🚀 Features

### Core Capabilities
- **100+ Concurrent Calls**: Handles high-volume PSTN traffic with auto-scaling
- **<600ms Latency**: End-to-end latency tracking (Speech→STT→LLM→TTS→Ear)
- **Conversational AI**: Barge-in support, turn-taking, scripted + LLM dialogs
- **Multi-provider Support**: Twilio, Vonage, Asterisk SIP trunks
- **WebRTC Media**: LiveKit SFU for scalable media processing
- **Production Ready**: Comprehensive monitoring, logging, and health checks

### Enhanced Conversational Features
- **Barge-in Support**: Interruptible TTS with voice activity detection
- **Scripted Dialogs**: State-machine driven conversation flows
- **LLM Integration**: Gemini AI with context-aware responses
- **Turn-taking**: Graceful conversation management with VAD optimization
- **Mixed Mode**: Hybrid scripted + LLM conversations

### Voice Processing
- **Speech-to-Text**: Deepgram Nova-2 for high-accuracy transcription
- **Text-to-Speech**: ElevenLabs for natural voice synthesis
- **Voice Activity Detection**: Silero VAD for optimal conversation flow
- **Audio Quality**: Real-time quality monitoring and optimization

### AI Capabilities
- **Google Gemini Integration**: Advanced conversational AI with tool calling
- **Function Tools**: Weather, time, transfers, appointment scheduling
- **Context Management**: Persistent conversation state and history
- **Personalization**: Dynamic greeting generation and response adaptation

### Latency & Quality Monitoring
- **End-to-End Tracking**: Speech→STT→LLM→TTS→Ear latency measurement
- **Quality Metrics**: MOS scores, jitter, packet loss monitoring
- **95th Percentile**: Real-time latency percentile tracking
- **Call Setup Metrics**: Failed call setup rate monitoring
- **Performance Dashboard**: Comprehensive real-time analytics

### Scalability & Resilience
- **Horizontal Scaling**: 1 to 100+ concurrent calls with auto-scaling
- **Load Balancing**: Intelligent worker distribution and health monitoring
- **Failure Recovery**: Circuit breakers, retry policies, automatic failover
- **Worker Orchestration**: Dynamic scaling based on load patterns
- **Cluster Management**: Multi-instance coordination with Redis

### Knowledge Base & AI
- **Vector Search**: Semantic knowledge retrieval with TF-IDF fallback
- **Domain Q&A**: Company policies, procedures, and product information
- **Objection Handling**: Intelligent objection detection and response strategies
- **Context Awareness**: Conversation history and personalization
- **Learning System**: Usage tracking and knowledge optimization

### Infrastructure
- **Container Orchestration**: Docker Compose for easy deployment
- **Load Balancing**: Nginx reverse proxy with intelligent routing
- **Session Management**: Redis for caching, state, and coordination
- **Monitoring Stack**: Prometheus, Grafana, structured logging

## 📋 Prerequisites

- **Python 3.12+**
- **Docker & Docker Compose**
- **Redis 7+**
- **LiveKit Cloud Account** or Self-hosted LiveKit
- **Twilio Account** with Phone Number
- **Google AI Studio Account** (Gemini API)

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd callagent2
```

### 2. Environment Configuration
```bash
# Copy environment template
cp env.template .env

# Edit configuration
nano .env
```

### 3. Required Environment Variables
```bash
# LiveKit (Required)
LIVEKIT_API_KEY=your_livekit_api_key
LIVEKIT_API_SECRET=your_livekit_api_secret
LIVEKIT_URL=wss://your-domain.livekit.cloud

# Twilio (Required)
TWILIO_ACCOUNT_SID=your_account_sid
TWILIO_AUTH_TOKEN=your_auth_token
TWILIO_PHONE_NUMBER=+1234567890
TWILIO_WEBHOOK_URL=https://your-domain.com

# Gemini AI (Required)
GEMINI_API_KEY=your_gemini_api_key
```

### 4. Deploy with Docker
```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f voice-agent-api

# Check service health
curl http://localhost:8000/health
```

## 🔧 Configuration

### Concurrent Call Limits
```bash
# Set maximum concurrent calls (default: 100)
MAX_CONCURRENT_CALLS=100

# Adjust worker processes
WORKERS=4
```

### Voice Settings
```bash
# Speech-to-Text model
SPEECH_MODEL=deepgram-nova-2

# Text-to-Speech configuration  
VOICE_MODEL=elevenlabs
VOICE_ID=alloy

# Audio quality
SAMPLE_RATE=16000
CHANNELS=1
```

### SIP Configuration
```bash
# SIP domain and port
SIP_DOMAIN=sip.your-domain.com
SIP_PORT=5060
SIP_TRANSPORT=UDP
```

## 📞 API Endpoints

### Call Management
```bash
# Handle incoming call
POST /calls/incoming
{
  "call_sid": "CA123...",
  "from_number": "+1234567890",
  "to_number": "+0987654321",
  "direction": "inbound",
  "call_status": "ringing"
}

# End active call
POST /calls/{call_sid}/end

# List active calls
GET /calls/active

# Record call quality
POST /calls/{call_sid}/quality
{
  "mos_score": 4.2,
  "jitter_ms": 8.5,
  "packet_loss_percent": 0.2
}
```

### Performance & Analytics
```bash
# Latency statistics
GET /latency/stats?time_window=60

# Quality metrics (MOS, jitter, packet loss)
GET /quality/stats?time_window=60

# Cluster status and scaling
GET /cluster/status

# Performance dashboard
GET /performance/dashboard

# Prometheus metrics
GET /metrics
```

### Knowledge Base
```bash
# Query knowledge base
POST /knowledge/query
{
  "question": "What is your refund policy?",
  "context": {"user_type": "customer"}
}

# Knowledge statistics
GET /knowledge/stats
```

### System Health
```bash
# Health check
GET /health

# Metrics summary
GET /metrics/summary
```

### Twilio Integration
```bash
# Webhook handler
POST /twilio/voice/webhook
```

## 📊 Monitoring

### Prometheus Metrics
Access metrics at: `http://localhost:9091`

**Key Metrics:**
- `voice_calls_total` - Total call count by status
- `call_duration_seconds` - Call duration distribution
- `active_calls_current` - Current active calls
- `agent_response_time_seconds` - AI response latency
- `errors_total` - Error counts by component

### Grafana Dashboard
Access dashboard at: `http://localhost:3000`
- Username: `admin`
- Password: `admin` (or set via `GRAFANA_PASSWORD`)

**Dashboard Features:**
- Real-time call volume
- Response time percentiles
- System resource usage
- Error rate tracking
- Customer satisfaction metrics

### Alerting Rules
- **High Call Volume**: >80 concurrent calls
- **System Overload**: >95 concurrent calls
- **High Error Rate**: >0.1 errors/min
- **Slow Response**: >3s agent response time
- **Resource Alerts**: CPU >85%, Memory >7GB

## 🔍 Logging

### Structured Logging
All logs use structured JSON format with:
- Timestamp (ISO 8601)
- Log level
- Component identifier
- Correlation IDs
- Context data

### Log Locations
```bash
# Container logs
docker-compose logs voice-agent-api

# Persistent logs
./logs/voice-agent.log
./logs/nginx/access.log
```

## 🔒 Security

### Network Security
- Rate limiting: 60 calls/minute per IP
- CORS protection
- Request validation
- Webhook signature verification

### Data Protection
- JWT token authentication
- API key validation
- Encrypted communication (TLS)
- PII data handling compliance

## 📈 Scaling

### Horizontal Scaling
```yaml
# Add more API instances
services:
  voice-agent-api-2:
    extends: voice-agent-api
    ports:
      - "8001:8000"
  
  voice-agent-api-3:
    extends: voice-agent-api
    ports:
      - "8002:8000"
```

### Load Balancer Configuration
Update `nginx/nginx.conf`:
```nginx
upstream voice_agent_backend {
    least_conn;
    server voice-agent-api:8000;
    server voice-agent-api-2:8000;
    server voice-agent-api-3:8000;
}
```

### Auto-scaling with Kubernetes
```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: voice-agent-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: voice-agent-api
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

## 🧪 Testing

### Load Testing (Validates <600ms Requirement)
```bash
# Run comprehensive load test
python scripts/load_test.py --calls 100 --batch-size 10

# Test with different parameters
python scripts/load_test.py --calls 50 --batch-size 5 --url http://localhost:8000

# Expected output:
# ✅ PASSES requirement (≥90% calls <600ms)
# Average latency: 245ms, 95th percentile: 387ms
```

### System Tests
```bash
# Run full test suite
python -m pytest tests/test_system.py -v

# Run specific test categories
python -m pytest tests/test_system.py::TestLatencyRequirements -v
python -m pytest tests/test_system.py::TestScalabilityRequirements -v
python -m pytest tests/test_system.py::TestKnowledgeHandling -v

# Run performance benchmarks
python -m pytest tests/test_system.py::TestPerformanceBenchmarks -v --benchmark
```

### API Testing
```bash
# Health check
curl -f http://localhost:8000/health

# Test latency tracking
curl -X POST http://localhost:8000/calls/incoming \
  -H "Content-Type: application/json" \
  -d '{
    "call_sid": "TEST123",
    "from_number": "+1234567890",
    "to_number": "+0987654321",
    "direction": "inbound",
    "call_status": "ringing"
  }'

# Check latency stats
curl http://localhost:8000/latency/stats

# Test knowledge base
curl -X POST http://localhost:8000/knowledge/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is your refund policy?",
    "context": {"user_type": "customer"}
  }'
```

## 🐛 Troubleshooting

### Common Issues

**1. LiveKit Connection Failed**
```bash
# Check LiveKit credentials
echo $LIVEKIT_API_KEY
echo $LIVEKIT_URL

# Test connectivity
curl -H "Authorization: Bearer $LIVEKIT_API_KEY" \
  https://your-domain.livekit.cloud/api
```

**2. Twilio Webhook Errors**
```bash
# Verify webhook URL is accessible
curl -X POST https://your-domain.com/twilio/voice/webhook

# Check Twilio console for webhook logs
```

**3. High Memory Usage**
```bash
# Monitor memory usage
docker stats voice-agent-api

# Adjust worker count
WORKERS=2  # Reduce if memory constrained
```

**4. Audio Quality Issues**
```bash
# Check audio settings
SAMPLE_RATE=16000
CHANNELS=1

# Monitor audio quality metrics
curl http://localhost:8000/metrics | grep audio_quality
```

### Debug Mode
```bash
# Enable debug logging
DEBUG=true
LOG_LEVEL=DEBUG

# Restart services
docker-compose restart voice-agent-api
```

## 📚 API Documentation

### Interactive API Docs
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### WebSocket Events
```javascript
// Connect to LiveKit room
const room = new Room();
await room.connect(wsUrl, token);

// Handle audio tracks
room.on('trackSubscribed', (track, publication, participant) => {
  if (track.kind === 'audio') {
    track.attach(audioElement);
  }
});
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support

- **Documentation**: [Wiki](link-to-wiki)
- **Issues**: [GitHub Issues](link-to-issues)
- **Discussion**: [GitHub Discussions](link-to-discussions)
- **Email**: support@your-domain.com

## 🙏 Acknowledgments

- [LiveKit](https://livekit.io/) - Real-time communication platform
- [Twilio](https://twilio.com/) - Communications API platform
- [Google Gemini](https://ai.google.dev/) - Advanced AI models
- [FastAPI](https://fastapi.tiangolo.com/) - Modern Python web framework
- [Deepgram](https://deepgram.com/) - Speech recognition
- [ElevenLabs](https://elevenlabs.io/) - Voice synthesis
