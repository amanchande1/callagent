"""
Configuration settings for the Voice AI Agent System
"""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Basic application settings
    app_name: str = Field(default="Voice AI Agent System", description="Application name")
    debug: bool = Field(default=False, description="Debug mode")
    log_level: str = Field(default="INFO", description="Logging level")
    
    # Server settings
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port")
    workers: int = Field(default=4, description="Number of worker processes")
    
    # Concurrency settings
    max_concurrent_calls: int = Field(default=100, description="Maximum concurrent calls")
    call_timeout: int = Field(default=3600, description="Call timeout in seconds")
    
    # LiveKit settings
    livekit_api_key: str = Field(..., description="LiveKit API key")
    livekit_api_secret: str = Field(..., description="LiveKit API secret")
    livekit_url: str = Field(default="wss://callagent2.livekit.cloud", description="LiveKit server URL")
    
    # Twilio settings
    twilio_account_sid: str = Field(..., description="Twilio Account SID")
    twilio_auth_token: str = Field(..., description="Twilio Auth Token")
    twilio_phone_number: str = Field(..., description="Twilio phone number")
    twilio_webhook_url: str = Field(..., description="Twilio webhook URL")
    
    # Gemini AI settings (following user memory)
    gemini_api_key: str = Field(..., description="Google Gemini API key")
    gemini_model: str = Field(default="gemini-1.5-flash", description="Gemini model name")
    gemini_embedding_model: str = Field(default="text-embedding-004", description="Gemini embedding model")
    
    # Voice processing settings
    speech_model: str = Field(default="deepgram-nova-2", description="Speech-to-text model")
    voice_model: str = Field(default="elevenlabs", description="Text-to-speech model")
    voice_id: str = Field(default="alloy", description="Voice ID for TTS")
    
    # Audio settings
    sample_rate: int = Field(default=16000, description="Audio sample rate")
    channels: int = Field(default=1, description="Audio channels")
    chunk_size: int = Field(default=1024, description="Audio chunk size")
    
    # Redis settings
    redis_host: str = Field(default="localhost", description="Redis host")
    redis_port: int = Field(default=6379, description="Redis port")
    redis_password: Optional[str] = Field(default=None, description="Redis password")
    redis_db: int = Field(default=0, description="Redis database number")
    
    # Monitoring settings
    metrics_port: int = Field(default=9090, description="Prometheus metrics port")
    health_check_interval: int = Field(default=30, description="Health check interval in seconds")
    
    # SIP settings
    sip_domain: str = Field(default="sip.callagent2.com", description="SIP domain")
    sip_port: int = Field(default=5060, description="SIP port")
    sip_transport: str = Field(default="UDP", description="SIP transport protocol")
    
    # WebRTC settings
    webrtc_ice_servers: list = Field(
        default=[
            {"urls": "stun:stun.l.google.com:19302"},
            {"urls": "turn:turn.livekit.io", "username": "livekit", "credential": "livekit"}
        ],
        description="WebRTC ICE servers"
    )
    
    # Security settings
    api_key: Optional[str] = Field(default=None, description="API key for authentication")
    jwt_secret: str = Field(default="your-secret-key", description="JWT secret key")
    jwt_algorithm: str = Field(default="HS256", description="JWT algorithm")
    jwt_expiration: int = Field(default=3600, description="JWT expiration in seconds")
    
    # Rate limiting
    rate_limit_calls_per_minute: int = Field(default=60, description="Rate limit: calls per minute")
    rate_limit_burst: int = Field(default=10, description="Rate limit burst")
    
    # Error handling
    max_retries: int = Field(default=3, description="Maximum retry attempts")
    retry_delay: float = Field(default=1.0, description="Retry delay in seconds")
    
    # Conversation settings
    conversation_timeout: int = Field(default=30, description="Conversation timeout in seconds")
    max_conversation_turns: int = Field(default=50, description="Maximum conversation turns")
    voice_activity_timeout: int = Field(default=5, description="Voice activity timeout in seconds")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"  # Ignore extra fields from .env
        
    def get_livekit_config(self) -> dict:
        """Get LiveKit configuration"""
        return {
            "api_key": self.livekit_api_key,
            "api_secret": self.livekit_api_secret,
            "url": self.livekit_url
        }
    
    def get_twilio_config(self) -> dict:
        """Get Twilio configuration"""
        return {
            "account_sid": self.twilio_account_sid,
            "auth_token": self.twilio_auth_token,
            "phone_number": self.twilio_phone_number,
            "webhook_url": self.twilio_webhook_url
        }
    
    def get_gemini_config(self) -> dict:
        """Get Gemini AI configuration"""
        return {
            "api_key": self.gemini_api_key,
            "model": self.gemini_model,
            "embedding_model": self.gemini_embedding_model
        }
    
    def get_redis_config(self) -> dict:
        """Get Redis configuration"""
        return {
            "host": self.redis_host,
            "port": self.redis_port,
            "password": self.redis_password,
            "db": self.redis_db
        }
    
    def get_audio_config(self) -> dict:
        """Get audio configuration"""
        return {
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "chunk_size": self.chunk_size
        }
