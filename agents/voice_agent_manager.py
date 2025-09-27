"""
Voice Agent Manager for AI-Powered Call Handling
Manages concurrent voice agents using Gemini API and LiveKit Agents
"""

import asyncio
import logging
from typing import Dict, Optional, List, Any, Callable
from datetime import datetime, timedelta
import structlog
import uuid
from dataclasses import dataclass, field
from enum import Enum
import json
import traceback

import google.generativeai as genai
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RunContext,
    function_tool,
    WorkerOptions
)
from livekit.plugins import deepgram, elevenlabs, silero
import redis.asyncio as redis

from media.livekit_manager import LiveKitManager
from monitoring.metrics import MetricsCollector
from config.settings import Settings

logger = structlog.get_logger(__name__)


class AgentState(Enum):
    """Agent state enumeration"""
    INITIALIZING = "initializing"
    READY = "ready"
    ACTIVE = "active"
    PROCESSING = "processing"
    ENDING = "ending"
    ENDED = "ended"
    ERROR = "error"


@dataclass
class VoiceAgent:
    """Voice agent instance"""
    agent_id: str
    call_sid: str
    session_id: str
    participant_name: str
    room_name: str
    state: AgentState
    created_at: datetime
    last_activity: datetime
    conversation_turns: int = 0
    total_speech_time: float = 0.0
    context: Dict[str, Any] = field(default_factory=dict)
    agent_session: Optional[AgentSession] = None
    job_context: Optional[JobContext] = None


class VoiceAgentManager:
    """Manages multiple concurrent voice AI agents"""
    
    def __init__(self, livekit_manager: LiveKitManager, redis_client: redis.Redis,
                 metrics_collector: MetricsCollector, max_concurrent_calls: int = 100):
        """Initialize voice agent manager"""
        self.livekit_manager = livekit_manager
        self.redis_client = redis_client
        self.metrics_collector = metrics_collector
        self.max_concurrent_calls = max_concurrent_calls
        self.settings = Settings()
        
        # Configure Gemini API
        genai.configure(api_key=self.settings.gemini_api_key)
        self.gemini_model = genai.GenerativeModel(self.settings.gemini_model)
        
        # Active agents tracking
        self.active_agents: Dict[str, VoiceAgent] = {}
        self.is_running = False
        self.agent_tasks: Dict[str, asyncio.Task] = {}
        self.cleanup_task: Optional[asyncio.Task] = None
        
        # Agent configuration
        self.agent_instructions = self._get_agent_instructions()
        
        logger.info("Voice agent manager initialized", max_concurrent_calls=max_concurrent_calls)
    
    async def start(self):
        """Start the voice agent manager"""
        logger.info("Starting voice agent manager")
        
        try:
            self.is_running = True
            
            # Start cleanup task
            self.cleanup_task = asyncio.create_task(self._cleanup_task())
            
            logger.info("Voice agent manager started successfully")
            
        except Exception as e:
            logger.error("Failed to start voice agent manager", error=str(e))
            raise
    
    async def stop(self):
        """Stop the voice agent manager"""
        logger.info("Stopping voice agent manager")
        
        self.is_running = False
        
        # Cancel cleanup task
        if self.cleanup_task:
            self.cleanup_task.cancel()
            try:
                await self.cleanup_task
            except asyncio.CancelledError:
                pass
        
        # Stop all active agents
        for agent_id in list(self.active_agents.keys()):
            await self.end_call(self.active_agents[agent_id].call_sid)
        
        logger.info("Voice agent manager stopped")
    
    async def handle_call(self, call_sid: str, session_id: str, from_number: str, to_number: str):
        """Handle incoming call with voice agent"""
        logger.info("Handling call with voice agent", call_sid=call_sid, 
                   from_number=from_number)
        
        try:
            # Check concurrent call limit
            if len(self.active_agents) >= self.max_concurrent_calls:
                logger.warning("Maximum concurrent calls reached", 
                              current_calls=len(self.active_agents),
                              max_calls=self.max_concurrent_calls)
                raise Exception("Maximum concurrent calls reached")
            
            # Get session information
            session = await self.livekit_manager.get_session(session_id)
            if not session:
                raise Exception(f"Session not found: {session_id}")
            
            # Create voice agent
            agent_id = str(uuid.uuid4())
            voice_agent = VoiceAgent(
                agent_id=agent_id,
                call_sid=call_sid,
                session_id=session_id,
                participant_name=session.participant_name,
                room_name=session.room_name,
                state=AgentState.INITIALIZING,
                created_at=datetime.utcnow(),
                last_activity=datetime.utcnow(),
                context={
                    "from_number": from_number,
                    "to_number": to_number,
                    "session_start": datetime.utcnow().isoformat()
                }
            )
            
            self.active_agents[agent_id] = voice_agent
            
            # Start agent task
            self.agent_tasks[agent_id] = asyncio.create_task(
                self._run_agent(voice_agent)
            )
            
            # Update metrics
            await self.metrics_collector.increment_counter("voice_agents_created")
            
            logger.info("Voice agent created", agent_id=agent_id, call_sid=call_sid)
            
        except Exception as e:
            logger.error("Failed to handle call", call_sid=call_sid, error=str(e))
            raise
    
    async def end_call(self, call_sid: str) -> bool:
        """End a call and cleanup agent"""
        logger.info("Ending call", call_sid=call_sid)
        
        try:
            # Find agent by call_sid
            agent_id = None
            for aid, agent in self.active_agents.items():
                if agent.call_sid == call_sid:
                    agent_id = aid
                    break
            
            if not agent_id:
                logger.warning("Agent not found for call", call_sid=call_sid)
                return False
            
            voice_agent = self.active_agents[agent_id]
            voice_agent.state = AgentState.ENDING
            
            # Cancel agent task
            if agent_id in self.agent_tasks:
                self.agent_tasks[agent_id].cancel()
                try:
                    await self.agent_tasks[agent_id]
                except asyncio.CancelledError:
                    pass
                del self.agent_tasks[agent_id]
            
            # End agent session
            if voice_agent.agent_session:
                try:
                    await voice_agent.agent_session.end()
                except Exception as e:
                    logger.warning("Failed to end agent session", agent_id=agent_id, error=str(e))
            
            # Cleanup LiveKit session
            await self.livekit_manager.end_call_session(voice_agent.session_id)
            
            # Archive agent data
            await self._archive_agent_data(voice_agent)
            
            # Remove from active agents
            del self.active_agents[agent_id]
            
            # Update metrics
            await self.metrics_collector.decrement_counter("active_voice_agents")
            
            logger.info("Call ended successfully", call_sid=call_sid, agent_id=agent_id)
            return True
            
        except Exception as e:
            logger.error("Failed to end call", call_sid=call_sid, error=str(e))
            return False
    
    async def _run_agent(self, voice_agent: VoiceAgent):
        """Run the voice agent for a call"""
        logger.info("Starting voice agent", agent_id=voice_agent.agent_id)
        
        try:
            voice_agent.state = AgentState.READY
            
            # Create AI agent with tools
            ai_agent = Agent(
                instructions=self.agent_instructions,
                tools=[
                    self._get_weather_tool(),
                    self._get_time_tool(),
                    self._get_transfer_tool(),
                    self._get_appointment_tool()
                ]
            )
            
            # Create agent session with Gemini-optimized configuration
            agent_session = AgentSession(
                vad=silero.VAD.load(),
                stt=deepgram.STT(
                    model="nova-2",
                    language="en",
                    interim_results=True,
                    punctuate=True,
                    profanity_filter=False
                ),
                llm=self._create_gemini_llm_adapter(),
                tts=elevenlabs.TTS(
                    voice=self.settings.voice_id,
                    model="eleven_turbo_v2_5"
                )
            )
            
            voice_agent.agent_session = agent_session
            voice_agent.state = AgentState.ACTIVE
            
            # Connect to LiveKit room
            job_context = JobContext()
            await job_context.connect(
                url=self.livekit_manager.url,
                token=await self.livekit_manager.create_participant_token(
                    voice_agent.room_name,
                    "ai-agent"
                )
            )
            
            voice_agent.job_context = job_context
            
            # Start agent session
            await agent_session.start(agent=ai_agent, room=job_context.room)
            
            # Generate initial greeting
            greeting = await self._generate_personalized_greeting(voice_agent)
            await agent_session.generate_reply(instructions=greeting)
            
            # Monitor agent activity
            await self._monitor_agent_activity(voice_agent)
            
        except asyncio.CancelledError:
            logger.info("Voice agent cancelled", agent_id=voice_agent.agent_id)
        except Exception as e:
            logger.error("Voice agent error", agent_id=voice_agent.agent_id, 
                        error=str(e), traceback=traceback.format_exc())
            voice_agent.state = AgentState.ERROR
        finally:
            voice_agent.state = AgentState.ENDED
            logger.info("Voice agent ended", agent_id=voice_agent.agent_id)
    
    def _create_gemini_llm_adapter(self):
        """Create LLM adapter for Gemini API (following user memory)"""
        # This is a simplified adapter - in production you'd create a proper LLM plugin
        class GeminiLLMAdapter:
            def __init__(self, model):
                self.model = model
            
            async def chat(self, messages, temperature=0.7):
                try:
                    # Convert messages to Gemini format
                    prompt = self._convert_messages_to_prompt(messages)
                    
                    # Generate response using Gemini
                    response = await asyncio.to_thread(
                        self.model.generate_content,
                        prompt,
                        generation_config=genai.types.GenerationConfig(
                            temperature=temperature,
                            max_output_tokens=150  # Keep responses concise for voice
                        )
                    )
                    
                    return response.text
                    
                except Exception as e:
                    logger.error("Gemini API error", error=str(e))
                    return "I apologize, but I'm having trouble processing your request right now."
            
            def _convert_messages_to_prompt(self, messages):
                prompt_parts = []
                for msg in messages:
                    if msg.get("role") == "system":
                        prompt_parts.append(f"System: {msg.get('content', '')}")
                    elif msg.get("role") == "user":
                        prompt_parts.append(f"User: {msg.get('content', '')}")
                    elif msg.get("role") == "assistant":
                        prompt_parts.append(f"Assistant: {msg.get('content', '')}")
                
                return "\n".join(prompt_parts)
        
        return GeminiLLMAdapter(self.gemini_model)
    
    @function_tool
    async def _get_weather_tool(self, context: RunContext, location: str):
        """Get weather information for a location"""
        logger.info("Weather tool called", location=location)
        
        # Simplified weather response
        return {
            "weather": "partly cloudy",
            "temperature": "72°F",
            "location": location,
            "forecast": "Clear skies expected throughout the day"
        }
    
    @function_tool
    async def _get_time_tool(self, context: RunContext, timezone: str = "UTC"):
        """Get current time in specified timezone"""
        logger.info("Time tool called", timezone=timezone)
        
        current_time = datetime.utcnow()
        return {
            "current_time": current_time.strftime("%I:%M %p"),
            "date": current_time.strftime("%B %d, %Y"),
            "timezone": timezone
        }
    
    @function_tool
    async def _get_transfer_tool(self, context: RunContext, department: str, reason: str):
        """Transfer call to another department"""
        logger.info("Transfer tool called", department=department, reason=reason)
        
        return {
            "transfer_initiated": True,
            "department": department,
            "estimated_wait": "2-3 minutes",
            "reason": reason
        }
    
    @function_tool
    async def _get_appointment_tool(self, context: RunContext, service: str, 
                                   preferred_date: str, preferred_time: str):
        """Schedule an appointment"""
        logger.info("Appointment tool called", service=service, 
                   preferred_date=preferred_date)
        
        return {
            "appointment_scheduled": True,
            "service": service,
            "date": preferred_date,
            "time": preferred_time,
            "confirmation_number": f"APT{uuid.uuid4().hex[:8].upper()}"
        }
    
    async def _generate_personalized_greeting(self, voice_agent: VoiceAgent) -> str:
        """Generate personalized greeting using Gemini"""
        try:
            prompt = f"""
            Generate a brief, friendly greeting for a voice call assistant. 
            The caller is from {voice_agent.context.get('from_number', 'unknown number')}.
            Keep it under 20 words and sound natural for a phone conversation.
            Don't mention phone numbers directly.
            """
            
            response = await asyncio.to_thread(
                self.gemini_model.generate_content,
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.8,
                    max_output_tokens=50
                )
            )
            
            return f"greet the user with: {response.text.strip()}"
            
        except Exception as e:
            logger.error("Failed to generate greeting", error=str(e))
            return "greet the user warmly and ask how you can help them today"
    
    async def _monitor_agent_activity(self, voice_agent: VoiceAgent):
        """Monitor agent activity and handle timeouts"""
        timeout_duration = self.settings.conversation_timeout
        
        while voice_agent.state == AgentState.ACTIVE:
            try:
                await asyncio.sleep(10)  # Check every 10 seconds
                
                # Check for inactivity timeout
                time_since_activity = datetime.utcnow() - voice_agent.last_activity
                if time_since_activity.total_seconds() > timeout_duration:
                    logger.info("Agent inactive timeout", agent_id=voice_agent.agent_id)
                    
                    # Send gentle prompt
                    if voice_agent.agent_session:
                        await voice_agent.agent_session.generate_reply(
                            instructions="politely ask if the caller is still there and if they need anything else"
                        )
                    
                    # Wait a bit more for response
                    await asyncio.sleep(15)
                    
                    # Check again
                    time_since_activity = datetime.utcnow() - voice_agent.last_activity
                    if time_since_activity.total_seconds() > (timeout_duration + 15):
                        logger.info("Ending call due to inactivity", agent_id=voice_agent.agent_id)
                        break
                
                # Update activity timestamp if agent is still active
                voice_agent.last_activity = datetime.utcnow()
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error monitoring agent", agent_id=voice_agent.agent_id, error=str(e))
    
    async def _archive_agent_data(self, voice_agent: VoiceAgent):
        """Archive agent conversation data to Redis"""
        try:
            agent_data = {
                "agent_id": voice_agent.agent_id,
                "call_sid": voice_agent.call_sid,
                "session_id": voice_agent.session_id,
                "created_at": voice_agent.created_at.isoformat(),
                "ended_at": datetime.utcnow().isoformat(),
                "conversation_turns": voice_agent.conversation_turns,
                "total_speech_time": voice_agent.total_speech_time,
                "context": voice_agent.context,
                "final_state": voice_agent.state.value
            }
            
            # Store in Redis with 24 hour expiration
            await self.redis_client.setex(
                f"agent_archive:{voice_agent.agent_id}",
                86400,  # 24 hours
                json.dumps(agent_data, default=str)
            )
            
            logger.info("Agent data archived", agent_id=voice_agent.agent_id)
            
        except Exception as e:
            logger.error("Failed to archive agent data", 
                        agent_id=voice_agent.agent_id, error=str(e))
    
    async def _cleanup_task(self):
        """Background cleanup task"""
        logger.info("Starting agent cleanup task")
        
        while self.is_running:
            try:
                await asyncio.sleep(60)  # Run every minute
                
                # Clean up stale agents
                current_time = datetime.utcnow()
                agents_to_cleanup = []
                
                for agent_id, agent in self.active_agents.items():
                    # Check for agents that have been inactive for too long
                    time_since_activity = current_time - agent.last_activity
                    if time_since_activity.total_seconds() > 3600:  # 1 hour
                        agents_to_cleanup.append(agent_id)
                
                for agent_id in agents_to_cleanup:
                    agent = self.active_agents[agent_id]
                    logger.info("Cleaning up stale agent", agent_id=agent_id)
                    await self.end_call(agent.call_sid)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in cleanup task", error=str(e))
        
        logger.info("Agent cleanup task ended")
    
    def _get_agent_instructions(self) -> str:
        """Get AI agent instructions"""
        return """
        You are a helpful and professional AI assistant for customer service calls.
        
        Guidelines:
        - Be friendly, polite, and professional
        - Keep responses concise and clear for voice conversation
        - Listen actively and ask clarifying questions when needed
        - Use the available tools when appropriate
        - If you cannot help with something, offer to transfer to a human agent
        - Maintain a natural conversation flow
        - Don't mention that you're an AI unless directly asked
        
        Available tools:
        - Weather information lookup
        - Current time and date
        - Call transfer to departments
        - Appointment scheduling
        
        Always prioritize the caller's needs and provide excellent customer service.
        """
    
    async def get_active_calls(self) -> List[Dict[str, Any]]:
        """Get list of active calls"""
        calls = []
        for agent in self.active_agents.values():
            calls.append({
                "call_sid": agent.call_sid,
                "agent_id": agent.agent_id,
                "participant_name": agent.participant_name,
                "state": agent.state.value,
                "created_at": agent.created_at.isoformat(),
                "conversation_turns": agent.conversation_turns,
                "total_speech_time": agent.total_speech_time
            })
        return calls
    
    def get_agent_count(self) -> int:
        """Get number of active agents"""
        return len(self.active_agents)
    
    async def get_agent_stats(self) -> Dict[str, Any]:
        """Get agent statistics"""
        states = {}
        for agent in self.active_agents.values():
            state = agent.state.value
            states[state] = states.get(state, 0) + 1
        
        return {
            "total_active": len(self.active_agents),
            "max_concurrent": self.max_concurrent_calls,
            "utilization": len(self.active_agents) / self.max_concurrent_calls * 100,
            "states": states,
            "timestamp": datetime.utcnow().isoformat()
        }
