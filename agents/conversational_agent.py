"""
Enhanced Conversational AI Agent with Barge-in and Turn-taking
Supports interruptible TTS, scripted dialogs, and graceful conversation flow
"""

import asyncio
import logging
from typing import Dict, Optional, List, Any, Callable, Union
from datetime import datetime, timedelta
import structlog
import json
from dataclasses import dataclass, field
from enum import Enum
import uuid
import time

import google.generativeai as genai
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RunContext,
    function_tool,
    WorkerOptions
)
# from livekit.agents.voice import VoiceAssistant  # TODO: Update to new API
from livekit.plugins import deepgram, elevenlabs, silero
from livekit import rtc

from config.settings import Settings

logger = structlog.get_logger(__name__)


class ConversationState(Enum):
    """Conversation state machine"""
    INITIALIZING = "initializing"
    GREETING = "greeting"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    WAITING_FOR_RESPONSE = "waiting_for_response"
    INTERRUPTED = "interrupted"
    TRANSFERRING = "transferring"
    ENDING = "ending"
    ENDED = "ended"


class DialogType(Enum):
    """Dialog execution types"""
    SCRIPTED = "scripted"
    LLM_BASED = "llm_based"
    HYBRID = "hybrid"


@dataclass
class ConversationTurn:
    """Individual conversation turn"""
    turn_id: str
    speaker: str  # "user" or "agent"
    content: str
    timestamp: datetime
    duration: float = 0.0
    confidence: float = 0.0
    interrupted: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScriptedDialog:
    """Scripted dialog definition"""
    dialog_id: str
    name: str
    steps: List[Dict[str, Any]]
    current_step: int = 0
    variables: Dict[str, Any] = field(default_factory=dict)
    conditions: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationContext:
    """Conversation context and memory"""
    conversation_id: str
    user_id: Optional[str]
    session_start: datetime
    turns: List[ConversationTurn]
    current_state: ConversationState
    dialog_type: DialogType
    scripted_dialog: Optional[ScriptedDialog]
    user_profile: Dict[str, Any] = field(default_factory=dict)
    conversation_summary: str = ""
    intent_history: List[str] = field(default_factory=list)
    sentiment_score: float = 0.0
    custom_data: Dict[str, Any] = field(default_factory=dict)


class InterruptibleTTS:
    """TTS system with barge-in support"""
    
    def __init__(self, tts_engine, vad_engine):
        self.tts_engine = tts_engine
        self.vad_engine = vad_engine
        self.current_synthesis = None
        self.is_speaking = False
        self.interrupt_callbacks: List[Callable] = []
        
    async def synthesize_interruptible(self, text: str, voice_settings: Dict = None) -> Any:
        """Synthesize speech with interruption capability"""
        logger.info("Starting interruptible TTS", text=text[:50])
        
        try:
            self.is_speaking = True
            
            # Create TTS stream
            tts_stream = self.tts_engine.synthesize(text, **(voice_settings or {}))
            
            # Monitor for interruptions during synthesis
            interrupt_task = asyncio.create_task(self._monitor_for_interruption())
            synthesis_task = asyncio.create_task(self._stream_with_interruption_check(tts_stream))
            
            # Wait for either completion or interruption
            done, pending = await asyncio.wait(
                [interrupt_task, synthesis_task],
                return_when=asyncio.FIRST_COMPLETED
            )
            
            # Cancel pending tasks
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            
            # Check if interrupted
            if interrupt_task in done:
                logger.info("TTS interrupted by user speech")
                await self._handle_interruption()
                return None
            
            logger.info("TTS completed successfully")
            return synthesis_task.result()
            
        finally:
            self.is_speaking = False
    
    async def _monitor_for_interruption(self):
        """Monitor VAD for user speech during TTS"""
        while self.is_speaking:
            try:
                # Check VAD for user speech
                if await self._detect_user_speech():
                    logger.info("User speech detected during TTS")
                    break
                
                await asyncio.sleep(0.1)  # Check every 100ms
                
            except asyncio.CancelledError:
                break
    
    async def _detect_user_speech(self) -> bool:
        """Detect if user is speaking (simplified implementation)"""
        # In a real implementation, this would integrate with LiveKit's VAD
        # and check audio levels/speech detection
        return False  # Placeholder
    
    async def _stream_with_interruption_check(self, tts_stream):
        """Stream TTS audio while checking for interruptions"""
        chunks = []
        async for chunk in tts_stream:
            if not self.is_speaking:  # Check if interrupted
                break
            chunks.append(chunk)
            await asyncio.sleep(0.01)  # Small delay for responsiveness
        
        return chunks
    
    async def _handle_interruption(self):
        """Handle TTS interruption"""
        self.is_speaking = False
        
        # Notify interrupt callbacks
        for callback in self.interrupt_callbacks:
            try:
                await callback()
            except Exception as e:
                logger.error("Error in interrupt callback", error=str(e))
    
    def add_interrupt_callback(self, callback: Callable):
        """Add callback for interruption events"""
        self.interrupt_callbacks.append(callback)


class TurnTakingManager:
    """Manages conversation turn-taking"""
    
    def __init__(self, vad_sensitivity: float = 0.6):
        self.vad_sensitivity = vad_sensitivity
        self.speech_timeout = 2.0  # Seconds of silence before turn ends
        self.min_speech_duration = 0.5  # Minimum speech duration
        self.is_user_speaking = False
        self.speech_start_time: Optional[float] = None
        self.last_speech_end: Optional[float] = None
        
    async def detect_turn_start(self) -> bool:
        """Detect start of user turn"""
        if not self.is_user_speaking:
            self.is_user_speaking = True
            self.speech_start_time = time.time()
            logger.debug("User turn started")
            return True
        return False
    
    async def detect_turn_end(self) -> bool:
        """Detect end of user turn"""
        if self.is_user_speaking:
            current_time = time.time()
            
            # Check if minimum speech duration met
            if (self.speech_start_time and 
                current_time - self.speech_start_time >= self.min_speech_duration):
                
                # Check for silence timeout
                if (self.last_speech_end and 
                    current_time - self.last_speech_end >= self.speech_timeout):
                    
                    self.is_user_speaking = False
                    self.last_speech_end = current_time
                    logger.debug("User turn ended")
                    return True
        
        return False
    
    async def should_agent_speak(self) -> bool:
        """Determine if agent should start speaking"""
        return not self.is_user_speaking
    
    def reset(self):
        """Reset turn-taking state"""
        self.is_user_speaking = False
        self.speech_start_time = None
        self.last_speech_end = None


class ScriptedDialogEngine:
    """Engine for executing scripted dialogs"""
    
    def __init__(self):
        self.dialogs: Dict[str, ScriptedDialog] = {}
        self.load_default_dialogs()
    
    def load_default_dialogs(self):
        """Load default scripted dialogs"""
        # Customer service greeting dialog
        customer_service_dialog = ScriptedDialog(
            dialog_id="customer_service_greeting",
            name="Customer Service Greeting",
            steps=[
                {
                    "type": "speak",
                    "text": "Hello! Thank you for calling. How can I help you today?",
                    "wait_for_response": True
                },
                {
                    "type": "listen",
                    "timeout": 10,
                    "next_on_timeout": "timeout_prompt"
                },
                {
                    "type": "process_intent",
                    "intents": {
                        "billing": "billing_dialog",
                        "support": "support_dialog",
                        "sales": "sales_dialog"
                    },
                    "default": "general_assistance"
                }
            ]
        )
        self.dialogs["customer_service_greeting"] = customer_service_dialog
        
        # Appointment booking dialog
        appointment_dialog = ScriptedDialog(
            dialog_id="appointment_booking",
            name="Appointment Booking",
            steps=[
                {
                    "type": "speak",
                    "text": "I'd be happy to help you schedule an appointment. What type of service do you need?",
                    "wait_for_response": True
                },
                {
                    "type": "collect_info",
                    "field": "service_type",
                    "validation": ["haircut", "consultation", "checkup", "maintenance"]
                },
                {
                    "type": "speak",
                    "text": "Great! What date would work best for you?",
                    "wait_for_response": True
                },
                {
                    "type": "collect_info",
                    "field": "preferred_date",
                    "validation": "date_format"
                },
                {
                    "type": "speak",
                    "text": "Perfect! I have availability on {preferred_date}. What time would you prefer?",
                    "wait_for_response": True
                },
                {
                    "type": "collect_info",
                    "field": "preferred_time",
                    "validation": "time_format"
                },
                {
                    "type": "confirm_booking",
                    "template": "I've scheduled your {service_type} appointment for {preferred_date} at {preferred_time}. Your confirmation number is {booking_id}."
                }
            ]
        )
        self.dialogs["appointment_booking"] = appointment_dialog
    
    async def execute_step(self, dialog: ScriptedDialog, context: ConversationContext) -> Dict[str, Any]:
        """Execute current dialog step"""
        if dialog.current_step >= len(dialog.steps):
            return {"action": "complete"}
        
        step = dialog.steps[dialog.current_step]
        step_type = step.get("type")
        
        logger.info("Executing dialog step", dialog_id=dialog.dialog_id, 
                   step=dialog.current_step, type=step_type)
        
        if step_type == "speak":
            return await self._handle_speak_step(step, dialog, context)
        elif step_type == "listen":
            return await self._handle_listen_step(step, dialog, context)
        elif step_type == "process_intent":
            return await self._handle_intent_step(step, dialog, context)
        elif step_type == "collect_info":
            return await self._handle_collect_step(step, dialog, context)
        elif step_type == "confirm_booking":
            return await self._handle_booking_step(step, dialog, context)
        else:
            logger.warning("Unknown dialog step type", type=step_type)
            return {"action": "next"}
    
    async def _handle_speak_step(self, step: Dict, dialog: ScriptedDialog, context: ConversationContext) -> Dict[str, Any]:
        """Handle speak step"""
        text = step.get("text", "")
        
        # Template substitution
        text = self._substitute_variables(text, dialog.variables)
        
        return {
            "action": "speak",
            "text": text,
            "wait_for_response": step.get("wait_for_response", False),
            "next": "next" if not step.get("wait_for_response") else "wait"
        }
    
    async def _handle_listen_step(self, step: Dict, dialog: ScriptedDialog, context: ConversationContext) -> Dict[str, Any]:
        """Handle listen step"""
        return {
            "action": "listen",
            "timeout": step.get("timeout", 10),
            "next_on_timeout": step.get("next_on_timeout", "next")
        }
    
    async def _handle_intent_step(self, step: Dict, dialog: ScriptedDialog, context: ConversationContext) -> Dict[str, Any]:
        """Handle intent processing step"""
        # This would integrate with intent detection
        return {
            "action": "process_intent",
            "intents": step.get("intents", {}),
            "default": step.get("default", "next")
        }
    
    async def _handle_collect_step(self, step: Dict, dialog: ScriptedDialog, context: ConversationContext) -> Dict[str, Any]:
        """Handle information collection step"""
        return {
            "action": "collect_info",
            "field": step.get("field"),
            "validation": step.get("validation"),
            "retry_prompt": step.get("retry_prompt", "I didn't catch that. Could you please repeat?")
        }
    
    async def _handle_booking_step(self, step: Dict, dialog: ScriptedDialog, context: ConversationContext) -> Dict[str, Any]:
        """Handle booking confirmation step"""
        template = step.get("template", "")
        confirmation_text = self._substitute_variables(template, dialog.variables)
        
        # Generate booking ID
        dialog.variables["booking_id"] = f"BK{uuid.uuid4().hex[:8].upper()}"
        
        return {
            "action": "speak",
            "text": confirmation_text,
            "complete": True
        }
    
    def _substitute_variables(self, text: str, variables: Dict[str, Any]) -> str:
        """Substitute dialog variables in text"""
        for key, value in variables.items():
            text = text.replace(f"{{{key}}}", str(value))
        return text
    
    def advance_step(self, dialog: ScriptedDialog):
        """Advance to next dialog step"""
        dialog.current_step += 1
    
    def jump_to_step(self, dialog: ScriptedDialog, step_name: str):
        """Jump to named step in dialog"""
        for i, step in enumerate(dialog.steps):
            if step.get("name") == step_name:
                dialog.current_step = i
                break


class ConversationalAgent:
    """Enhanced conversational AI agent with barge-in and turn-taking"""
    
    def __init__(self, agent_id: str, settings: Settings):
        self.agent_id = agent_id
        self.settings = settings
        
        # Initialize AI components
        genai.configure(api_key=settings.gemini_api_key)
        self.gemini_model = genai.GenerativeModel(settings.gemini_model)
        
        # Conversation management
        self.context: Optional[ConversationContext] = None
        self.current_state = ConversationState.INITIALIZING
        
        # Dialog engines
        self.scripted_engine = ScriptedDialogEngine()
        
        # Conversation components
        self.interruptible_tts: Optional[InterruptibleTTS] = None
        self.turn_manager = TurnTakingManager()
        
        # Voice assistant
        self.voice_assistant: Optional[VoiceAssistant] = None
        
        logger.info("Conversational agent initialized", agent_id=agent_id)
    
    async def initialize_session(self, session: AgentSession, room: rtc.Room, 
                                conversation_id: str, dialog_type: DialogType = DialogType.LLM_BASED):
        """Initialize conversation session"""
        logger.info("Initializing conversation session", conversation_id=conversation_id)
        
        # Create conversation context
        self.context = ConversationContext(
            conversation_id=conversation_id,
            user_id=None,  # Could be extracted from room metadata
            session_start=datetime.utcnow(),
            turns=[],
            current_state=ConversationState.INITIALIZING,
            dialog_type=dialog_type,
            scripted_dialog=None
        )
        
        # Initialize interruptible TTS
        self.interruptible_tts = InterruptibleTTS(
            tts_engine=session.tts,
            vad_engine=session.vad
        )
        
        # Add interrupt callback
        self.interruptible_tts.add_interrupt_callback(self._handle_speech_interruption)
        
        # Create voice assistant with enhanced configuration
        self.voice_assistant = VoiceAssistant(
            vad=session.vad,
            stt=session.stt,
            llm=self._create_enhanced_llm(),
            tts=session.tts,
            chat_ctx=self._create_chat_context(),
            will_synthesize_assistant_reply=self._will_synthesize_reply,
            before_llm_cb=self._before_llm_callback,
            before_tts_cb=self._before_tts_callback
        )
        
        # Start conversation
        await self._start_conversation(session, room)
    
    async def _start_conversation(self, session: AgentSession, room: rtc.Room):
        """Start the conversation"""
        logger.info("Starting conversation", conversation_id=self.context.conversation_id)
        
        self.current_state = ConversationState.GREETING
        
        # Choose dialog type
        if self.context.dialog_type == DialogType.SCRIPTED:
            await self._start_scripted_dialog()
        elif self.context.dialog_type == DialogType.LLM_BASED:
            await self._start_llm_conversation()
        else:  # HYBRID
            await self._start_hybrid_conversation()
        
        # Start voice assistant
        await self.voice_assistant.start(room)
    
    async def _start_scripted_dialog(self):
        """Start scripted dialog flow"""
        # Load default customer service dialog
        dialog_id = "customer_service_greeting"
        self.context.scripted_dialog = self.scripted_engine.dialogs.get(dialog_id)
        
        if self.context.scripted_dialog:
            await self._execute_dialog_step()
    
    async def _start_llm_conversation(self):
        """Start LLM-based conversation"""
        greeting = await self._generate_personalized_greeting()
        await self._speak_with_interruption(greeting)
    
    async def _start_hybrid_conversation(self):
        """Start hybrid conversation (scripted + LLM)"""
        # Start with scripted greeting, then switch to LLM
        await self._start_scripted_dialog()
    
    async def _execute_dialog_step(self):
        """Execute current scripted dialog step"""
        if not self.context.scripted_dialog:
            return
        
        result = await self.scripted_engine.execute_step(
            self.context.scripted_dialog, 
            self.context
        )
        
        action = result.get("action")
        
        if action == "speak":
            await self._speak_with_interruption(result.get("text", ""))
            if result.get("wait_for_response"):
                self.current_state = ConversationState.WAITING_FOR_RESPONSE
            else:
                self.scripted_engine.advance_step(self.context.scripted_dialog)
                await self._execute_dialog_step()
        
        elif action == "listen":
            self.current_state = ConversationState.LISTENING
            # Set timeout for listening
            timeout = result.get("timeout", 10)
            asyncio.create_task(self._handle_listen_timeout(timeout))
        
        elif action == "complete":
            logger.info("Dialog completed", dialog_id=self.context.scripted_dialog.dialog_id)
            self.current_state = ConversationState.ENDING
    
    async def _speak_with_interruption(self, text: str):
        """Speak with interruption support"""
        self.current_state = ConversationState.SPEAKING
        
        logger.info("Speaking with interruption support", text=text[:50])
        
        if self.interruptible_tts:
            result = await self.interruptible_tts.synthesize_interruptible(text)
            
            if result is None:  # Interrupted
                self.current_state = ConversationState.INTERRUPTED
                await self._handle_speech_interruption()
            else:
                self.current_state = ConversationState.LISTENING
    
    async def _handle_speech_interruption(self):
        """Handle speech interruption by user"""
        logger.info("Handling speech interruption")
        
        self.current_state = ConversationState.INTERRUPTED
        
        # Stop current TTS
        if self.interruptible_tts:
            self.interruptible_tts.is_speaking = False
        
        # Switch to listening mode
        self.current_state = ConversationState.LISTENING
    
    async def _handle_listen_timeout(self, timeout: float):
        """Handle listening timeout"""
        await asyncio.sleep(timeout)
        
        if self.current_state == ConversationState.LISTENING:
            logger.info("Listen timeout occurred")
            
            # Prompt user for response
            await self._speak_with_interruption("I didn't hear anything. Are you still there?")
    
    async def _before_llm_callback(self, chat_ctx, user_msg):
        """Called before LLM processing"""
        logger.info("Processing user message", message=user_msg)
        
        self.current_state = ConversationState.PROCESSING
        
        # Record conversation turn
        turn = ConversationTurn(
            turn_id=str(uuid.uuid4()),
            speaker="user",
            content=user_msg,
            timestamp=datetime.utcnow()
        )
        
        self.context.turns.append(turn)
        
        # Update context with conversation history
        return self._enhance_chat_context(chat_ctx, user_msg)
    
    async def _before_tts_callback(self, tts_source):
        """Called before TTS synthesis"""
        logger.info("Synthesizing agent response")
        
        # Record agent turn
        turn = ConversationTurn(
            turn_id=str(uuid.uuid4()),
            speaker="agent",
            content=tts_source.text,
            timestamp=datetime.utcnow()
        )
        
        self.context.turns.append(turn)
        
        return tts_source
    
    async def _will_synthesize_reply(self, message) -> bool:
        """Determine if agent should synthesize reply"""
        # Check turn-taking rules
        should_speak = await self.turn_manager.should_agent_speak()
        
        if not should_speak:
            logger.info("Agent waiting for user to finish speaking")
            return False
        
        return True
    
    def _create_enhanced_llm(self):
        """Create enhanced LLM with conversation awareness"""
        class EnhancedGeminiLLM:
            def __init__(self, model, context):
                self.model = model
                self.context = context
            
            async def chat(self, messages, temperature=0.7):
                try:
                    # Enhance prompt with conversation context
                    enhanced_prompt = self._build_context_aware_prompt(messages)
                    
                    response = await asyncio.to_thread(
                        self.model.generate_content,
                        enhanced_prompt,
                        generation_config=genai.types.GenerationConfig(
                            temperature=temperature,
                            max_output_tokens=200
                        )
                    )
                    
                    return response.text
                    
                except Exception as e:
                    logger.error("Enhanced LLM error", error=str(e))
                    return "I apologize, but I'm having trouble processing your request right now."
            
            def _build_context_aware_prompt(self, messages):
                """Build context-aware prompt"""
                context_info = ""
                
                if self.context and self.context.turns:
                    # Add conversation summary
                    context_info += f"Conversation context: {len(self.context.turns)} turns so far. "
                    
                    # Add recent turns for context
                    recent_turns = self.context.turns[-3:] if len(self.context.turns) > 3 else self.context.turns
                    context_info += "Recent conversation: "
                    for turn in recent_turns:
                        context_info += f"{turn.speaker}: {turn.content} "
                
                # Build full prompt
                prompt_parts = [context_info] if context_info else []
                
                for msg in messages:
                    if msg.get("role") == "system":
                        prompt_parts.append(f"System: {msg.get('content', '')}")
                    elif msg.get("role") == "user":
                        prompt_parts.append(f"User: {msg.get('content', '')}")
                    elif msg.get("role") == "assistant":
                        prompt_parts.append(f"Assistant: {msg.get('content', '')}")
                
                return "\n".join(prompt_parts)
        
        return EnhancedGeminiLLM(self.gemini_model, self.context)
    
    def _create_chat_context(self):
        """Create initial chat context"""
        return [
            {
                "role": "system",
                "content": """You are a helpful and professional AI assistant. 
                
                Guidelines:
                - Keep responses concise and natural for voice conversation
                - Be empathetic and understanding
                - Ask clarifying questions when needed
                - Handle interruptions gracefully
                - Maintain conversation flow naturally
                - Use the user's name when known
                - Remember conversation context
                
                You support both scripted dialogs and natural conversation.
                Adapt your responses based on the conversation flow and user needs."""
            }
        ]
    
    def _enhance_chat_context(self, chat_ctx, user_msg):
        """Enhance chat context with conversation state"""
        # Add conversation state information
        state_info = {
            "role": "system",
            "content": f"Current conversation state: {self.current_state.value}. "
                      f"Conversation has {len(self.context.turns)} turns. "
                      f"Dialog type: {self.context.dialog_type.value}."
        }
        
        enhanced_ctx = chat_ctx + [state_info]
        return enhanced_ctx
    
    async def _generate_personalized_greeting(self) -> str:
        """Generate personalized greeting"""
        try:
            prompt = """Generate a brief, natural greeting for a voice conversation. 
            Make it warm and professional. Keep it under 15 words.
            Don't mention specific names or numbers."""
            
            response = await asyncio.to_thread(
                self.gemini_model.generate_content,
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.8,
                    max_output_tokens=50
                )
            )
            
            return response.text.strip()
            
        except Exception as e:
            logger.error("Failed to generate greeting", error=str(e))
            return "Hello! How can I help you today?"
    
    async def handle_user_input(self, text: str, confidence: float = 1.0):
        """Handle user speech input"""
        logger.info("Handling user input", text=text, confidence=confidence)
        
        # Update turn-taking
        await self.turn_manager.detect_turn_start()
        
        # Process based on current state
        if self.current_state == ConversationState.WAITING_FOR_RESPONSE:
            if self.context.dialog_type == DialogType.SCRIPTED and self.context.scripted_dialog:
                await self._handle_scripted_response(text)
            else:
                # Let voice assistant handle LLM response
                pass
        
        # Always record the turn
        turn = ConversationTurn(
            turn_id=str(uuid.uuid4()),
            speaker="user",
            content=text,
            timestamp=datetime.utcnow(),
            confidence=confidence
        )
        
        self.context.turns.append(turn)
    
    async def _handle_scripted_response(self, text: str):
        """Handle user response in scripted dialog"""
        if not self.context.scripted_dialog:
            return
        
        current_step = self.context.scripted_dialog.steps[self.context.scripted_dialog.current_step]
        
        if current_step.get("type") == "collect_info":
            field = current_step.get("field")
            self.context.scripted_dialog.variables[field] = text
            
            # Advance to next step
            self.scripted_engine.advance_step(self.context.scripted_dialog)
            await self._execute_dialog_step()
    
    async def switch_to_llm_mode(self):
        """Switch from scripted to LLM mode"""
        logger.info("Switching to LLM conversation mode")
        
        self.context.dialog_type = DialogType.LLM_BASED
        self.context.scripted_dialog = None
        self.current_state = ConversationState.LISTENING
    
    async def end_conversation(self):
        """End the conversation gracefully"""
        logger.info("Ending conversation", conversation_id=self.context.conversation_id)
        
        self.current_state = ConversationState.ENDING
        
        # Generate conversation summary
        if self.context.turns:
            summary = await self._generate_conversation_summary()
            self.context.conversation_summary = summary
        
        self.current_state = ConversationState.ENDED
    
    async def _generate_conversation_summary(self) -> str:
        """Generate conversation summary"""
        try:
            turns_text = "\n".join([
                f"{turn.speaker}: {turn.content}" 
                for turn in self.context.turns[-10:]  # Last 10 turns
            ])
            
            prompt = f"""Summarize this conversation in 2-3 sentences:

{turns_text}

Focus on: key topics discussed, user needs, any resolutions or next steps."""
            
            response = await asyncio.to_thread(
                self.gemini_model.generate_content,
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=100
                )
            )
            
            return response.text.strip()
            
        except Exception as e:
            logger.error("Failed to generate summary", error=str(e))
            return "Conversation completed successfully."
    
    def get_conversation_metrics(self) -> Dict[str, Any]:
        """Get conversation performance metrics"""
        if not self.context:
            return {}
        
        total_turns = len(self.context.turns)
        user_turns = len([t for t in self.context.turns if t.speaker == "user"])
        agent_turns = len([t for t in self.context.turns if t.speaker == "agent"])
        
        duration = datetime.utcnow() - self.context.session_start
        
        return {
            "conversation_id": self.context.conversation_id,
            "total_turns": total_turns,
            "user_turns": user_turns,
            "agent_turns": agent_turns,
            "duration_seconds": duration.total_seconds(),
            "dialog_type": self.context.dialog_type.value,
            "current_state": self.current_state.value,
            "interruptions": len([t for t in self.context.turns if t.interrupted]),
            "average_confidence": sum(t.confidence for t in self.context.turns) / max(total_turns, 1)
        }
