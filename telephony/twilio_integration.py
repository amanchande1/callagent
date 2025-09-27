"""
Twilio Integration for PSTN Call Handling
Manages SIP trunks and call routing to LiveKit
"""

import asyncio
import logging
from typing import Dict, Optional, Any
from datetime import datetime
import structlog
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse, Connect, Stream
from twilio.base.exceptions import TwilioException
import aiohttp
import json

from media.livekit_manager import LiveKitManager
from config.settings import Settings

logger = structlog.get_logger(__name__)


class TwilioIntegration:
    """Manages Twilio SIP integration and call routing"""
    
    def __init__(self, account_sid: str, auth_token: str, livekit_manager: LiveKitManager):
        """Initialize Twilio integration"""
        self.account_sid = account_sid
        self.auth_token = auth_token
        self.livekit_manager = livekit_manager
        self.client = Client(account_sid, auth_token)
        self.active_calls: Dict[str, Dict] = {}
        self.settings = Settings()
        
        logger.info("Twilio integration initialized", account_sid=account_sid[:10] + "...")
    
    async def handle_incoming_call(self, call_sid: str, from_number: str, to_number: str) -> VoiceResponse:
        """Handle incoming PSTN call and route to LiveKit"""
        logger.info("Handling incoming call", call_sid=call_sid, from_number=from_number)
        
        try:
            # Create LiveKit room for the call
            room_name = f"call-{call_sid}"
            room = await self.livekit_manager.create_room(room_name)
            
            # Generate participant token for the caller
            token = await self.livekit_manager.create_participant_token(
                room_name=room_name,
                participant_name=f"caller-{from_number.replace('+', '')}"
            )
            
            # Store call information
            self.active_calls[call_sid] = {
                "from_number": from_number,
                "to_number": to_number,
                "room_name": room_name,
                "room_sid": room.sid,
                "token": token,
                "start_time": datetime.utcnow(),
                "status": "connecting"
            }
            
            # Create TwiML response to connect call to LiveKit
            response = VoiceResponse()
            
            # Add greeting message
            response.say("Please wait while we connect you to our AI assistant.", voice="alice")
            
            # Connect to LiveKit via WebSocket
            connect = Connect()
            connect.stream(
                url=f"wss://{self.settings.livekit_url.replace('wss://', '')}/twilio",
                name="livekit-stream"
            )
            
            # Add custom parameters for LiveKit connection
            connect.parameter(name="room_name", value=room_name)
            connect.parameter(name="token", value=token)
            connect.parameter(name="call_sid", value=call_sid)
            
            response.append(connect)
            
            # Add callback for call status
            response.say("Thank you for calling. Goodbye.", voice="alice")
            
            logger.info("TwiML response created", call_sid=call_sid, room_name=room_name)
            return response
            
        except Exception as e:
            logger.error("Failed to handle incoming call", call_sid=call_sid, error=str(e))
            
            # Fallback TwiML response
            response = VoiceResponse()
            response.say("We're sorry, but we're unable to connect your call at this time. Please try again later.", voice="alice")
            response.hangup()
            return response
    
    async def handle_webhook(self, webhook_data: Dict[str, Any]) -> Dict[str, Any]:
        """Handle Twilio webhook events"""
        event_type = webhook_data.get("StatusCallbackEvent", "unknown")
        call_sid = webhook_data.get("CallSid")
        
        logger.info("Webhook received", event_type=event_type, call_sid=call_sid)
        
        try:
            if event_type == "initiated":
                await self._handle_call_initiated(webhook_data)
            elif event_type == "ringing":
                await self._handle_call_ringing(webhook_data)
            elif event_type == "answered":
                await self._handle_call_answered(webhook_data)
            elif event_type == "completed":
                await self._handle_call_completed(webhook_data)
            elif event_type == "failed":
                await self._handle_call_failed(webhook_data)
            
            return {"status": "ok", "message": f"Processed {event_type} event"}
            
        except Exception as e:
            logger.error("Webhook processing failed", event_type=event_type, 
                        call_sid=call_sid, error=str(e))
            return {"status": "error", "message": str(e)}
    
    async def make_outbound_call(self, to_number: str, from_number: Optional[str] = None) -> str:
        """Make an outbound call"""
        if not from_number:
            from_number = self.settings.twilio_phone_number
        
        logger.info("Making outbound call", to_number=to_number, from_number=from_number)
        
        try:
            # Create TwiML for outbound call
            twiml_url = f"{self.settings.twilio_webhook_url}/twilio/outbound/{to_number}"
            
            call = self.client.calls.create(
                to=to_number,
                from_=from_number,
                url=twiml_url,
                status_callback=f"{self.settings.twilio_webhook_url}/twilio/webhook",
                status_callback_event=["initiated", "ringing", "answered", "completed", "failed"],
                status_callback_method="POST"
            )
            
            logger.info("Outbound call created", call_sid=call.sid, to_number=to_number)
            return call.sid
            
        except TwilioException as e:
            logger.error("Failed to create outbound call", to_number=to_number, error=str(e))
            raise
    
    async def end_call(self, call_sid: str) -> bool:
        """End an active call"""
        logger.info("Ending call", call_sid=call_sid)
        
        try:
            # Update call status in Twilio
            call = self.client.calls(call_sid).update(status="completed")
            
            # Clean up call data
            if call_sid in self.active_calls:
                call_data = self.active_calls[call_sid]
                
                # Clean up LiveKit room
                if "room_name" in call_data:
                    await self.livekit_manager.delete_room(call_data["room_name"])
                
                # Remove from active calls
                del self.active_calls[call_sid]
            
            logger.info("Call ended successfully", call_sid=call_sid)
            return True
            
        except TwilioException as e:
            logger.error("Failed to end call", call_sid=call_sid, error=str(e))
            return False
    
    async def get_call_status(self, call_sid: str) -> Optional[Dict]:
        """Get current call status"""
        try:
            call = self.client.calls(call_sid).fetch()
            return {
                "call_sid": call.sid,
                "status": call.status,
                "direction": call.direction,
                "from_number": call.from_,
                "to_number": call.to,
                "duration": call.duration,
                "start_time": call.start_time,
                "end_time": call.end_time
            }
        except TwilioException as e:
            logger.error("Failed to get call status", call_sid=call_sid, error=str(e))
            return None
    
    async def _handle_call_initiated(self, webhook_data: Dict):
        """Handle call initiated event"""
        call_sid = webhook_data.get("CallSid")
        logger.info("Call initiated", call_sid=call_sid)
        
        if call_sid in self.active_calls:
            self.active_calls[call_sid]["status"] = "initiated"
    
    async def _handle_call_ringing(self, webhook_data: Dict):
        """Handle call ringing event"""
        call_sid = webhook_data.get("CallSid")
        logger.info("Call ringing", call_sid=call_sid)
        
        if call_sid in self.active_calls:
            self.active_calls[call_sid]["status"] = "ringing"
    
    async def _handle_call_answered(self, webhook_data: Dict):
        """Handle call answered event"""
        call_sid = webhook_data.get("CallSid")
        logger.info("Call answered", call_sid=call_sid)
        
        if call_sid in self.active_calls:
            self.active_calls[call_sid]["status"] = "answered"
            self.active_calls[call_sid]["answer_time"] = datetime.utcnow()
    
    async def _handle_call_completed(self, webhook_data: Dict):
        """Handle call completed event"""
        call_sid = webhook_data.get("CallSid")
        duration = webhook_data.get("CallDuration", "0")
        
        logger.info("Call completed", call_sid=call_sid, duration=duration)
        
        if call_sid in self.active_calls:
            call_data = self.active_calls[call_sid]
            call_data["status"] = "completed"
            call_data["end_time"] = datetime.utcnow()
            call_data["duration"] = int(duration)
            
            # Clean up LiveKit room
            if "room_name" in call_data:
                await self.livekit_manager.delete_room(call_data["room_name"])
            
            # Archive call data (could store in database)
            logger.info("Call archived", call_sid=call_sid, duration=duration)
            
            # Remove from active calls
            del self.active_calls[call_sid]
    
    async def _handle_call_failed(self, webhook_data: Dict):
        """Handle call failed event"""
        call_sid = webhook_data.get("CallSid")
        error_code = webhook_data.get("ErrorCode")
        error_message = webhook_data.get("ErrorMessage")
        
        logger.error("Call failed", call_sid=call_sid, error_code=error_code, 
                    error_message=error_message)
        
        if call_sid in self.active_calls:
            call_data = self.active_calls[call_sid]
            call_data["status"] = "failed"
            call_data["error_code"] = error_code
            call_data["error_message"] = error_message
            
            # Clean up LiveKit room
            if "room_name" in call_data:
                await self.livekit_manager.delete_room(call_data["room_name"])
            
            # Remove from active calls
            del self.active_calls[call_sid]
    
    def get_active_calls(self) -> Dict[str, Dict]:
        """Get all active calls"""
        return self.active_calls.copy()
    
    def get_call_count(self) -> int:
        """Get number of active calls"""
        return len(self.active_calls)
    
    async def health_check(self) -> bool:
        """Check Twilio service health"""
        try:
            # Simple API call to verify connectivity
            account = self.client.api.accounts(self.account_sid).fetch()
            return account.status == "active"
        except Exception as e:
            logger.error("Twilio health check failed", error=str(e))
            return False
