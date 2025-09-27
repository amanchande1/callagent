"""
SIP Handler for PSTN Call Integration
Provides SIP trunk support for various carriers (Vonage, Asterisk, etc.)
"""

import asyncio
import logging
from typing import Dict, Optional, List, Callable
from datetime import datetime
import structlog
import socket
import re
from dataclasses import dataclass
from enum import Enum

from media.livekit_manager import LiveKitManager
from monitoring.metrics import MetricsCollector

logger = structlog.get_logger(__name__)


class SipMessageType(Enum):
    """SIP message types"""
    INVITE = "INVITE"
    ACK = "ACK"
    BYE = "BYE"
    CANCEL = "CANCEL"
    REGISTER = "REGISTER"
    OPTIONS = "OPTIONS"
    INFO = "INFO"


@dataclass
class SipMessage:
    """SIP message structure"""
    method: str
    uri: str
    version: str
    headers: Dict[str, str]
    body: str
    raw_message: str


@dataclass
class SipCall:
    """SIP call session"""
    call_id: str
    from_uri: str
    to_uri: str
    contact: str
    via: List[str]
    cseq: int
    state: str
    start_time: datetime
    local_tag: Optional[str] = None
    remote_tag: Optional[str] = None
    dialog_id: Optional[str] = None
    rtp_session: Optional[Dict] = None


class SipHandler:
    """Handles SIP protocol for PSTN integration"""
    
    def __init__(self, livekit_manager: LiveKitManager, metrics_collector: MetricsCollector,
                 bind_host: str = "0.0.0.0", bind_port: int = 5060):
        """Initialize SIP handler"""
        self.livekit_manager = livekit_manager
        self.metrics_collector = metrics_collector
        self.bind_host = bind_host
        self.bind_port = bind_port
        
        self.socket: Optional[socket.socket] = None
        self.is_running = False
        self.active_calls: Dict[str, SipCall] = {}
        self.transport_task: Optional[asyncio.Task] = None
        
        # SIP configuration
        self.server_name = "callagent2-sip"
        self.user_agent = "CallagentSIP/1.0"
        
        logger.info("SIP handler initialized", bind_host=bind_host, bind_port=bind_port)
    
    async def start(self):
        """Start SIP server"""
        logger.info("Starting SIP handler", bind_host=self.bind_host, bind_port=self.bind_port)
        
        try:
            # Create UDP socket for SIP
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind((self.bind_host, self.bind_port))
            self.socket.setblocking(False)
            
            self.is_running = True
            
            # Start transport layer
            self.transport_task = asyncio.create_task(self._transport_loop())
            
            logger.info("SIP handler started successfully")
            
        except Exception as e:
            logger.error("Failed to start SIP handler", error=str(e))
            raise
    
    async def stop(self):
        """Stop SIP server"""
        logger.info("Stopping SIP handler")
        
        self.is_running = False
        
        # Cancel transport task
        if self.transport_task:
            self.transport_task.cancel()
            try:
                await self.transport_task
            except asyncio.CancelledError:
                pass
        
        # Close socket
        if self.socket:
            self.socket.close()
            self.socket = None
        
        # End all active calls
        for call_id in list(self.active_calls.keys()):
            await self._end_call(call_id)
        
        logger.info("SIP handler stopped")
    
    async def _transport_loop(self):
        """Main transport loop for handling SIP messages"""
        logger.info("SIP transport loop started")
        
        while self.is_running:
            try:
                # Use asyncio to handle socket operations
                loop = asyncio.get_event_loop()
                data, addr = await loop.sock_recvfrom(self.socket, 4096)
                
                # Process SIP message
                await self._process_message(data.decode('utf-8'), addr)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in transport loop", error=str(e))
                await asyncio.sleep(0.1)
        
        logger.info("SIP transport loop ended")
    
    async def _process_message(self, message: str, addr: tuple):
        """Process incoming SIP message"""
        try:
            sip_msg = self._parse_sip_message(message)
            if not sip_msg:
                logger.warning("Failed to parse SIP message", addr=addr)
                return
            
            logger.debug("SIP message received", method=sip_msg.method, addr=addr, 
                        call_id=sip_msg.headers.get("Call-ID"))
            
            # Route message based on method
            if sip_msg.method == SipMessageType.INVITE.value:
                await self._handle_invite(sip_msg, addr)
            elif sip_msg.method == SipMessageType.ACK.value:
                await self._handle_ack(sip_msg, addr)
            elif sip_msg.method == SipMessageType.BYE.value:
                await self._handle_bye(sip_msg, addr)
            elif sip_msg.method == SipMessageType.CANCEL.value:
                await self._handle_cancel(sip_msg, addr)
            elif sip_msg.method == SipMessageType.OPTIONS.value:
                await self._handle_options(sip_msg, addr)
            else:
                logger.warning("Unhandled SIP method", method=sip_msg.method)
            
        except Exception as e:
            logger.error("Error processing SIP message", error=str(e), addr=addr)
    
    def _parse_sip_message(self, message: str) -> Optional[SipMessage]:
        """Parse raw SIP message"""
        try:
            lines = message.strip().split('\r\n')
            if not lines:
                return None
            
            # Parse request line
            request_line = lines[0].split(' ')
            if len(request_line) < 3:
                return None
            
            method = request_line[0]
            uri = request_line[1]
            version = request_line[2]
            
            # Parse headers
            headers = {}
            body_start = len(lines)
            
            for i, line in enumerate(lines[1:], 1):
                if line == '':
                    body_start = i + 1
                    break
                
                if ':' in line:
                    key, value = line.split(':', 1)
                    headers[key.strip()] = value.strip()
            
            # Parse body
            body = '\r\n'.join(lines[body_start:]) if body_start < len(lines) else ''
            
            return SipMessage(
                method=method,
                uri=uri,
                version=version,
                headers=headers,
                body=body,
                raw_message=message
            )
            
        except Exception as e:
            logger.error("Failed to parse SIP message", error=str(e))
            return None
    
    async def _handle_invite(self, sip_msg: SipMessage, addr: tuple):
        """Handle SIP INVITE message"""
        call_id = sip_msg.headers.get("Call-ID")
        from_header = sip_msg.headers.get("From")
        to_header = sip_msg.headers.get("To")
        contact = sip_msg.headers.get("Contact")
        via = sip_msg.headers.get("Via", "").split(',')
        
        logger.info("Handling SIP INVITE", call_id=call_id, from_header=from_header)
        
        try:
            # Extract phone numbers
            from_number = self._extract_phone_number(from_header)
            to_number = self._extract_phone_number(to_header)
            
            # Create call session
            call = SipCall(
                call_id=call_id,
                from_uri=from_header,
                to_uri=to_header,
                contact=contact,
                via=via,
                cseq=int(sip_msg.headers.get("CSeq", "1").split()[0]),
                state="invited",
                start_time=datetime.utcnow()
            )
            
            self.active_calls[call_id] = call
            
            # Create LiveKit room for the call
            room_name = f"sip-call-{call_id}"
            room = await self.livekit_manager.create_room(room_name)
            
            # Generate participant token
            token = await self.livekit_manager.create_participant_token(
                room_name=room_name,
                participant_name=f"sip-caller-{from_number.replace('+', '')}"
            )
            
            # Send 100 Trying
            await self._send_response(sip_msg, 100, "Trying", addr)
            
            # Send 180 Ringing
            await self._send_response(sip_msg, 180, "Ringing", addr)
            
            # Process SDP if present
            if sip_msg.body and "v=0" in sip_msg.body:
                rtp_info = self._parse_sdp(sip_msg.body)
                call.rtp_session = rtp_info
            
            # Send 200 OK with SDP
            await self._send_invite_ok(sip_msg, call, addr, room_name, token)
            
            # Update metrics
            await self.metrics_collector.increment_counter("sip_calls_total")
            
            logger.info("SIP INVITE processed", call_id=call_id, room_name=room_name)
            
        except Exception as e:
            logger.error("Failed to handle INVITE", call_id=call_id, error=str(e))
            await self._send_response(sip_msg, 500, "Internal Server Error", addr)
    
    async def _handle_ack(self, sip_msg: SipMessage, addr: tuple):
        """Handle SIP ACK message"""
        call_id = sip_msg.headers.get("Call-ID")
        logger.info("Handling SIP ACK", call_id=call_id)
        
        if call_id in self.active_calls:
            self.active_calls[call_id].state = "established"
            logger.info("Call established", call_id=call_id)
    
    async def _handle_bye(self, sip_msg: SipMessage, addr: tuple):
        """Handle SIP BYE message"""
        call_id = sip_msg.headers.get("Call-ID")
        logger.info("Handling SIP BYE", call_id=call_id)
        
        try:
            # Send 200 OK
            await self._send_response(sip_msg, 200, "OK", addr)
            
            # End call
            await self._end_call(call_id)
            
        except Exception as e:
            logger.error("Failed to handle BYE", call_id=call_id, error=str(e))
    
    async def _handle_cancel(self, sip_msg: SipMessage, addr: tuple):
        """Handle SIP CANCEL message"""
        call_id = sip_msg.headers.get("Call-ID")
        logger.info("Handling SIP CANCEL", call_id=call_id)
        
        try:
            # Send 200 OK for CANCEL
            await self._send_response(sip_msg, 200, "OK", addr)
            
            # Send 487 Request Terminated for original INVITE
            # (This would require tracking the original INVITE)
            
            # End call
            await self._end_call(call_id)
            
        except Exception as e:
            logger.error("Failed to handle CANCEL", call_id=call_id, error=str(e))
    
    async def _handle_options(self, sip_msg: SipMessage, addr: tuple):
        """Handle SIP OPTIONS message"""
        logger.debug("Handling SIP OPTIONS", addr=addr)
        
        try:
            # Send 200 OK with capabilities
            response = self._build_response(sip_msg, 200, "OK")
            response += f"Allow: INVITE, ACK, BYE, CANCEL, OPTIONS\r\n"
            response += f"Accept: application/sdp\r\n"
            response += f"Content-Length: 0\r\n\r\n"
            
            await self._send_raw_message(response, addr)
            
        except Exception as e:
            logger.error("Failed to handle OPTIONS", error=str(e))
    
    async def _send_response(self, request: SipMessage, status_code: int, reason: str, addr: tuple):
        """Send SIP response"""
        response = self._build_response(request, status_code, reason)
        response += f"Content-Length: 0\r\n\r\n"
        await self._send_raw_message(response, addr)
    
    async def _send_invite_ok(self, request: SipMessage, call: SipCall, addr: tuple, 
                            room_name: str, token: str):
        """Send 200 OK response to INVITE with SDP"""
        # Build basic response
        response = self._build_response(request, 200, "OK")
        
        # Add Contact header
        response += f"Contact: <sip:{self.server_name}@{self.bind_host}:{self.bind_port}>\r\n"
        
        # Create SDP for LiveKit integration
        sdp = self._create_sdp_for_livekit(room_name, token)
        
        response += f"Content-Type: application/sdp\r\n"
        response += f"Content-Length: {len(sdp)}\r\n\r\n"
        response += sdp
        
        await self._send_raw_message(response, addr)
    
    def _build_response(self, request: SipMessage, status_code: int, reason: str) -> str:
        """Build SIP response headers"""
        response = f"SIP/2.0 {status_code} {reason}\r\n"
        
        # Copy essential headers from request
        for header in ["Via", "From", "To", "Call-ID", "CSeq"]:
            if header in request.headers:
                response += f"{header}: {request.headers[header]}\r\n"
        
        # Add server headers
        response += f"Server: {self.user_agent}\r\n"
        
        return response
    
    async def _send_raw_message(self, message: str, addr: tuple):
        """Send raw SIP message"""
        try:
            loop = asyncio.get_event_loop()
            await loop.sock_sendto(self.socket, message.encode('utf-8'), addr)
        except Exception as e:
            logger.error("Failed to send SIP message", error=str(e), addr=addr)
    
    def _extract_phone_number(self, header: str) -> str:
        """Extract phone number from SIP header"""
        match = re.search(r'sip:([+\d]+)@', header)
        return match.group(1) if match else ""
    
    def _parse_sdp(self, sdp: str) -> Dict:
        """Parse SDP content"""
        lines = sdp.split('\r\n')
        info = {}
        
        for line in lines:
            if line.startswith('m='):
                # Media description
                parts = line.split(' ')
                if len(parts) >= 4:
                    info['media_type'] = parts[1]
                    info['port'] = parts[2]
                    info['protocol'] = parts[3]
            elif line.startswith('c='):
                # Connection information
                parts = line.split(' ')
                if len(parts) >= 3:
                    info['connection'] = parts[2]
        
        return info
    
    def _create_sdp_for_livekit(self, room_name: str, token: str) -> str:
        """Create SDP for LiveKit integration"""
        # This is a simplified SDP - in production, you'd want more sophisticated handling
        sdp = f"""v=0
o=- 123456 123456 IN IP4 {self.bind_host}
s=CallagentSIP
c=IN IP4 {self.bind_host}
t=0 0
m=audio 5004 RTP/AVP 0 8
a=rtpmap:0 PCMU/8000
a=rtpmap:8 PCMA/8000
a=sendrecv
a=livekit-room:{room_name}
a=livekit-token:{token}
"""
        return sdp
    
    async def _end_call(self, call_id: str):
        """End a call session"""
        if call_id in self.active_calls:
            call = self.active_calls[call_id]
            call.state = "terminated"
            
            # Clean up LiveKit room if exists
            room_name = f"sip-call-{call_id}"
            try:
                await self.livekit_manager.delete_room(room_name)
            except Exception as e:
                logger.warning("Failed to delete LiveKit room", room_name=room_name, error=str(e))
            
            # Remove from active calls
            del self.active_calls[call_id]
            
            # Update metrics
            await self.metrics_collector.decrement_counter("active_sip_calls")
            
            logger.info("SIP call ended", call_id=call_id)
    
    def get_active_calls(self) -> Dict[str, SipCall]:
        """Get all active SIP calls"""
        return self.active_calls.copy()
    
    def get_call_count(self) -> int:
        """Get number of active SIP calls"""
        return len(self.active_calls)
