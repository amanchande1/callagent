"""
LiveKit Manager for Real-time Media Processing
Handles WebRTC SFU, room management, and media streaming
"""

import asyncio
import logging
from typing import Dict, Optional, List, Any
from datetime import datetime, timedelta
import structlog
import jwt
import time
from dataclasses import dataclass

import livekit
from livekit import api
from livekit.api import CreateRoomRequest, room_service
from livekit.api.room_service import Room
from livekit.protocol.models import ParticipantInfo, TrackInfo, DisconnectReason
import aiohttp

from config.settings import Settings

logger = structlog.get_logger(__name__)


@dataclass
class MediaSession:
    """Media session information"""
    session_id: str
    room_name: str
    call_sid: str
    participant_name: str
    token: str
    created_at: datetime
    status: str
    participant_count: int = 0
    audio_tracks: List[str] = None
    video_tracks: List[str] = None
    
    def __post_init__(self):
        if self.audio_tracks is None:
            self.audio_tracks = []
        if self.video_tracks is None:
            self.video_tracks = []


class LiveKitManager:
    """Manages LiveKit real-time media infrastructure"""
    
    def __init__(self, api_key: str, api_secret: str, url: str):
        """Initialize LiveKit manager"""
        self.api_key = api_key
        self.api_secret = api_secret
        self.url = url
        self.is_connected = False
        
        # Initialize room service client
        self.room_service = room_service.RoomService(url, api_key, api_secret)
        
        # Active sessions tracking
        self.active_sessions: Dict[str, MediaSession] = {}
        self.room_cleanup_task: Optional[asyncio.Task] = None
        
        # WebRTC configuration
        self.ice_servers = [
            {"urls": "stun:stun.l.google.com:19302"},
            {"urls": f"turn:{url.replace('wss://', '').replace('ws://', '')}", 
             "username": "livekit", "credential": "livekit"}
        ]
        
        logger.info("LiveKit manager initialized", url=url)
    
    async def initialize(self):
        """Initialize LiveKit connection and services"""
        logger.info("Initializing LiveKit connection")
        
        try:
            # Test connection by listing rooms
            rooms = await self.room_service.list_rooms()
            self.is_connected = True
            
            # Start cleanup task
            self.room_cleanup_task = asyncio.create_task(self._cleanup_task())
            
            logger.info("LiveKit initialized successfully", active_rooms=len(rooms.rooms))
            
        except Exception as e:
            logger.error("Failed to initialize LiveKit", error=str(e))
            self.is_connected = False
            raise
    
    async def create_room(self, room_name: str, max_participants: int = 10) -> Room:
        """Create a new LiveKit room"""
        logger.info("Creating LiveKit room", room_name=room_name)
        
        try:
            request = CreateRoomRequest(
                name=room_name,
                max_participants=max_participants,
                empty_timeout=300,  # 5 minutes
                departure_timeout=60,  # 1 minute
                metadata=f"{{\"created_at\": \"{datetime.utcnow().isoformat()}\", \"type\": \"voice_call\"}}"
            )
            
            room = await self.room_service.create_room(request)
            
            logger.info("Room created successfully", room_name=room_name, room_sid=room.sid)
            return room
            
        except Exception as e:
            logger.error("Failed to create room", room_name=room_name, error=str(e))
            raise
    
    async def delete_room(self, room_name: str) -> bool:
        """Delete a LiveKit room"""
        logger.info("Deleting LiveKit room", room_name=room_name)
        
        try:
            await self.room_service.delete_room(room=room_name)
            
            # Remove from active sessions
            sessions_to_remove = [
                session_id for session_id, session in self.active_sessions.items()
                if session.room_name == room_name
            ]
            
            for session_id in sessions_to_remove:
                del self.active_sessions[session_id]
            
            logger.info("Room deleted successfully", room_name=room_name)
            return True
            
        except Exception as e:
            logger.error("Failed to delete room", room_name=room_name, error=str(e))
            return False
    
    async def create_participant_token(self, room_name: str, participant_name: str, 
                                     metadata: Optional[str] = None) -> str:
        """Create participant access token"""
        logger.debug("Creating participant token", room_name=room_name, 
                    participant_name=participant_name)
        
        try:
            # Create JWT token for participant
            now = int(time.time())
            payload = {
                "iss": self.api_key,
                "exp": now + 3600,  # 1 hour expiration
                "nbf": now,
                "sub": participant_name,
                "video": {
                    "room": room_name,
                    "roomJoin": True,
                    "roomAdmin": False,
                    "roomRecord": True,
                    "canPublish": True,
                    "canSubscribe": True,
                    "canPublishData": True,
                }
            }
            
            if metadata:
                payload["metadata"] = metadata
            
            token = jwt.encode(payload, self.api_secret, algorithm="HS256")
            
            logger.debug("Participant token created", room_name=room_name, 
                        participant_name=participant_name)
            return token
            
        except Exception as e:
            logger.error("Failed to create participant token", room_name=room_name, 
                        participant_name=participant_name, error=str(e))
            raise
    
    async def create_call_session(self, call_sid: str, participant_name: Optional[str] = None) -> str:
        """Create a complete call session with room and token"""
        session_id = f"session-{call_sid}-{int(time.time())}"
        room_name = f"call-{call_sid}"
        
        if not participant_name:
            participant_name = f"caller-{call_sid}"
        
        logger.info("Creating call session", session_id=session_id, call_sid=call_sid)
        
        try:
            # Create room
            room = await self.create_room(room_name)
            
            # Create participant token
            token = await self.create_participant_token(room_name, participant_name)
            
            # Create session record
            session = MediaSession(
                session_id=session_id,
                room_name=room_name,
                call_sid=call_sid,
                participant_name=participant_name,
                token=token,
                created_at=datetime.utcnow(),
                status="created"
            )
            
            self.active_sessions[session_id] = session
            
            logger.info("Call session created successfully", session_id=session_id, 
                       room_name=room_name)
            return session_id
            
        except Exception as e:
            logger.error("Failed to create call session", call_sid=call_sid, error=str(e))
            raise
    
    async def get_session(self, session_id: str) -> Optional[MediaSession]:
        """Get session information"""
        return self.active_sessions.get(session_id)
    
    async def end_call_session(self, session_id: str) -> bool:
        """End a call session"""
        logger.info("Ending call session", session_id=session_id)
        
        try:
            session = self.active_sessions.get(session_id)
            if not session:
                logger.warning("Session not found", session_id=session_id)
                return False
            
            # Delete the room
            await self.delete_room(session.room_name)
            
            # Update session status
            session.status = "ended"
            
            # Remove from active sessions
            del self.active_sessions[session_id]
            
            logger.info("Call session ended successfully", session_id=session_id)
            return True
            
        except Exception as e:
            logger.error("Failed to end call session", session_id=session_id, error=str(e))
            return False
    
    async def get_room_participants(self, room_name: str) -> List[ParticipantInfo]:
        """Get participants in a room"""
        try:
            participants = await self.room_service.list_participants(room=room_name)
            return participants.participants
        except Exception as e:
            logger.error("Failed to get room participants", room_name=room_name, error=str(e))
            return []
    
    async def disconnect_participant(self, room_name: str, participant_identity: str) -> bool:
        """Disconnect a participant from a room"""
        logger.info("Disconnecting participant", room_name=room_name, 
                   participant_identity=participant_identity)
        
        try:
            await self.room_service.remove_participant(
                room=room_name,
                identity=participant_identity
            )
            
            logger.info("Participant disconnected", room_name=room_name, 
                       participant_identity=participant_identity)
            return True
            
        except Exception as e:
            logger.error("Failed to disconnect participant", room_name=room_name, 
                        participant_identity=participant_identity, error=str(e))
            return False
    
    async def mute_participant(self, room_name: str, participant_identity: str, 
                             track_sid: str) -> bool:
        """Mute a participant's track"""
        try:
            await self.room_service.mute_published_track(
                room=room_name,
                identity=participant_identity,
                track_sid=track_sid,
                muted=True
            )
            
            logger.info("Participant muted", room_name=room_name, 
                       participant_identity=participant_identity, track_sid=track_sid)
            return True
            
        except Exception as e:
            logger.error("Failed to mute participant", room_name=room_name, 
                        participant_identity=participant_identity, error=str(e))
            return False
    
    async def unmute_participant(self, room_name: str, participant_identity: str, 
                               track_sid: str) -> bool:
        """Unmute a participant's track"""
        try:
            await self.room_service.mute_published_track(
                room=room_name,
                identity=participant_identity,
                track_sid=track_sid,
                muted=False
            )
            
            logger.info("Participant unmuted", room_name=room_name, 
                       participant_identity=participant_identity, track_sid=track_sid)
            return True
            
        except Exception as e:
            logger.error("Failed to unmute participant", room_name=room_name, 
                        participant_identity=participant_identity, error=str(e))
            return False
    
    async def start_recording(self, room_name: str, output_path: str) -> bool:
        """Start room recording"""
        logger.info("Starting room recording", room_name=room_name, output_path=output_path)
        
        try:
            # This would integrate with LiveKit's recording service
            # For now, we'll use a placeholder implementation
            
            # In production, you'd use:
            # await self.room_service.start_room_composite_egress(...)
            
            logger.info("Room recording started", room_name=room_name)
            return True
            
        except Exception as e:
            logger.error("Failed to start recording", room_name=room_name, error=str(e))
            return False
    
    async def stop_recording(self, room_name: str, egress_id: str) -> bool:
        """Stop room recording"""
        logger.info("Stopping room recording", room_name=room_name, egress_id=egress_id)
        
        try:
            # This would integrate with LiveKit's recording service
            # await self.room_service.stop_egress(egress_id=egress_id)
            
            logger.info("Room recording stopped", room_name=room_name)
            return True
            
        except Exception as e:
            logger.error("Failed to stop recording", room_name=room_name, error=str(e))
            return False
    
    async def get_room_stats(self, room_name: str) -> Dict[str, Any]:
        """Get room statistics"""
        try:
            participants = await self.get_room_participants(room_name)
            
            audio_tracks = 0
            video_tracks = 0
            
            for participant in participants:
                for track in participant.tracks:
                    if track.type == "AUDIO":
                        audio_tracks += 1
                    elif track.type == "VIDEO":
                        video_tracks += 1
            
            return {
                "room_name": room_name,
                "participant_count": len(participants),
                "audio_tracks": audio_tracks,
                "video_tracks": video_tracks,
                "timestamp": datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            logger.error("Failed to get room stats", room_name=room_name, error=str(e))
            return {}
    
    async def _cleanup_task(self):
        """Background task to clean up old sessions and rooms"""
        logger.info("Starting LiveKit cleanup task")
        
        while True:
            try:
                await asyncio.sleep(300)  # Run every 5 minutes
                
                # Clean up old sessions (older than 1 hour)
                cutoff_time = datetime.utcnow() - timedelta(hours=1)
                sessions_to_remove = []
                
                for session_id, session in self.active_sessions.items():
                    if session.created_at < cutoff_time and session.status != "active":
                        sessions_to_remove.append(session_id)
                
                for session_id in sessions_to_remove:
                    await self.end_call_session(session_id)
                    logger.info("Cleaned up old session", session_id=session_id)
                
                # Clean up empty rooms
                try:
                    rooms = await self.room_service.list_rooms()
                    for room in rooms.rooms:
                        participants = await self.get_room_participants(room.name)
                        if len(participants) == 0:
                            # Check if room is older than 10 minutes
                            room_age = datetime.utcnow() - datetime.fromtimestamp(room.creation_time)
                            if room_age.total_seconds() > 600:  # 10 minutes
                                await self.delete_room(room.name)
                                logger.info("Cleaned up empty room", room_name=room.name)
                except Exception as e:
                    logger.warning("Failed to clean up empty rooms", error=str(e))
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in cleanup task", error=str(e))
        
        logger.info("LiveKit cleanup task stopped")
    
    async def cleanup(self):
        """Cleanup LiveKit manager"""
        logger.info("Cleaning up LiveKit manager")
        
        # Cancel cleanup task
        if self.room_cleanup_task:
            self.room_cleanup_task.cancel()
            try:
                await self.room_cleanup_task
            except asyncio.CancelledError:
                pass
        
        # End all active sessions
        for session_id in list(self.active_sessions.keys()):
            await self.end_call_session(session_id)
        
        self.is_connected = False
        logger.info("LiveKit manager cleanup complete")
    
    def get_active_sessions(self) -> Dict[str, MediaSession]:
        """Get all active sessions"""
        return self.active_sessions.copy()
    
    def get_session_count(self) -> int:
        """Get number of active sessions"""
        return len(self.active_sessions)
    
    def get_ice_servers(self) -> List[Dict[str, str]]:
        """Get WebRTC ICE servers configuration"""
        return self.ice_servers
