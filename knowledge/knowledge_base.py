"""
Knowledge Base System with Vector Search and Objection Handling
Supports domain Q&A and graceful objection scenarios
"""

import asyncio
import logging
from typing import Dict, Optional, List, Any, Tuple
from datetime import datetime
import structlog
import json
import uuid
from dataclasses import dataclass, field
from enum import Enum
import re

import google.generativeai as genai
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import redis.asyncio as redis

from config.settings import Settings

logger = structlog.get_logger(__name__)


class KnowledgeType(Enum):
    """Types of knowledge entries"""
    POLICY = "policy"
    PROCEDURE = "procedure"
    FAQ = "faq"
    PRODUCT_INFO = "product_info"
    OBJECTION_HANDLER = "objection_handler"
    SCRIPT = "script"


class ObjectionType(Enum):
    """Types of objections"""
    PRICE = "price"
    NEED = "need"
    TRUST = "trust"
    TIMING = "timing"
    AUTHORITY = "authority"
    COMPETITOR = "competitor"
    GENERAL = "general"


@dataclass
class KnowledgeEntry:
    """Individual knowledge base entry"""
    entry_id: str
    title: str
    content: str
    knowledge_type: KnowledgeType
    keywords: List[str]
    category: str
    priority: int = 1
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    usage_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


@dataclass
class ObjectionHandler:
    """Objection handling strategy"""
    objection_id: str
    objection_type: ObjectionType
    trigger_phrases: List[str]
    response_template: str
    follow_up_questions: List[str]
    escalation_threshold: int = 3
    success_rate: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """Search result with relevance score"""
    entry: KnowledgeEntry
    relevance_score: float
    matched_keywords: List[str]
    context_snippet: str


class VectorStore:
    """Simple vector store using embeddings"""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        genai.configure(api_key=settings.gemini_api_key)
        self.embedding_model = "text-embedding-004"  # Gemini embedding model
        
        # In-memory storage (would use proper vector DB in production)
        self.embeddings: Dict[str, np.ndarray] = {}
        self.entries: Dict[str, KnowledgeEntry] = {}
        
        # TF-IDF fallback for keyword search
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.tfidf_matrix = None
        self.tfidf_documents = []
        
    async def add_entry(self, entry: KnowledgeEntry) -> bool:
        """Add entry to vector store"""
        try:
            # Generate embedding
            embedding = await self._generate_embedding(entry.content + " " + entry.title)
            entry.embedding = embedding
            
            # Store entry
            self.entries[entry.entry_id] = entry
            self.embeddings[entry.entry_id] = np.array(embedding)
            
            # Update TF-IDF
            await self._update_tfidf_index()
            
            logger.debug("Added knowledge entry", entry_id=entry.entry_id, title=entry.title)
            return True
            
        except Exception as e:
            logger.error("Failed to add knowledge entry", entry_id=entry.entry_id, error=str(e))
            return False
    
    async def search(self, query: str, limit: int = 5, min_score: float = 0.3) -> List[SearchResult]:
        """Search for relevant entries"""
        results = []
        
        try:
            # Vector search
            vector_results = await self._vector_search(query, limit * 2)
            
            # Keyword search as fallback/supplement
            keyword_results = await self._keyword_search(query, limit)
            
            # Combine and deduplicate results
            all_results = {}
            
            for result in vector_results + keyword_results:
                entry_id = result.entry.entry_id
                if entry_id in all_results:
                    # Keep higher score
                    if result.relevance_score > all_results[entry_id].relevance_score:
                        all_results[entry_id] = result
                else:
                    all_results[entry_id] = result
            
            # Filter by minimum score and sort
            filtered_results = [
                result for result in all_results.values()
                if result.relevance_score >= min_score
            ]
            
            results = sorted(filtered_results, key=lambda x: x.relevance_score, reverse=True)[:limit]
            
            # Update usage counts
            for result in results:
                result.entry.usage_count += 1
            
            logger.debug("Knowledge search completed", query=query, results_count=len(results))
            
        except Exception as e:
            logger.error("Knowledge search failed", query=query, error=str(e))
        
        return results
    
    async def _vector_search(self, query: str, limit: int) -> List[SearchResult]:
        """Perform vector similarity search"""
        if not self.embeddings:
            return []
        
        try:
            # Generate query embedding
            query_embedding = await self._generate_embedding(query)
            query_vector = np.array(query_embedding)
            
            # Calculate similarities
            similarities = []
            for entry_id, entry_vector in self.embeddings.items():
                similarity = cosine_similarity([query_vector], [entry_vector])[0][0]
                similarities.append((entry_id, similarity))
            
            # Sort by similarity
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            # Create search results
            results = []
            for entry_id, score in similarities[:limit]:
                entry = self.entries[entry_id]
                
                # Extract context snippet
                snippet = self._extract_context_snippet(entry.content, query)
                
                # Find matched keywords
                matched_keywords = self._find_matched_keywords(entry.keywords, query)
                
                result = SearchResult(
                    entry=entry,
                    relevance_score=score,
                    matched_keywords=matched_keywords,
                    context_snippet=snippet
                )
                
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error("Vector search failed", error=str(e))
            return []
    
    async def _keyword_search(self, query: str, limit: int) -> List[SearchResult]:
        """Perform keyword-based search using TF-IDF"""
        if self.tfidf_matrix is None:
            return []
        
        try:
            # Transform query
            query_vector = self.tfidf_vectorizer.transform([query])
            
            # Calculate similarities
            similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
            
            # Get top results
            top_indices = similarities.argsort()[-limit:][::-1]
            
            results = []
            for idx in top_indices:
                if similarities[idx] > 0:
                    entry_id = list(self.entries.keys())[idx]
                    entry = self.entries[entry_id]
                    
                    snippet = self._extract_context_snippet(entry.content, query)
                    matched_keywords = self._find_matched_keywords(entry.keywords, query)
                    
                    result = SearchResult(
                        entry=entry,
                        relevance_score=float(similarities[idx]),
                        matched_keywords=matched_keywords,
                        context_snippet=snippet
                    )
                    
                    results.append(result)
            
            return results
            
        except Exception as e:
            logger.error("Keyword search failed", error=str(e))
            return []
    
    async def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding using Gemini"""
        try:
            # Use Gemini embedding API (simulated - would use actual API)
            # For now, we'll use a simple hash-based embedding as placeholder
            import hashlib
            import struct
            
            # Create deterministic embedding from text hash
            hash_obj = hashlib.md5(text.encode())
            hash_bytes = hash_obj.digest()
            
            # Convert to float array (384 dimensions for compatibility)
            embedding = []
            for i in range(0, len(hash_bytes), 4):
                chunk = hash_bytes[i:i+4].ljust(4, b'\x00')
                float_val = struct.unpack('f', chunk)[0]
                embedding.append(float_val)
            
            # Pad to 384 dimensions
            while len(embedding) < 384:
                embedding.extend(embedding[:min(4, 384 - len(embedding))])
            
            return embedding[:384]
            
        except Exception as e:
            logger.error("Failed to generate embedding", error=str(e))
            return [0.0] * 384
    
    async def _update_tfidf_index(self):
        """Update TF-IDF index with current entries"""
        try:
            documents = []
            for entry in self.entries.values():
                doc = f"{entry.title} {entry.content} {' '.join(entry.keywords)}"
                documents.append(doc)
            
            if documents:
                self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)
                self.tfidf_documents = documents
            
        except Exception as e:
            logger.error("Failed to update TF-IDF index", error=str(e))
    
    def _extract_context_snippet(self, content: str, query: str, max_length: int = 200) -> str:
        """Extract relevant context snippet from content"""
        # Find best matching sentence
        sentences = re.split(r'[.!?]+', content)
        query_words = set(query.lower().split())
        
        best_sentence = ""
        best_score = 0
        
        for sentence in sentences:
            sentence_words = set(sentence.lower().split())
            score = len(query_words.intersection(sentence_words))
            if score > best_score:
                best_score = score
                best_sentence = sentence.strip()
        
        # Truncate if too long
        if len(best_sentence) > max_length:
            best_sentence = best_sentence[:max_length] + "..."
        
        return best_sentence or content[:max_length] + "..."
    
    def _find_matched_keywords(self, keywords: List[str], query: str) -> List[str]:
        """Find keywords that match the query"""
        query_lower = query.lower()
        matched = []
        
        for keyword in keywords:
            if keyword.lower() in query_lower or query_lower in keyword.lower():
                matched.append(keyword)
        
        return matched


class ObjectionHandlerSystem:
    """System for handling customer objections"""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.objection_handlers: Dict[str, ObjectionHandler] = {}
        self.load_default_handlers()
    
    def load_default_handlers(self):
        """Load default objection handlers"""
        # Price objections
        price_handler = ObjectionHandler(
            objection_id="price_too_high",
            objection_type=ObjectionType.PRICE,
            trigger_phrases=[
                "too expensive", "too much money", "can't afford", "price is high",
                "costs too much", "budget", "cheaper option", "discount"
            ],
            response_template="""I understand price is a concern. Let me help you see the value. 
            Our solution actually saves money in the long run because {value_proposition}. 
            We also have flexible payment options. Would you like to hear about those?""",
            follow_up_questions=[
                "What budget range were you thinking of?",
                "What's most important to you - price or results?",
                "Would a payment plan make this more manageable?"
            ]
        )
        self.objection_handlers[price_handler.objection_id] = price_handler
        
        # Need objections
        need_handler = ObjectionHandler(
            objection_id="dont_need_it",
            objection_type=ObjectionType.NEED,
            trigger_phrases=[
                "don't need", "not interested", "happy with current", 
                "already have", "not looking", "satisfied"
            ],
            response_template="""I appreciate your honesty. Many of our best customers said the same thing initially. 
            The key question is: are you getting the best possible results? 
            Even if things are working, there might be room for improvement. 
            Would you be open to a quick comparison?""",
            follow_up_questions=[
                "What's working well with your current solution?",
                "What would need to change for you to consider an alternative?",
                "Are there any challenges you're facing, even small ones?"
            ]
        )
        self.objection_handlers[need_handler.objection_id] = need_handler
        
        # Trust objections
        trust_handler = ObjectionHandler(
            objection_id="trust_concerns",
            objection_type=ObjectionType.TRUST,
            trigger_phrases=[
                "never heard of", "not familiar", "don't trust", "skeptical",
                "sounds too good", "prove it", "guarantee"
            ],
            response_template="""I completely understand your caution - it's smart to be careful. 
            We've helped over {customer_count} customers achieve {key_benefit}. 
            I'd be happy to share some testimonials and our guarantee policy. 
            What would help you feel more confident about moving forward?""",
            follow_up_questions=[
                "What would you need to see to feel confident?",
                "Would speaking with a current customer help?",
                "What guarantees are important to you?"
            ]
        )
        self.objection_handlers[trust_handler.objection_id] = trust_handler
        
        # Timing objections
        timing_handler = ObjectionHandler(
            objection_id="bad_timing",
            objection_type=ObjectionType.TIMING,
            trigger_phrases=[
                "not right time", "maybe later", "busy right now", "next month",
                "next year", "too busy", "timing isn't good"
            ],
            response_template="""I understand timing is important. The question is: 
            will waiting make this easier or just delay the benefits? 
            Many customers find that starting now, even in small steps, 
            actually saves time in the long run. What specifically makes the timing challenging?""",
            follow_up_questions=[
                "When would be a better time?",
                "What needs to happen first?",
                "Could we start with something smaller?"
            ]
        )
        self.objection_handlers[timing_handler.objection_id] = timing_handler
        
        # Authority objections
        authority_handler = ObjectionHandler(
            objection_id="need_approval",
            objection_type=ObjectionType.AUTHORITY,
            trigger_phrases=[
                "need to ask", "check with", "not my decision", "boss decides",
                "team decision", "committee", "approval needed"
            ],
            response_template="""That makes sense - important decisions should involve the right people. 
            To help you present this effectively, what information would be most valuable for them? 
            I can prepare a summary that addresses their likely concerns. 
            Who else would be involved in this decision?""",
            follow_up_questions=[
                "Who else would be involved in this decision?",
                "What are their main priorities?",
                "Would it be helpful if I joined that conversation?"
            ]
        )
        self.objection_handlers[authority_handler.objection_id] = authority_handler
    
    async def detect_objection(self, user_message: str) -> Optional[ObjectionHandler]:
        """Detect objection type from user message"""
        message_lower = user_message.lower()
        
        # Check each handler's trigger phrases
        for handler in self.objection_handlers.values():
            for phrase in handler.trigger_phrases:
                if phrase in message_lower:
                    logger.info("Objection detected", 
                               objection_type=handler.objection_type.value,
                               trigger_phrase=phrase)
                    return handler
        
        return None
    
    async def handle_objection(self, handler: ObjectionHandler, context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate objection response"""
        try:
            # Customize response template with context
            response = handler.response_template
            
            # Replace template variables
            if "{value_proposition}" in response:
                response = response.replace("{value_proposition}", 
                    context.get("value_proposition", "it provides better results"))
            
            if "{customer_count}" in response:
                response = response.replace("{customer_count}", 
                    context.get("customer_count", "thousands of"))
            
            if "{key_benefit}" in response:
                response = response.replace("{key_benefit}", 
                    context.get("key_benefit", "great results"))
            
            # Select appropriate follow-up question
            follow_up = ""
            if handler.follow_up_questions:
                follow_up = handler.follow_up_questions[0]  # Use first for simplicity
            
            return {
                "response": response,
                "follow_up_question": follow_up,
                "objection_type": handler.objection_type.value,
                "handler_id": handler.objection_id,
                "escalation_ready": handler.escalation_threshold <= 1
            }
            
        except Exception as e:
            logger.error("Failed to handle objection", 
                        handler_id=handler.objection_id, error=str(e))
            return {
                "response": "I understand your concern. Let me connect you with someone who can help address that specifically.",
                "escalation_ready": True
            }


class KnowledgeBase:
    """Main knowledge base system"""
    
    def __init__(self, redis_client: redis.Redis, settings: Settings):
        self.redis_client = redis_client
        self.settings = settings
        self.vector_store = VectorStore(settings)
        self.objection_handler = ObjectionHandlerSystem(settings)
        
        # Initialize with default knowledge
        asyncio.create_task(self.load_default_knowledge())
        
        logger.info("Knowledge base initialized")
    
    async def load_default_knowledge(self):
        """Load default knowledge entries"""
        default_entries = [
            # Company policies
            KnowledgeEntry(
                entry_id="refund_policy",
                title="Refund Policy",
                content="""Our refund policy is customer-friendly and straightforward. 
                You can request a full refund within 30 days of purchase for any reason. 
                No questions asked. For services, we offer prorated refunds based on usage. 
                To request a refund, simply contact our support team or call this number. 
                Refunds are processed within 5-7 business days to your original payment method.""",
                knowledge_type=KnowledgeType.POLICY,
                keywords=["refund", "money back", "return", "cancel", "30 days"],
                category="customer_service",
                priority=5
            ),
            
            KnowledgeEntry(
                entry_id="business_hours",
                title="Business Hours and Support",
                content="""We're here to help you Monday through Friday, 8 AM to 8 PM Eastern Time. 
                Our support team is available via phone, email, and live chat during these hours. 
                For urgent issues outside business hours, you can leave a voicemail or send an email, 
                and we'll respond first thing the next business day. 
                Emergency support is available 24/7 for enterprise customers.""",
                knowledge_type=KnowledgeType.FAQ,
                keywords=["hours", "support", "contact", "available", "help"],
                category="support",
                priority=4
            ),
            
            # Product information
            KnowledgeEntry(
                entry_id="pricing_plans",
                title="Pricing Plans and Options",
                content="""We offer three main pricing plans: Basic ($29/month), Professional ($79/month), 
                and Enterprise (custom pricing). All plans include our core features with varying limits. 
                Professional adds advanced analytics and priority support. Enterprise includes custom integrations 
                and dedicated account management. We offer annual billing discounts (20% off) and 
                flexible payment options including monthly or quarterly billing.""",
                knowledge_type=KnowledgeType.PRODUCT_INFO,
                keywords=["price", "cost", "plan", "billing", "payment", "discount"],
                category="sales",
                priority=5
            ),
            
            KnowledgeEntry(
                entry_id="security_features",
                title="Security and Privacy",
                content="""Security is our top priority. We use enterprise-grade encryption (AES-256) 
                for all data at rest and in transit. Our platform is SOC 2 Type II certified and 
                GDPR compliant. We never share your data with third parties without explicit consent. 
                Regular security audits and penetration testing ensure your information stays protected. 
                Two-factor authentication is available for all accounts.""",
                knowledge_type=KnowledgeType.PRODUCT_INFO,
                keywords=["security", "privacy", "encryption", "safe", "protect", "data"],
                category="security",
                priority=4
            ),
            
            # FAQ entries
            KnowledgeEntry(
                entry_id="getting_started",
                title="Getting Started Guide",
                content="""Getting started is easy! After signing up, you'll receive a welcome email 
                with setup instructions. The initial setup takes about 10 minutes. Our onboarding team 
                will schedule a free 30-minute setup call to walk you through the process. 
                You can also access our video tutorials and documentation in the help center. 
                Most customers are up and running within 24 hours.""",
                knowledge_type=KnowledgeType.FAQ,
                keywords=["start", "setup", "onboarding", "tutorial", "help", "guide"],
                category="onboarding",
                priority=4
            ),
            
            KnowledgeEntry(
                entry_id="integration_options",
                title="Integration Capabilities",
                content="""Our platform integrates with over 50 popular business tools including 
                Salesforce, HubSpot, Slack, Microsoft Teams, Google Workspace, and Zapier. 
                We offer native integrations, REST APIs, and webhook support for custom connections. 
                Most integrations can be set up in minutes without technical expertise. 
                For complex custom integrations, our professional services team can assist.""",
                knowledge_type=KnowledgeType.PRODUCT_INFO,
                keywords=["integration", "connect", "API", "Salesforce", "HubSpot", "tools"],
                category="technical",
                priority=3
            )
        ]
        
        # Add entries to vector store
        for entry in default_entries:
            await self.vector_store.add_entry(entry)
        
        logger.info("Default knowledge loaded", entries_count=len(default_entries))
    
    async def answer_question(self, question: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Answer a domain question using the knowledge base"""
        logger.info("Processing knowledge question", question=question)
        
        try:
            # Search for relevant knowledge
            search_results = await self.vector_store.search(question, limit=3, min_score=0.2)
            
            if not search_results:
                return {
                    "answer": "I don't have specific information about that. Let me connect you with someone who can help.",
                    "confidence": 0.0,
                    "sources": [],
                    "escalate": True
                }
            
            # Use the best result
            best_result = search_results[0]
            
            # Generate contextualized answer
            answer = await self._generate_contextual_answer(question, best_result, context)
            
            return {
                "answer": answer,
                "confidence": best_result.relevance_score,
                "sources": [
                    {
                        "title": result.entry.title,
                        "snippet": result.context_snippet,
                        "relevance": result.relevance_score
                    }
                    for result in search_results[:2]
                ],
                "escalate": best_result.relevance_score < 0.6
            }
            
        except Exception as e:
            logger.error("Failed to answer question", question=question, error=str(e))
            return {
                "answer": "I'm having trouble accessing that information right now. Let me transfer you to someone who can help.",
                "confidence": 0.0,
                "sources": [],
                "escalate": True
            }
    
    async def handle_objection(self, user_message: str, context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Handle customer objection"""
        logger.info("Checking for objections", message=user_message[:50])
        
        # Detect objection
        handler = await self.objection_handler.detect_objection(user_message)
        
        if handler:
            # Handle the objection
            response = await self.objection_handler.handle_objection(
                handler, 
                context or {}
            )
            
            logger.info("Objection handled", 
                       objection_type=handler.objection_type.value,
                       handler_id=handler.objection_id)
            
            return response
        
        return None
    
    async def add_knowledge_entry(self, entry: KnowledgeEntry) -> bool:
        """Add new knowledge entry"""
        success = await self.vector_store.add_entry(entry)
        
        if success:
            # Store in Redis for persistence
            await self._store_knowledge_entry(entry)
            logger.info("Knowledge entry added", entry_id=entry.entry_id, title=entry.title)
        
        return success
    
    async def _generate_contextual_answer(self, question: str, search_result: SearchResult, 
                                        context: Optional[Dict[str, Any]]) -> str:
        """Generate a contextual answer based on search results"""
        try:
            # Use the knowledge entry content as the base answer
            base_content = search_result.entry.content
            
            # For high-confidence exact matches, return the content directly
            if search_result.relevance_score > 0.8:
                return base_content
            
            # For medium confidence, provide a more conversational response
            if search_result.relevance_score > 0.5:
                return f"Based on our {search_result.entry.category} information: {base_content}"
            
            # For lower confidence, be more cautious
            return f"Here's what I can tell you about that: {search_result.context_snippet}. Would you like me to get more detailed information for you?"
            
        except Exception as e:
            logger.error("Failed to generate contextual answer", error=str(e))
            return search_result.entry.content
    
    async def _store_knowledge_entry(self, entry: KnowledgeEntry):
        """Store knowledge entry in Redis"""
        entry_data = {
            "entry_id": entry.entry_id,
            "title": entry.title,
            "content": entry.content,
            "knowledge_type": entry.knowledge_type.value,
            "keywords": entry.keywords,
            "category": entry.category,
            "priority": entry.priority,
            "created_at": entry.created_at.isoformat(),
            "updated_at": entry.updated_at.isoformat(),
            "usage_count": entry.usage_count,
            "metadata": entry.metadata
        }
        
        await self.redis_client.setex(
            f"knowledge:{entry.entry_id}",
            86400 * 7,  # 7 day TTL
            json.dumps(entry_data)
        )
    
    async def get_knowledge_stats(self) -> Dict[str, Any]:
        """Get knowledge base statistics"""
        total_entries = len(self.vector_store.entries)
        
        # Count by type
        type_counts = {}
        for entry in self.vector_store.entries.values():
            type_name = entry.knowledge_type.value
            type_counts[type_name] = type_counts.get(type_name, 0) + 1
        
        # Usage statistics
        total_usage = sum(entry.usage_count for entry in self.vector_store.entries.values())
        
        return {
            "total_entries": total_entries,
            "entries_by_type": type_counts,
            "total_usage": total_usage,
            "objection_handlers": len(self.objection_handler.objection_handlers),
            "last_updated": datetime.utcnow().isoformat()
        }
