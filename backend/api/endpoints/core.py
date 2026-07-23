import logging
import time
import json
import os
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session
from sqlalchemy import text
from typing import Dict, Any

from pydantic import BaseModel
from backend.config.config import settings
from backend.database.session import get_db
from backend.schemas.auth import AuthenticatedUser
from backend.api.dependencies import get_current_user_with_rate_limit
from backend.security.auth import get_current_user, verify_password
from backend.security.rate_limiter import rate_limiter
from backend.security.dependencies.pipeline import security_pipeline
from backend.graph.graph import get_graph
from typing import Optional

from backend.cache.answer_cache import AnswerCache
from backend.security.output_security import OutputSecurityPipeline
from backend.schemas.rag import RAGResponse

logger = logging.getLogger(__name__)
router = APIRouter()

# Instantiate singletons for route orchestration
answer_cache = AnswerCache()
output_security = OutputSecurityPipeline()


import jwt

class QueryRequest(BaseModel):
    """Simple query request schema model representing incoming JSON payload."""
    query: str


class ChatRequest(BaseModel):
    """Chat request schema containing query and optional thread_id for checkpoint persistence."""
    query: str
    thread_id: Optional[str] = None


class LoginRequest(BaseModel):
    """Payload format representing incoming authentication credential logins."""
    email: str
    password: str


@router.post("/auth/login", status_code=status.HTTP_200_OK)
async def auth_login(body: LoginRequest) -> Dict[str, Any]:
    """
    POST /auth/login
    Validates email and password against user credentials stored in users.json.
    Issues a signed JWT token ONLY if credentials are valid.
    Returns HTTP 401 Unauthorized if credentials are invalid.
    """
    # Load users from users.json
    users_file = os.path.join(os.path.dirname(__file__), '../../users.json')
    
    try:
        with open(users_file, 'r') as f:
            users_data = json.load(f)
        users = users_data.get('users', [])
    except Exception as e:
        logger.error(f"Failed to load users.json: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication service unavailable"
        )
    
    # Find user by email
    user = None
    for u in users:
        if u['email'].lower() == body.email.lower():
            user = u
            break
    
    # User not found
    if not user:
        logger.warning(f"Login failed: User not found - {body.email}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )
    
    # User not active
    if not user.get('is_active', False):
        logger.warning(f"Login failed: User inactive - {body.email}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account is deactivated"
        )
    
    # Verify password
    if not verify_password(body.password, user['password_hash']):
        logger.warning(f"Login failed: Invalid password - {body.email}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )
    
    # ✅ Credentials valid - issue JWT token
    logger.info(f"Login successful for user: {body.email}")
    payload = {
        "sub": user['id'],
        "email": user['email'],
        "role": user.get('role', 'user'),
        "user_metadata": {
            "name": user['email'].split("@")[0],
            "email": user['email']
        }
    }
    token = jwt.encode(
        payload,
        settings.SUPABASE_JWT_SECRET,
        algorithm="HS256"
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": payload
    }


@router.get("/", status_code=status.HTTP_200_OK)
async def root() -> Dict[str, Any]:
    """
    Returns general details and metadata regarding the AI-KOS project.
    """
    return {
        "project": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "version": "1.0.0",
        "description": "Enterprise AI Knowledge Operating System (AI-KOS) - Stage 2 REST APIs",
        "timestamp": time.time()
    }


@router.get("/health", status_code=status.HTTP_200_OK)
async def health(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Performs critical service dependency health checks including Database and Redis validation.
    Returns HTTP 503 if any core dependency fails connectivity checks.
    """
    health_status = {
        "status": "healthy",
        "timestamp": time.time(),
        "services": {
            "database": "unknown",
            "cache": "unknown"
        }
    }

    is_unhealthy = False

    # 1. Database Connection Check
    try:
        db.execute(text("SELECT 1"))
        health_status["services"]["database"] = "healthy"
    except Exception as e:
        logger.critical(f"Health Check: Database connection failed. Error: {e}")
        health_status["services"]["database"] = f"unhealthy: {str(e)}"
        is_unhealthy = True

    # 2. Redis Connection Check
    if rate_limiter.redis_client:
        try:
            rate_limiter.redis_client.ping()
            health_status["services"]["cache"] = "healthy"
        except Exception as e:
            logger.critical(f"Health Check: Redis connection failed. Error: {e}")
            health_status["services"]["cache"] = f"unhealthy: {str(e)}"
            is_unhealthy = True
    else:
        # Fallback in-memory rate limiter is considered healthy for dev fallback
        health_status["services"]["cache"] = "healthy (in-memory fallback)"

    if is_unhealthy:
        health_status["status"] = "unhealthy"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=health_status
        )

    return health_status


@router.get("/protected", status_code=status.HTTP_200_OK)
async def protected_endpoint(
    current_user: AuthenticatedUser = Depends(get_current_user_with_rate_limit)
) -> Dict[str, Any]:
    """
    A protected route demonstrating Supabase authentication AND Upstash Redis rate limiting.
    """
    logger.info(f"Access granted to protected endpoint for user: {current_user.id}")
    return {
        "success": True,
        "message": f"Hello {current_user.email or current_user.id}! You have accessed the protected zone.",
        "user_id": current_user.id,
        "rate_limiting": "active (20 req/min)"
    }


@router.get("/me", status_code=status.HTTP_200_OK)
async def me_endpoint(
    current_user: AuthenticatedUser = Depends(get_current_user)
) -> Dict[str, Any]:
    """
    Returns user details derived from the Supabase JWT.
    Enforces JWT authentication ONLY (rate limiting is bypassed).
    """
    return {
        "authenticated": True,
        "user_details": current_user.model_dump()
    }


@router.post("/query", status_code=status.HTTP_200_OK)
async def post_query(
    body: QueryRequest,
    sanitized_query: str = Depends(security_pipeline)
) -> Dict[str, Any]:
    """
    Scans and sanitizes user input query through the layered Input Security Pipeline.
    Injects sanitized text back into request state so endpoints get PII-redacted strings.
    """
    return {
        "success": True,
        "sanitized_query": sanitized_query,
        "details": "Payload successfully validated, normalized, moderated, and cleared."
    }


import uuid

@router.post("/chat", status_code=status.HTTP_200_OK)
async def post_chat(
    request: Request,
    body: ChatRequest,
    sanitized_query: str = Depends(security_pipeline),
    current_user: AuthenticatedUser = Depends(get_current_user_with_rate_limit),
    graph = Depends(get_graph)
) -> Dict[str, Any]:
    """
    POST /chat
    Orchestrates the multi-stage query lifecycle:
    1. Checks RAG Answer Cache (Redis 1 Hour TTL). On hit, returns cached response.
    2. Invokes LangGraph search pipeline.
    3. Enforces output security checking (moderations, leakage, PII redactions).
    4. Validates output schema using Pydantic, executing single retry on model errors.
    """
    start_time = time.perf_counter()
    thread_id = body.thread_id or str(uuid.uuid4())

    # 0. Instant Greeting Check
    greetings = {"hi", "hello", "hey", "namaste", "good morning", "good afternoon", "good evening", "hi there", "hello there", "who are you"}
    clean_q = sanitized_query.lower().strip("!.,? ")
    if clean_q in greetings or clean_q.startswith(("hi ", "hello ", "hey ")):
        if len(clean_q.split()) <= 3:
            return {
                "answer": "Hello! I am your Enterprise AI-KOS Assistant. How can I help you today with Bristol Community College policies, the Employee Handbook, or campus information?",
                "sources": [],
                "page_numbers": [],
                "confidence": 1.0,
                "thread_id": thread_id,
                "cache_status": "BYPASS",
                "response_time_ms": round((time.perf_counter() - start_time) * 1000, 2)
            }

    # 1. Answer cache hit check
    cached_response = answer_cache.get(sanitized_query)
    if cached_response is not None:
        latency = time.perf_counter() - start_time
        cached_response["thread_id"] = thread_id
        cached_response["cache_status"] = "HIT"
        cached_response["response_time_ms"] = round(latency * 1000, 2)
        return cached_response

    # Prepare configuration and state variables
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "user_id": current_user.id,
        "query": sanitized_query,
        "documents": [],
        "retrieved_chunks": [],
        "web_used": False,
        "spotlighted_context": "",
        "answer": "",
        "metadata": {}
    }

    # Executing graph with Pydantic response validation and single-retry capability
    result = None
    validation_attempts = 2  # Allows one retry

    for attempt in range(validation_attempts):
        try:
            logger.info(f"Invoking graph workflow (attempt {attempt + 1}) for query: '{sanitized_query}'")
            # Clear previous response details if retrying
            if attempt > 0:
                initial_state["metadata"]["retry_attempt"] = attempt

            result = graph.invoke(initial_state, config=config)

            # 2. Extract elements for Pydantic validation
            answer = result.get("answer", "")
            meta = result.get("metadata", {}) or {}
            sources = meta.get("sources", [])
            pages = meta.get("page_numbers", [])
            confidence = meta.get("confidence", 1.0)

            # Validate response schema using Pydantic RAGResponse model
            validated = RAGResponse(
                answer=answer,
                sources=sources,
                page_numbers=pages,
                confidence=confidence,
                metadata=meta
            )
            
            # Validation succeeded
            break
        except Exception as e:
            logger.warning(f"RAG Response schema validation failed on attempt {attempt + 1}: {e}")
            if attempt == validation_attempts - 1:
                # Retries exhausted: propagate error details
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Response validation failed. Schema invalid: {str(e)}"
                )

    # 3. Output security scans
    output_start = time.perf_counter()
    sanitized_answer, is_blocked, reason = await output_security.scan_output(result.get("answer", ""))
    output_latency_ms = round((time.perf_counter() - output_start) * 1000, 2)
    logger.info(f"[timing] Output Validation: {output_latency_ms}ms")
    if is_blocked:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": reason,
                "message": sanitized_answer
            }
        )

    # Finalize response structure
    latency = time.perf_counter() - start_time
    metadata = dict(result.get("metadata", {}) or {})
    metadata["latency_report"] = {
        "input_security_ms": getattr(request.state, "security_latency_ms", 0.0),
        "embedding_ms": result.get("timings", {}).get("embedding_ms", 0.0),
        "retrieval_ms": result.get("timings", {}).get("retrieval_ms", 0.0),
        "rrf_ms": result.get("timings", {}).get("rrf_ms", 0.0),
        "reranking_ms": result.get("timings", {}).get("reranking_ms", 0.0),
        "crag_ms": result.get("timings", {}).get("crag_ms", 0.0),
        "llm_ms": result.get("timings", {}).get("llm_ms", 0.0),
        "self_rag_ms": result.get("timings", {}).get("self_rag_ms", 0.0),
        "output_validation_ms": output_latency_ms,
        "total_ms": round(latency * 1000, 2),
    }
    metadata["cache_stats"] = {
        "answer_cache": answer_cache.get_stats(),
        "embedding_cache": None,
    }
    metadata["cache_stats"]["embedding_cache"] = None
    response_data = {
        "success": True,
        "thread_id": thread_id,
        "answer": sanitized_answer,
        "sources": result.get("metadata", {}).get("sources", []),
        "page_numbers": result.get("metadata", {}).get("page_numbers", []),
        "confidence": round(result.get("metadata", {}).get("confidence", 1.0), 2),
        "metadata": metadata,
        "cache_status": "MISS",
        "response_time_ms": round(latency * 1000, 2)
    }

    # Store successful response in AnswerCache
    answer_cache.set(sanitized_query, response_data)

    return response_data
