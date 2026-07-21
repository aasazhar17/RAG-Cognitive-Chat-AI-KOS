import json
import logging
import time
from fastapi import Request, Depends, HTTPException, status
from backend.schemas.auth import AuthenticatedUser
from backend.security.auth import get_current_user
from backend.security.validators.query_validator import validate_input_query_locally
from backend.security.scanners.regex_scanner import scan_regex_injections
from backend.security.scanners.llm_guard_scanner import llm_guard_scanner
from backend.security.pii.pii_detector import redact_pii
from backend.security.moderation.local_moderator import LocalModerator
from backend.security.logging import log_security_event

logger = logging.getLogger(__name__)

# Instantiate moderation instance
moderator = LocalModerator()


async def security_pipeline(
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user)
) -> str:
    """
    FastAPI reusable dependency executing the multi-layered Input Security Pipeline.
    Intercepts HTTP payloads, validates length constraints, scans patterns,
    redacts PII, moderates profanity, logs events, and injects clean text back.
    
    Returns:
        str: The sanitized query string.
    """
    ip_address = request.client.host if request.client else "Unknown-IP"
    user_id = current_user.id
    raw_query = ""
    request.state.security_latency_ms = 0.0
    started = time.perf_counter()

    # --- Step A: Retrieve Query Payload ---
    if request.method in ["POST", "PUT", "PATCH"]:
        try:
            # Safely cache request stream to allow multiple body reads
            body = await request.body()
            
            # Reset request receive stream
            async def receive():
                return {"type": "http.request", "body": body}
            request._receive = receive

            if body:
                body_dict = json.loads(body.decode("utf-8"))
                raw_query = body_dict.get("query", "")
        except Exception as e:
            logger.error(f"Security pipeline failed to parse request body: {e}")
            log_security_event(user_id, ip_address, "Parsing", "MALFORMED_JSON", "BLOCKED", str(e))
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"success": False, "error": {"code": "MALFORMED_REQUEST", "message": "Failed to parse body JSON."}}
            )
    else:
        # Fallback to query params for GET requests
        raw_query = request.query_params.get("query", "")

    if not raw_query:
        # If query is not specified, bypass pipeline checks
        return ""

    try:
        # --- Layer 1 & 3: Input Normalization & Local Validation ---
        # Trims spaces, normalizes unicode, checks length and allowed chars
        normalized_query = validate_input_query_locally(raw_query)

        # --- Layer 2: Regex Injection Detection ---
        # Checks for SQLi, XSS, Prompt Jailbreaks, Base64 strings
        scan_regex_injections(normalized_query)

        # --- Layer 4: llm-guard Integration ---
        # Scans for invisible text, toxicity, prompt injection
        # L1 lowercase scanning is executed natively inside regexes/heuristics.
        scanned_query = llm_guard_scanner.scan_query(normalized_query)

        # --- Layer 5: PII Redaction ---
        # Redacts phone, credit cards, emails, Aadhaar, PAN, IP
        sanitized_query = redact_pii(scanned_query)

        # --- Layer 6: Content Moderation ---
        # Flags profanity, harassment, hate, self-harm, sexual content
        await moderator.moderate(sanitized_query)

        # --- Layer 7: Security Logging (SUCCESS / ALLOWED) ---
        log_security_event(
            user_id=user_id,
            ip_address=ip_address,
            detection_layer="All Layers",
            threat_type="None",
            outcome="ALLOWED"
        )

        # --- Step B: Inject Sanitized Query back into Request Body ---
        if request.method in ["POST", "PUT", "PATCH"]:
            try:
                body_dict["query"] = sanitized_query
                new_body = json.dumps(body_dict).encode("utf-8")
                
                async def receive_sanitized():
                    return {"type": "http.request", "body": new_body}
                request._receive = receive_sanitized
            except Exception as e:
                logger.error(f"Failed to inject sanitized query back to request state: {e}")

        request.state.security_latency_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(f"[timing] Input Security: {request.state.security_latency_ms}ms")
        return sanitized_query

    except HTTPException as http_exc:
        # Extract threat metadata from HTTP exceptions
        detail = http_exc.detail
        threat_type = "UNKNOWN"
        error_code = "HTTP_ERROR"
        
        if isinstance(detail, dict) and "error" in detail:
            error_obj = detail["error"]
            details_obj = error_obj.get("details") or {}
            threat_type = details_obj.get("threat_type", "POLICY_VIOLATION") if isinstance(details_obj, dict) else "POLICY_VIOLATION"
            error_code = error_obj.get("code", "VALIDATION_FAILURE")
        
        log_security_event(
            user_id=user_id,
            ip_address=ip_address,
            detection_layer="Active Layer",
            threat_type=threat_type,
            outcome="BLOCKED",
            details=f"Code: {error_code} | Msg: {http_exc.detail}"
        )
        request.state.security_latency_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(f"[timing] Input Security: {request.state.security_latency_ms}ms")
        raise http_exc

    except Exception as e:
        logger.critical(f"Security pipeline encountered unhandled fault: {e}", exc_info=True)
        log_security_event(user_id, ip_address, "Pipeline System", "SYSTEM_FAULT", "BLOCKED", str(e))
        request.state.security_latency_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(f"[timing] Input Security: {request.state.security_latency_ms}ms")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"success": False, "error": {"code": "SECURITY_FAULT", "message": "Input security verification failed."}}
        )
