import logging
import time
from typing import Optional

# Dedicated audit logger instance
audit_logger = logging.getLogger("security.audit")


def log_security_event(
    user_id: str,
    ip_address: str,
    detection_layer: str,
    threat_type: str,
    outcome: str,  # "BLOCKED" or "ALLOWED"
    details: Optional[str] = None
) -> None:
    """
    Formulates a structured security event log.
    Strictly avoids logging user raw input queries to comply with privacy rules
    (e.g., GDPR, CCPA, HIPAA).
    """
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S %Z", time.gmtime())
    
    # Standard security log dictionary payload
    event = {
        "timestamp": timestamp,
        "user_id": user_id,
        "ip_address": ip_address,
        "detection_layer": detection_layer,
        "threat_type": threat_type,
        "outcome": outcome,
        "details": details or "None"
    }

    # Log at appropriate level: threats are logged as warnings, regular runs as info.
    if outcome == "BLOCKED":
        audit_logger.warning(
            f"[SECURITY AUDIT] BLOCKED | Layer={detection_layer} | Threat={threat_type} | "
            f"User={user_id} | IP={ip_address} | Details={event['details']}"
        )
    else:
        audit_logger.info(
            f"[SECURITY AUDIT] ALLOWED | Layer={detection_layer} | "
            f"User={user_id} | IP={ip_address}"
        )
