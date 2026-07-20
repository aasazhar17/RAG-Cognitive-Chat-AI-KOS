import time
import uuid
import logging
from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
from starlette.middleware.cors import CORSMiddleware

logger = logging.getLogger("backend.middleware")


class EnterpriseMiddleware(BaseHTTPMiddleware):
    """
    Middleware combining Request Logging, Process Timing, and Correlation ID injection
    to provide cohesive trace tracking in distributed logs.
    """
    async def dispatch(self, request: Request, call_next) -> Response:
        # Extract existing Correlation ID or generate a new one
        correlation_id = request.headers.get("X-Correlation-ID") or str(uuid.uuid4())
        
        # Bind correlation ID to request state so controllers can access it
        request.state.correlation_id = correlation_id
        
        start_time = time.time()
        
        # Log incoming HTTP request details
        logger.info(
            f"[{correlation_id}] INBOUND {request.method} {request.url.path} "
            f"Client={request.client.host if request.client else 'Unknown'}"
        )

        try:
            response = await call_next(request)
        except Exception as e:
            # Let the exception handlers capture the exception, but log the failure point
            logger.error(f"[{correlation_id}] Request encountered critical error: {e}", exc_info=True)
            raise e

        # Calculate time taken in milliseconds
        process_time_ms = int((time.time() - start_time) * 1000)

        # Inject tracing metadata into response headers
        response.headers["X-Correlation-ID"] = correlation_id
        response.headers["X-Process-Time"] = f"{process_time_ms}ms"

        # Log completion response details
        logger.info(
            f"[{correlation_id}] OUTBOUND {request.method} {request.url.path} "
            f"Status={response.status_code} Duration={process_time_ms}ms"
        )

        return response


def setup_middlewares(app: FastAPI) -> None:
    """
    Configures app-wide middlewares including CORS and trace-logging middleware.
    """
    # 1. CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Adjust origin configurations in production setups
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 2. Enterprise Logging and Tracing Middleware
    app.add_middleware(EnterpriseMiddleware)
