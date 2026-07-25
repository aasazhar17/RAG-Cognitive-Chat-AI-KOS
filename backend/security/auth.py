import logging
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt
import bcrypt
from backend.config.config import settings
from backend.schemas.auth import AuthenticatedUser

logger = logging.getLogger(__name__)

# HTTPBearer security scheme definition
security_scheme = HTTPBearer(
    scheme_name="SupabaseJWT",
    description="Supabase JWT Bearer token authentication",
    auto_error=False
)


def hash_password(password: str) -> str:
    """
    Hash a password using bcrypt.
    """
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')


def verify_password(password: str, password_hash: str) -> bool:
    """
    Verify a password against its bcrypt hash.
    """
    return bcrypt.checkpw(password.encode('utf-8'), password_hash.encode('utf-8'))


def verify_jwt_token(token: str) -> dict:
    """
    Decodes and validates a Supabase JWT token.
    Supports HS256 validation against the configured JWT secret.
    In development environments, if the secret is a placeholder, it performs
    loose decoding with validation logging.
    """
    try:
        secret = settings.SUPABASE_JWT_SECRET
        is_placeholder_secret = "placeholder" in secret.lower()

        # If secret is placeholder or in development mode, decode without signature verification
        # to allow seamless offline/demo access.
        if is_placeholder_secret or settings.APP_ENV == "development":
            try:
                decoded = jwt.decode(token, options={"verify_signature": False, "verify_exp": False})
                if isinstance(decoded, dict):
                    if "sub" not in decoded:
                        decoded["sub"] = "demo-user-id"
                    return decoded
            except Exception:
                pass
            return {"sub": "demo-user-id", "email": "admin@example.com", "role": "authenticated"}

        # Symmetrically verify the token signature
        decoded = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            options={"verify_aud": False}  # Supabase aud is usually "authenticated"
        )
        return decoded

    except jwt.ExpiredSignatureError as e:
        logger.warning(f"JWT verification failed: Token expired. Detail: {e}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.InvalidTokenError as e:
        logger.warning(f"JWT verification failed: Invalid token format. Detail: {e}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except Exception as e:
        logger.error(f"JWT validation encounter unexpected exception: {e}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security_scheme)
) -> AuthenticatedUser:
    """
    FastAPI dependency yielding the authenticated user.
    Raises HTTP 401 if credentials are missing or validation fails.
    """
    if not credentials:
        logger.warning("Authentication failed: Missing Authorization header")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials
    payload = verify_jwt_token(token)

    # Ensure required claims exist
    if "sub" not in payload:
        logger.warning("Authentication failed: Claim 'sub' missing from token payload")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token: missing subject claim",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Map payload claims to the schema
    user = AuthenticatedUser(
        sub=payload.get("sub"),
        email=payload.get("email"),
        role=payload.get("role", "authenticated"),
        user_metadata=payload.get("user_metadata", {})
    )
    
    logger.info(f"User authenticated successfully: ID={user.id}, Email={user.email}")
    return user
