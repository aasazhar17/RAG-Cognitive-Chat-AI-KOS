from typing import Optional, Dict, Any

from pydantic import BaseModel, Field

try:
    from pydantic import EmailStr
except ImportError:  # pragma: no cover - compatibility fallback
    EmailStr = str


class AuthenticatedUser(BaseModel):
    """
    Schema representing the authenticated user extracted from the Supabase JWT.
    """
    id: str = Field(..., alias="sub", description="Unique Supabase user identifier")
    email: Optional[EmailStr] = Field(default=None, description="User email address")
    role: str = Field(default="authenticated", description="User authorization role")
    user_metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Metadata associated with user")

    model_config = {
        "populate_by_name": True
    }
