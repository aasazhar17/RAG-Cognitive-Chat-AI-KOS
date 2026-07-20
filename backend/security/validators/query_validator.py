import re
import unicodedata
from pydantic import BaseModel, Field, field_validator, ValidationInfo
from fastapi import HTTPException, status

# Regex to enforce allowed characters: alphanumeric, spaces, standard punctuation
# and standard mathematical symbols. Avoids terminal control codes or non-printable chars.
ALLOWED_CHARS_REGEX = re.compile(r"^[a-zA-Z0-9\s.,!?;:()'\-\"/\$€£+=@#&_\[\]{}<>*%]+$")


class SecureQueryRequest(BaseModel):
    """
    Pydantic model representing Layer 1 validation and Layer 3 text normalization.
    Performs length constraints, unicode normalization, space trimming, and validation.
    """
    query: str = Field(
        ...,
        min_length=3,
        max_length=5000,
        description="The primary user text query to validate and sanitize"
    )

    @field_validator("query", mode="before")
    @classmethod
    def normalize_and_validate_query(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Query must be a string")

        # 1. Unicode Normalization (NFKC - Normalization Form Compatibility Composition)
        normalized = unicodedata.normalize("NFKC", v)

        # 2. Whitespace Normalization (Trim edges, collapse multiple spaces to a single space)
        normalized = " ".join(normalized.strip().split())

        # 3. Check length constraints after normalization
        if len(normalized) < 3:
            raise ValueError("Query is too short. Minimum length is 3 characters.")
        if len(normalized) > 5000:
            raise ValueError("Query is too long. Maximum length is 5000 characters.")

        # 4. Allowed Characters validation
        # We check characters unless it is empty (which is caught by length)
        # Note: We allow standard printable unicode character arrays. If regex fails, raise ValueError.
        if normalized and not ALLOWED_CHARS_REGEX.match(normalized):
            raise ValueError(
                "Query contains forbidden characters. "
                "Only standard alphanumeric, space, and common symbols are allowed."
            )

        return normalized


def validate_input_query_locally(query: str) -> str:
    """
    Helper function to validate raw input query string outside of Pydantic model parsing.
    Raises HTTPException 400 if validation fails.
    """
    try:
        model = SecureQueryRequest(query=query)
        return model.query
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "error": {
                    "code": "MALFORMED_INPUT",
                    "message": f"Input validation failed: {str(e)}",
                    "details": None
                }
            }
        )
