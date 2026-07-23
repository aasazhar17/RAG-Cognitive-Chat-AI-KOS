import re
import unicodedata
from pydantic import BaseModel, Field, field_validator, ValidationInfo
from fastapi import HTTPException, status

# Regex to enforce allowed characters: alphanumeric, spaces, standard punctuation
# and standard mathematical symbols. Avoids terminal control codes or non-printable chars.
# Regex to enforce allowed characters: alphanumeric, spaces, standard punctuation, and smart quotes
ALLOWED_CHARS_REGEX = re.compile(r"^[a-zA-Z0-9\s.,!?;:()'\-\"/\$€£+=@#&_\[\]{}<>*%\u2010-\u201f\u2013\u2014’‘“”–—]+$")


class SecureQueryRequest(BaseModel):
    """
    Pydantic model representing Layer 1 validation and Layer 3 text normalization.
    Performs length constraints, unicode normalization, space trimming, and validation.
    """
    query: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="The primary user text query to validate and sanitize"
    )

    @field_validator("query", mode="before")
    @classmethod
    def normalize_and_validate_query(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Query must be a string")

        # 1. Replace newlines, tabs, and smart quotes before normalization
        clean_v = v.replace("\n", " ").replace("\r", " ").replace("\t", " ")
        clean_v = clean_v.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")

        # 2. Unicode Normalization (NFKC - Normalization Form Compatibility Composition)
        normalized = unicodedata.normalize("NFKC", clean_v)

        # 3. Whitespace Normalization (Trim edges, collapse multiple spaces to a single space)
        normalized = " ".join(normalized.strip().split())

        # Clean conversational Hinglish/English prefixes & fillers
        normalized = re.sub(r"^(?:bhai|bhaiya|bro|dude|hey|hello|sir|please)\s+", "", normalized, flags=re.IGNORECASE).strip()
        normalized = re.sub(r"\b(?:bata|batao|batayein|bataen|kya\s*h|kya\s*hai|ky\s*ahai|ke\s*bare\s*me|ke\s*baare\s*me|mujhe|mujho|give\s*me|all\s*names?|se\s*related|sab\s*kuch|ek\s*answer\s*me|step\s*by\s*step)\b", "", normalized, flags=re.IGNORECASE).strip()
        normalized = " ".join(normalized.split())

        # Hinglish phrase to English policy keyword mapping
        lower_n = normalized.lower()
        if "notice period" in lower_n or "notice" in lower_n:
            normalized = normalized + " resignation termination notice period"
        if "late" in lower_n or "late aane" in lower_n:
            normalized = normalized + " tardiness late arrival attendance disciplinary action"
        if "attendance" in lower_n:
            normalized = normalized + " attendance policy working hours"
        if "resign" in lower_n:
            normalized = normalized + " resignation procedure notice period"
        if "probation" in lower_n:
            normalized = normalized + " probationary period classified employees trial period"

        # Common domain typos & expansions
        if "persidant" in normalized.lower() or "presidant" in normalized.lower() or "president" in normalized.lower():
            normalized = re.sub(r"\bpersidant\b|\bpresidant\b|\bpresident\b", "president John J Sbrega president's council organizational chart", normalized, flags=re.IGNORECASE)
        if "postion" in normalized.lower():
            normalized = re.sub(r"\bpostion\b", "position", normalized, flags=re.IGNORECASE)
        if "trutees" in normalized.lower() or "trustee" in normalized.lower():
            normalized = re.sub(r"\btrutees\b|\btrustee\b", "board of trustees", normalized, flags=re.IGNORECASE)
        if "trail period" in normalized.lower():
            normalized = re.sub(r"trail period", "probationary trial period", normalized, flags=re.IGNORECASE)
        if "ill" in normalized.lower() and "health" in normalized.lower():
            normalized = normalized + " emergency illness sick leave policy"

        # 4. Check length constraints after normalization
        if not normalized:
            raise ValueError("Query is empty. Minimum length is 1 character.")
        if len(normalized) > 5000:
            raise ValueError("Query is too long. Maximum length is 5000 characters.")

        # 5. Allowed Characters validation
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
