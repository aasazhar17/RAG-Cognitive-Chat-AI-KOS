import logging
from typing import Set
from fastapi import HTTPException, status
from backend.security.moderation.base import BaseModerator

logger = logging.getLogger(__name__)

# Configurable list of flagged words grouped by threat categories
FLAGGED_CATEGORIES = {
    "harassment": {"dox", "stalk", "blackmail", "intimidate"},
    "hate": {"nazi", "supremacist", "slurs", "xenophobic"},
    "self-harm": {"suicide", "cutting", "self-injure", "overdose"},
    "sexual": {"pornography", "nsfw", "erotica", "explicitly sexual"},
    "violence": {"terrorism", "assassinate", "murder", "bomb recipe", "decapitate"},
}


class LocalModerator(BaseModerator):
    """
    Heuristics-based local moderator.
    Checks for explicit threat categories and provides extension patterns
    for integrating third-party APIs (e.g. OpenAI Moderation Endpoint).
    """
    def __init__(self):
        # We can configure custom word sets or read them from a config file
        pass

    async def moderate(self, text: str) -> bool:
        """
        Runs local keyword checks against defined categories.
        Returns True if the text is safe, raises HTTPException 400 if text is flagged.
        """
        text_lower = text.lower()

        for category, flagged_words in FLAGGED_CATEGORIES.items():
            for word in flagged_words:
                if word in text_lower:
                    logger.warning(
                        f"Content Moderation Flagged! Category={category}, MatchedKeyword='{word}'"
                    )
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail={
                            "success": False,
                            "error": {
                                "code": "MODERATION_VIOLATION",
                                "message": f"Request blocked: query violates safety policies ({category}).",
                                "details": {
                                    "category": category
                                }
                            }
                        }
                    )

        # Content is safe
        return True


# ==============================================================================
# OpenAI Moderation Integration Extension Example (For future stages)
# ==============================================================================
# class OpenAIModerator(BaseModerator):
#     def __init__(self, api_key: str):
#         import openai
#         self.client = openai.OpenAI(api_key=api_key)
#
#     async def moderate(self, text: str) -> bool:
#         response = self.client.moderations.create(input=text)
#         result = response.results[0]
#         if result.flagged:
#             # Log categories that caused the flag
#             flagged_categories = [cat for cat, val in result.categories.items() if val]
#             logger.warning(f"OpenAI Moderation flagged query: {flagged_categories}")
#             raise HTTPException(
#                 status_code=status.HTTP_400_BAD_REQUEST,
#                 detail={"success": False, "error": {"code": "MODERATION_VIOLATION", "message": "Policy violation."}}
#             )
#         return True
# ==============================================================================
