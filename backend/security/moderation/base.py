from abc import ABC, abstractmethod


class BaseModerator(ABC):
    """
    Abstract Base Class defining the contract for Content Moderation.
    Decoupled from specific LLM providers or third-party web endpoints.
    """
    @abstractmethod
    async def moderate(self, text: str) -> bool:
        """
        Analyzes the text query for moderation violations.
        Returns:
            bool: True if query is approved (safe), False if flagged (unsafe).
        """
        pass
