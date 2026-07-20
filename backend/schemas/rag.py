from pydantic import BaseModel, Field
from typing import List, Dict, Any


class RAGResponse(BaseModel):
    """
    Pydantic schema enforcing structured outputs for all grounded search queries.
    """
    answer: str = Field(description="Contextually grounded response text.")
    sources: List[str] = Field(default_factory=list, description="Original source document titles or URLs.")
    page_numbers: List[int] = Field(default_factory=list, description="Original page citations within sources.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence grade score.")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Execution run metadata details.")
