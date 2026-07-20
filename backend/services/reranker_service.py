import logging
from typing import List, Dict, Any
from backend.config.config import settings

logger = logging.getLogger(__name__)


class RerankerService:
    """
    Cross-Encoder Reranker Service.
    Uses 'BAAI/bge-reranker-base' to evaluate alignment of retrieved chunks
    with the search query, returning the Top 10.
    Falls back to a keyword/semantic overlap scoring algorithm when offline,
    during testing, or when system memory/model downloads are constrained.
    """
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.use_real_model = False

        # Attempt to load Hugging Face libraries if environment supports it and not low resource
        import os
        is_low_resource = os.environ.get("LOW_RESOURCE_MODE", "False").lower() == "true"

        if settings.APP_ENV != "test" and not is_low_resource:
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                
                logger.info("Initializing Cross-Encoder model BAAI/bge-reranker-base...")
                self.tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-reranker-base")
                self.model = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-base")
                self.model.eval()
                self.use_real_model = True
                logger.info("BAAI/bge-reranker-base loaded successfully.")
            except Exception as e:
                logger.warning(
                    f"Reranker: Could not load Hugging Face model (falling back to lexical overlap matcher). Error: {e}"
                )
        else:
            logger.info("Reranker: Lexical overlap mode active (low resource or test mode active).")

    def _lexical_score(self, query: str, text: str) -> float:
        """
        Computes a deterministic overlap similarity score between query tokens and document tokens.
        """
        q_tokens = set(query.lower().split())
        t_tokens = set(text.lower().split())
        if not q_tokens:
            return 0.0
        # Calculate intersection over query ratio
        intersection = q_tokens.intersection(t_tokens)
        return len(intersection) / len(q_tokens)

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_n: int = 10) -> List[Dict[str, Any]]:
        """
        Reranks a list of candidate document chunks based on query alignment.
        Returns the Top 10 (or top_n) candidates.
        """
        if not candidates:
            return []

        scored_candidates = []

        if self.use_real_model:
            try:
                import torch
                # Batch evaluation using Hugging Face
                texts = [c["text"] for c in candidates]
                pairs = [[query, text] for text in texts]
                
                with torch.no_grad():
                    inputs = self.tokenizer(
                        pairs,
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                        max_length=512
                    )
                    logits = self.model(**inputs).logits.view(-1,).float().tolist()
                
                for idx, score in enumerate(logits):
                    cand_copy = dict(candidates[idx])
                    cand_copy["rerank_score"] = float(score)
                    scored_candidates.append(cand_copy)

            except Exception as e:
                logger.error(f"HF Reranker execution failed, falling back to lexical scoring. Error: {e}")
                self.use_real_model = False  # disable real model for future calls in this session

        # If not using real model or fallback was triggered
        if not self.use_real_model:
            for cand in candidates:
                cand_copy = dict(cand)
                cand_copy["rerank_score"] = self._lexical_score(query, cand["text"])
                scored_candidates.append(cand_copy)

        # Sort descending by rerank score
        scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        results = scored_candidates[:top_n]
        
        logger.info(f"Reranking complete. Selected top {len(results)} chunks out of {len(candidates)} candidates.")
        return results
