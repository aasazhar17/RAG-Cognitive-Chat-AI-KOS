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
        self._model_loaded = False
        self._real_model_requested = False

        try:
            import os
            self._real_model_requested = os.environ.get("USE_REAL_RERANKER", "False").lower() in {"1", "true", "yes", "on"}
        except Exception:
            self._real_model_requested = False

    def preload_model(self) -> None:
        """Load the Hugging Face reranker exactly once, and reuse the instance thereafter."""
        self._load_model()

    def _load_model(self) -> None:
        if self._model_loaded:
            return
        self._model_loaded = True

        import os
        import sys
        is_low_resource = os.environ.get("LOW_RESOURCE_MODE", "False").lower() == "true"
        is_testing = settings.APP_ENV == "test" or "pytest" in sys.modules
        use_real_model = self._real_model_requested and not is_testing and not is_low_resource

        if use_real_model:
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification

                logger.info("Initializing Cross-Encoder model BAAI/bge-reranker-base (Lazy Loading)...")
                self.tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-reranker-base")
                self.model = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-base")
                self.model.eval()
                self.use_real_model = True
                logger.info("BAAI/bge-reranker-base loaded successfully.")
            except Exception as e:
                logger.warning(
                    f"Reranker: Could not load Hugging Face model (falling back to lexical overlap matcher). Error: {e}"
                )
                self.use_real_model = False
        else:
            self.use_real_model = False
            logger.info("Reranker: Lexical overlap mode active (real reranker disabled by default or low resource active).")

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

        if len(candidates) <= 3:
            logger.info("Reranker: candidate set is small; skipping model load and using lightweight lexical rerank.")
            self._load_model()

        self._load_model()
        scored_candidates = []

        if self.use_real_model:
            try:
                import torch
                import math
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
                    # Sigmoid probability normalization
                    prob_score = 1.0 / (1.0 + math.exp(-float(score)))
                    cand_copy["rerank_score"] = prob_score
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
