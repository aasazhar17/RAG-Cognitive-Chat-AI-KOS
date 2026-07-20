import re
import logging
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi

from backend.repositories.base_vector_store import BaseVectorStore

logger = logging.getLogger(__name__)


class RetrievalService:
    """
    Hybrid Retrieval Service combining ChromaDB Dense Vector Search
    with BM25 Sparse Search, merged using Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, vector_store: BaseVectorStore):
        self.vector_store = vector_store

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenizes input string by extracting alphanumeric words in lowercase.
        """
        return re.findall(r"\w+", text.lower())

    def dense_search(
        self,
        query_embedding: List[float],
        limit: int = 50,
        document_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Performs vector semantic search against the ChromaDB collection.
        """
        where_filter = {"document_id": document_id} if document_id else None
        try:
            results = self.vector_store.search(
                query_embedding=query_embedding,
                limit=limit,
                where_filter=where_filter
            )
            logger.info(f"Dense search retrieved {len(results)} candidate chunks.")
            return results
        except Exception as e:
            logger.error(f"Dense vector search failed: {e}")
            return []

    def sparse_search(
        self,
        query: str,
        limit: int = 50,
        document_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Performs BM25 search over all chunks loaded from the vector collection.
        """
        try:
            # Load all chunks for document matching
            all_chunks = self.vector_store.get_all_chunks(document_id=document_id)
            if not all_chunks:
                logger.warning("BM25: Vector store has no document chunks indexed.")
                return []

            # Prepare tokenized corpus
            tokenized_corpus = [self._tokenize(chunk["text"]) for chunk in all_chunks]
            bm25 = BM25Okapi(tokenized_corpus)

            # Score against query tokens
            query_tokens = self._tokenize(query)
            scores = bm25.get_scores(query_tokens)

            # Map scores to chunks
            ranked_chunks = []
            for idx, score in enumerate(scores):
                # Keep original metadata structure
                chunk_copy = dict(all_chunks[idx])
                chunk_copy["sparse_score"] = float(score)
                ranked_chunks.append(chunk_copy)

            # Sort descending by sparse score
            ranked_chunks.sort(key=lambda x: x["sparse_score"], reverse=True)
            results = ranked_chunks[:limit]
            logger.info(f"Sparse BM25 search retrieved {len(results)} candidate chunks.")
            return results
        except Exception as e:
            logger.error(f"Sparse BM25 search failed: {e}", exc_info=True)
            return []

    def hybrid_search(
        self,
        query: str,
        query_embedding: List[float],
        document_id: Optional[str] = None,
        limit: int = 50,
        rrf_k: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Retrieves Top 50 Dense candidates and Top 50 Sparse candidates,
        blending them using Reciprocal Rank Fusion (RRF).
        """
        logger.info(f"Executing Hybrid Retrieval for query: '{query}'")

        # 1. Fetch dense candidates (up to 50)
        dense_results = self.dense_search(query_embedding, limit=limit, document_id=document_id)

        # 2. Fetch sparse candidates (up to 50)
        sparse_results = self.sparse_search(query, limit=limit, document_id=document_id)

        # 3. Apply Reciprocal Rank Fusion (RRF)
        # Map element id to elements and count RRF scores
        candidates: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = {}

        # Dense ranks
        for rank_idx, doc in enumerate(dense_results):
            doc_id = doc["id"]
            candidates[doc_id] = doc
            # rank is 1-indexed
            rank = rank_idx + 1
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

        # Sparse BM25 ranks
        for rank_idx, doc in enumerate(sparse_results):
            doc_id = doc["id"]
            if doc_id not in candidates:
                candidates[doc_id] = doc
            rank = rank_idx + 1
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

        # Sort the unified candidate set based on RRF scores
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        merged_results = []
        for doc_id in sorted_ids:
            candidate = dict(candidates[doc_id])
            candidate["rrf_score"] = rrf_scores[doc_id]
            merged_results.append(candidate)

        logger.info(f"RRF Hybrid Search complete. Blended {len(merged_results)} unique candidates.")
        return merged_results
