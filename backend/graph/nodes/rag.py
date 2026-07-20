import logging
import time
from typing import Dict, Any, List

from backend.graph.state import GraphState
from backend.services.embedding_service import EmbeddingService
from backend.services.hyde_service import HyDEService
from backend.services.retrieval_service import RetrievalService
from backend.services.reranker_service import RerankerService
from backend.services.crag_service import CRAGService
from backend.services.generation_service import GenerationService
from backend.repositories.chroma_vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

# Initialize services
embedding_service = EmbeddingService()
hyde_service = HyDEService(embedding_service=embedding_service)
vector_store = ChromaVectorStore()
retrieval_service = RetrievalService(vector_store=vector_store)
reranker_service = RerankerService()
crag_service = CRAGService()
generation_service = GenerationService()


def embedding_cache_node(state: GraphState) -> Dict[str, Any]:
    """
    Graph Node executing query embedding generation, checking the Upstash Redis cache.
    """
    query = state.get("query", "")
    logger.info(f"LangGraph Node [embedding_cache]: Generating query vector for '{query}'")
    
    query_embedding = embedding_service.get_embedding(query)
    return {"query_embedding": query_embedding}


def hyde_node(state: GraphState) -> Dict[str, Any]:
    """
    Graph Node executing HyDE. Generates 3 hypothetical passages and averages vectors.
    """
    query = state.get("query", "")
    logger.info(f"LangGraph Node [hyde]: Refining query vector using HyDE for '{query}'")
    
    hyde_embedding = hyde_service.get_hyde_embedding(query)
    return {"hyde_embedding": hyde_embedding}


def hybrid_retrieval_node(state: GraphState) -> Dict[str, Any]:
    """
    Graph Node performing Dense search (with HyDE embedding) and Sparse search (with query).
    """
    query = state.get("query", "")
    hyde_embedding = state.get("hyde_embedding", [])
    
    logger.info("LangGraph Node [hybrid_retrieval]: Launching Dense and BM25 search.")
    
    dense_results = retrieval_service.dense_search(hyde_embedding, limit=50)
    sparse_results = retrieval_service.sparse_search(query, limit=50)
    
    # Store both results in the state parameters
    return {
        "documents": dense_results,
        "retrieved_chunks": sparse_results
    }


def rrf_node(state: GraphState) -> Dict[str, Any]:
    """
    Graph Node blending Dense and Sparse candidates using Reciprocal Rank Fusion.
    """
    dense_results = state.get("documents", [])
    sparse_results = state.get("retrieved_chunks", [])
    
    logger.info("LangGraph Node [rrf]: Merging candidate list using Reciprocal Rank Fusion.")
    
    # Run blending logic using K=60
    candidates = {}
    rrf_scores = {}
    rrf_k = 60

    for idx, doc in enumerate(dense_results):
        doc_id = doc["id"]
        candidates[doc_id] = doc
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + idx + 1))

    for idx, doc in enumerate(sparse_results):
        doc_id = doc["id"]
        if doc_id not in candidates:
            candidates[doc_id] = doc
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + idx + 1))

    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    blended = []
    for doc_id in sorted_ids:
        cand = dict(candidates[doc_id])
        cand["rrf_score"] = rrf_scores[doc_id]
        blended.append(cand)

    logger.info(f"RRF: Blended {len(blended)} candidates.")
    return {"retrieved_chunks": blended}


def cross_encoder_node(state: GraphState) -> Dict[str, Any]:
    """
    Graph Node executing Cross-Encoder BAAI/bge-reranker-base reranking, returning Top 10.
    """
    query = state.get("query", "")
    retrieved_chunks = state.get("retrieved_chunks", [])
    
    logger.info("LangGraph Node [cross_encoder]: Reranking candidates...")
    reranked = reranker_service.rerank(query, retrieved_chunks, top_n=10)
    
    return {"retrieved_chunks": reranked}


def crag_node(state: GraphState) -> Dict[str, Any]:
    """
    Graph Node running Corrective RAG confidence checking and Tavily web enrichments.
    """
    query = state.get("query", "")
    retrieved_chunks = state.get("retrieved_chunks", [])
    
    logger.info("LangGraph Node [crag]: Running context relevance grading and enrichment...")
    enriched, web_called = crag_service.evaluate_and_enrich(query, retrieved_chunks)
    
    return {
        "retrieved_chunks": enriched,
        "web_used": web_called
    }


def spotlighting_node(state: GraphState) -> Dict[str, Any]:
    """
    Graph Node formatting chunks inside semantic XML tags (<context>...</context>).
    """
    retrieved_chunks = state.get("retrieved_chunks", [])
    
    logger.info("LangGraph Node [spotlighting]: Wrapping chunks in XML tags...")
    spotlighted = crag_service.spotlight_context(retrieved_chunks)
    
    return {"spotlighted_context": spotlighted}


def llm_generation_node(state: GraphState) -> Dict[str, Any]:
    """
    Graph Node generating grounded response using the spotlighted contexts.
    """
    query = state.get("query", "")
    spotlighted_context = state.get("spotlighted_context", "")
    web_used = state.get("web_used", False)
    metadata = state.get("metadata", {}) or {}
    
    attempts = metadata.get("attempts", 0) + 1
    logger.info(f"LangGraph Node [llm_generation]: Generating response (attempt {attempts})...")
    
    answer = generation_service._generate_raw_answer(query, spotlighted_context, web_used)
    
    metadata_copy = dict(metadata)
    metadata_copy["attempts"] = attempts
    
    return {
        "answer": answer,
        "metadata": metadata_copy
    }


def self_rag_node(state: GraphState) -> Dict[str, Any]:
    """
    Graph Node running groundedness, relevance, and completeness Self-RAG evaluations.
    """
    query = state.get("query", "")
    spotlighted_context = state.get("spotlighted_context", "")
    answer = state.get("answer", "")
    retrieved_chunks = state.get("retrieved_chunks", [])
    metadata = state.get("metadata", {}) or {}
    
    logger.info("LangGraph Node [self_rag]: Auditing generated answer quality...")
    scores = generation_service.evaluate_self_rag(query, spotlighted_context, answer)
    
    groundedness = scores.get("groundedness", 0.0)
    relevance = scores.get("relevance", 0.0)
    completeness = scores.get("completeness", 0.0)
    confidence = (groundedness + relevance + completeness) / 3.0

    # Extract sources and pages
    sources = list(set(c.get("metadata", {}).get("filename", "Unknown") for c in retrieved_chunks))
    
    pages_set = set()
    for c in retrieved_chunks:
        page_val = c.get("metadata", {}).get("page_number", 1)
        try:
            pages_set.add(int(page_val))
        except (ValueError, TypeError):
            pages_set.add(1)
    pages = sorted(list(pages_set))

    # Update metadata details
    metadata_copy = dict(metadata)
    metadata_copy["self_rag_scores"] = scores
    metadata_copy["confidence"] = confidence
    metadata_copy["sources"] = sources
    metadata_copy["page_numbers"] = pages
    metadata_copy["processed_at"] = time.time()
    metadata_copy["node"] = "self_rag"
    
    logger.info(f"Self-RAG Audit Result: Grounded={groundedness:.2f}, Relevance={relevance:.2f}, Complete={completeness:.2f}")
    
    return {"metadata": metadata_copy}
