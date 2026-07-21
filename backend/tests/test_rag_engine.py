import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from backend.cache.embedding_cache import EmbeddingCache
from backend.services.embedding_service import EmbeddingService
from backend.services.hyde_service import HyDEService
from backend.services.retrieval_service import RetrievalService
from backend.services.reranker_service import RerankerService
from backend.services.crag_service import CRAGService
from backend.services.generation_service import GenerationService
from backend.repositories.chroma_vector_store import ChromaVectorStore
from backend.graph.builder import build_graph


@pytest.fixture
def test_embedding_service():
    return EmbeddingService()


@pytest.fixture
def test_hyde_service(test_embedding_service):
    return HyDEService(embedding_service=test_embedding_service)


@pytest.fixture
def test_vector_store():
    # Use Ephemeral/in-memory ChromaDB initialized by ChromaVectorStore in test mode
    return ChromaVectorStore()


@pytest.fixture
def test_retrieval_service(test_vector_store):
    return RetrievalService(vector_store=test_vector_store)


@pytest.fixture
def test_reranker_service():
    return RerankerService()


@pytest.fixture
def test_crag_service():
    return CRAGService()


@pytest.fixture
def test_generation_service():
    return GenerationService()


def test_embedding_cache_workflow():
    """
    Verifies query normalization, hashing, local dictionary hits/misses,
    and cache setting capabilities.
    """
    cache = EmbeddingCache()
    query = "  Test   Query   Caching   "
    normalized = cache.normalize_query(query)
    
    # Assert whitespace collapsing and lowercase
    assert normalized == "test query caching"

    # Test cache set and get flow (in-memory mode)
    mock_vector = [0.25] * 1536
    cache.set(query, mock_vector)
    
    cached_val = cache.get(query)
    assert cached_val == mock_vector

    # Normalized keys should hit identical targets
    assert cache.get("test query caching") == mock_vector


def test_hyde_vector_averaging(test_hyde_service):
    """
    Validates that HyDE generates 3 hypothetical answers and averages their embeddings.
    """
    query = "What is the policy?"
    passages = test_hyde_service.generate_hypothetical_passages(query)
    assert len(passages) == 3
    
    # Compute averaged vector
    vector = test_hyde_service.get_hyde_embedding(query)
    assert len(vector) == 1536
    # Deterministic mock fallback value assertion
    # "Hypothetical answer variant alpha regarding: What is the policy?..."
    assert all(isinstance(v, float) for v in vector)


def test_dense_and_bm25_retrievals(test_vector_store, test_retrieval_service):
    """
    Verifies Dense vector retrieval, BM25 sparse search scoring, and Hybrid search logic.
    """
    # Seed vector store with dummy chunks
    chunks = [
        "The graduation criteria requires completing 120 credit hours.",
        "Students must maintain a minimum GPA of 2.0 to stay in good standing.",
        "Tuition payments are due by the end of the first week of classes."
    ]
    page_numbers = [1, 2, 3]
    embeddings = [[(sum(ord(c) for c in text) % 100) / 100.0] * 1536 for text in chunks]

    test_vector_store.add_documents(
        document_id="doc-crud-100",
        filename="handbook.pdf",
        chunks=chunks,
        page_numbers=page_numbers,
        embeddings=embeddings
    )

    # 1. Test Dense vector search
    query_vector = embeddings[0]
    dense_results = test_retrieval_service.dense_search(query_vector, limit=2)
    assert len(dense_results) <= 2
    assert dense_results[0]["metadata"]["filename"] == "handbook.pdf"

    # 2. Test BM25 Sparse Search
    sparse_results = test_retrieval_service.sparse_search(query="graduation criteria", limit=2)
    assert len(sparse_results) > 0
    # First match should contain graduation criteria words
    assert "graduation" in sparse_results[0]["text"].lower()

    # 3. Test Hybrid search blending using RRF (k=60)
    hybrid_results = test_retrieval_service.hybrid_search(
        query="graduation criteria",
        query_embedding=query_vector,
        limit=5,
        rrf_k=60
    )
    assert len(hybrid_results) > 0
    assert "rrf_score" in hybrid_results[0]
    assert hybrid_results[0]["rrf_score"] > 0.0


def test_cross_encoder_reranker(test_reranker_service):
    """
    Verifies Cross-Encoder BAAI/bge-reranker-base lexical/semantic reranking
    and correct selection of Top N candidates.
    """
    query = "graduation requirement"
    candidates = [
        {"text": "Tuition details and financial aid office guidelines.", "id": "1"},
        {"text": "Graduation requirement details: 120 credits total.", "id": "2"},
        {"text": "Student activity fees and campus transport details.", "id": "3"}
    ]
    
    reranked = test_reranker_service.rerank(query, candidates, top_n=2)
    assert len(reranked) == 2
    # The graduation text matches "graduation requirement" lexical parameters better
    assert "graduation" in reranked[0]["text"].lower()
    assert reranked[0]["rerank_score"] > reranked[1]["rerank_score"]


def test_sparse_search_reuses_cached_bm25_index(test_vector_store, test_retrieval_service):
    """
    Repeated sparse searches against the same chunk set should reuse the BM25 index
    instead of rebuilding it from scratch on every call.
    """
    chunks = [
        "The graduation criteria requires completing 120 credit hours.",
        "Students must maintain a minimum GPA of 2.0 to stay in good standing.",
    ]
    page_numbers = [1, 2]
    embeddings = [[(sum(ord(c) for c in text) % 100) / 100.0] * 1536 for text in chunks]

    test_vector_store.add_documents(
        document_id="doc-cache-100",
        filename="handbook.pdf",
        chunks=chunks,
        page_numbers=page_numbers,
        embeddings=embeddings,
    )

    with patch.object(test_vector_store, "get_all_chunks", wraps=test_vector_store.get_all_chunks) as mock_get_all_chunks:
        test_retrieval_service.sparse_search(query="graduation criteria", limit=2)
        test_retrieval_service.sparse_search(query="graduation criteria", limit=2)

    assert mock_get_all_chunks.call_count == 1


def test_crag_grading_and_tavily_fallback(test_crag_service):
    """
    Validates CRAG grading thresholds. Scores under 0.70 should trigger Tavily searches.
    """
    query = "unrelated prompt query"
    chunks = [{"text": "irrelevance details about something else", "rerank_score": 0.15}]

    # Grade is based on rerank max (0.15 < 0.70)
    confidence = test_crag_service.grade_context(query, chunks)
    assert confidence == 0.15

    # Run evaluation: should trigger web search and append mock Tavily context
    enriched, web_called = test_crag_service.evaluate_and_enrich(query, chunks)
    assert web_called is True
    assert len(enriched) == 2
    assert "tavily" in enriched[1]["text"].lower()


def test_self_rag_evaluator_loop(test_generation_service):
    """
    Checks Self-RAG groundedness/relevance grading outputs.
    """
    query = "graduation criteria"
    context = "<context id='1'>Graduation needs 120 credits.</context>"
    answer = "To graduate you must complete 120 credits."

    scores = test_generation_service.evaluate_self_rag(query, context, answer)
    assert scores["groundedness"] == 1.0
    assert scores["relevance"] == 1.0
    assert scores["completeness"] == 1.0


def test_full_langgraph_rag_execution():
    """
    Tests complete LangGraph state machine execution, including cache checks,
    HyDE vector averagings, hybrid searches, reranking, spotlighting, and Self-RAG loops.
    """
    graph = build_graph(db_path=":memory:")
    
    initial_state = {
        "user_id": "usr-rag-999",
        "query": "Is there a minimum GPA requirement?",
        "documents": [],
        "retrieved_chunks": [],
        "web_used": False,
        "spotlighted_context": "",
        "answer": "",
        "metadata": {}
    }

    config = {"configurable": {"thread_id": "rag-test-thread-uuid"}}

    # Invoke graph execution
    result = graph.invoke(initial_state, config=config)

    assert result["query"] == "Is there a minimum GPA requirement?"
    assert result["user_id"] == "usr-rag-999"
    # Merged answers from mock generation/tavily
    assert len(result["answer"]) > 0
    assert "minimum GPA" in result["answer"] or "GPA" in result["answer"]
    
    # Metadata assertions
    metadata = result["metadata"]
    assert "confidence" in metadata
    assert "sources" in metadata
    assert "page_numbers" in metadata
    assert metadata["self_rag_scores"]["groundedness"] >= 0.80
