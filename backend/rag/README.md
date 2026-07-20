# RAG Module

## Purpose
This module encapsulates all retrieval-augmented generation processes, including retrieval algorithms and response generation.

## Design
- Contains interfaces and implementations for:
  - Hybrid Retrieval (ChromaDB + BM25)
  - Query Expansion (HyDE)
  - Reciprocal Rank Fusion (RRF)
  - Cross-Encoder Re-ranking
  - Corrective RAG (CRAG) logic
  - Web Search Fallback (Tavily)
