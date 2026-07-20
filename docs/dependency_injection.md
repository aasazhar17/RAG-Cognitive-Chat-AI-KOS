# Dependency Injection Strategy

This document details the Dependency Injection (DI) and Inversion of Control (IoC) strategy adopted for **AI-KOS**.

## Architectural Principles

1. **Dependency Inversion Principle (DIP)**: High-level modules (use cases/services) must not depend on low-level modules (database connections, vector clients, file systems). Both must depend on abstractions (interfaces).
2. **FastAPI Native Injection**: API routes call use cases/services that receive their dependencies through FastAPI's `Depends` system.
3. **Decoupled Infrastructure**: Concrete infrastructure adapters (ChromaDB Vector Repository, Upstash Redis Cache) are bound to abstract domains during request dependency resolution.

---

## DI Flow Design

```mermaid
graph TD
    api[FastAPI Routers] -->|Calls / Depends| deps[api/dependencies.py]
    deps -->|Constructs & Inject| service[services/orchestrator.py]
    deps -->|Constructs & Inject| repo[repositories/document_repository.py]
    
    subgraph Use Cases & Domain
        service
    end

    subgraph Interfaces
        repo_interface[repositories/base_repository.py - Interface]
        cache_interface[cache/base_cache.py - Interface]
    end

    subgraph Infrastructure
        db_impl[repositories/supabase_repository.py - Concrete]
        cache_impl[cache/redis_cache.py - Concrete]
    end

    service -->|Depends on Interface| repo_interface
    service -->|Depends on Interface| cache_interface
    db_impl -.->|Implements| repo_interface
    cache_impl -.->|Implements| cache_interface
    deps -.->|Instantiates and binds| db_impl
    deps -.->|Instantiates and binds| cache_impl
```

---

## Implementation Pattern Example

### 1. Abstract Boundary Interface (Domain/Repository Layer)
```python
from abc import ABC, abstractmethod
from typing import List
from backend.models.document import Document

class BaseDocumentRepository(ABC):
    @abstractmethod
    async def save(self, document: Document) -> Document:
        pass

    @abstractmethod
    async def get_by_id(self, doc_id: str) -> Document:
        pass
```

### 2. Concrete Implementation (Infrastructure Layer)
```python
from backend.repositories.base_repository import BaseDocumentRepository
from backend.models.document import Document
from supabase import Client

class SupabaseDocumentRepository(BaseDocumentRepository):
    def __init__(self, client: Client):
        self.client = client

    async def save(self, document: Document) -> Document:
        # Supabase specific storage logic
        ...
        return document

    async def get_by_id(self, doc_id: str) -> Document:
        # Supabase specific retrieval logic
        ...
```

### 3. Dependency Injection Provider (API Layer)
```python
# backend/api/dependencies.py
from fastapi import Depends
from supabase import Client, create_client
from backend.config.config import settings
from backend.repositories.base_repository import BaseDocumentRepository
from backend.repositories.supabase_repository import SupabaseDocumentRepository

# Singleton Supabase Client
def get_supabase_client() -> Client:
    return create_client(settings.SUPABASE_URL, settings.SUPABASE_ANON_KEY)

# Yield concrete implementation as the abstract interface
def get_document_repository(
    client: Client = Depends(get_supabase_client)
) -> BaseDocumentRepository:
    return SupabaseDocumentRepository(client=client)
```

### 4. Controller Injection (API Layer)
```python
# backend/api/endpoints/documents.py
from fastapi import APIRouter, Depends
from backend.repositories.base_repository import BaseDocumentRepository
from backend.api.dependencies import get_document_repository

router = APIRouter()

@router.get("/documents/{doc_id}")
async def fetch_document(
    doc_id: str,
    repo: BaseDocumentRepository = Depends(get_document_repository)
):
    # Route interacts strictly with repository abstract interface
    return await repo.get_by_id(doc_id)
```
