from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseVectorStore(ABC):
    """
    Abstract Base Class outlining the interface contract for vector database interactions.
    Decouples use cases from concrete ChromaDB clients.
    """
    @abstractmethod
    def add_documents(
        self,
        document_id: str,
        filename: str,
        chunks: List[str],
        page_numbers: List[int],
        embeddings: List[List[float]]
    ) -> None:
        """
        Inserts document chunks along with generated embeddings and metadata into vector store.
        """
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: List[float],
        limit: int = 5,
        where_filter: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Performs semantic vector search against stored chunks.
        Returns matched results containing text segments, similarity distances, and metadata.
        """
        pass

    @abstractmethod
    def delete_document(self, document_id: str) -> None:
        """
        Removes all vector chunks associated with the specified document ID.
        """
        pass

    @abstractmethod
    def get_all_chunks(self, document_id: str = None) -> List[Dict[str, Any]]:
        """
        Retrieves all text chunks and metadatas, optionally filtering by document ID.
        """
        pass

    @abstractmethod
    def health_check(self) -> bool:
        """
        Validates connection health to the vector database.
        """
        pass
