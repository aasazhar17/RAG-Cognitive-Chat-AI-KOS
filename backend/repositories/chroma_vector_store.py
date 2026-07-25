import logging
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings as ChromaSettings
from backend.config.config import settings
from backend.repositories.base_vector_store import BaseVectorStore

logger = logging.getLogger(__name__)


class ChromaVectorStore(BaseVectorStore):
    """
    Concrete ChromaDB implementation of the BaseVectorStore.
    Connects to live HTTP server in production and staging, falling back
    to EphemeralClient (in-memory) during unit tests for isolated offline runs.
    """
    def __init__(self):
        self.client = None
        self.collection = None

        import sys
        if settings.APP_ENV == "test" or "pytest" in sys.modules:
            # Ephemeral client is in-memory and does not write to disk
            logger.info("Initializing in-memory Ephemeral ChromaDB client for testing.")
            self.client = chromadb.EphemeralClient()
        else:
            # Check if ChromaDB HTTP server is reachable within 0.5 seconds to prevent long hangs
            import socket
            is_reachable = False
            try:
                with socket.create_connection(
                    (settings.CHROMADB_HOST, int(settings.CHROMADB_PORT)),
                    timeout=0.5
                ):
                    is_reachable = True
            except Exception:
                is_reachable = False

            if is_reachable:
                try:
                    logger.info(f"Connecting to ChromaDB HttpClient at {settings.CHROMADB_HOST}:{settings.CHROMADB_PORT}")
                    self.client = chromadb.HttpClient(
                        host=settings.CHROMADB_HOST,
                        port=int(settings.CHROMADB_PORT),
                        settings=ChromaSettings(allow_reset=True)
                    )
                    self.client.heartbeat()
                except Exception as e:
                    logger.warning(
                        f"ChromaDB HTTP client connection failed. Falling back to local PersistentClient. Error: {e}"
                    )
                    import os
                    os.makedirs("./chroma_data", exist_ok=True)
                    self.client = chromadb.PersistentClient(path="./chroma_data")
            else:
                logger.info(
                    f"ChromaDB HTTP server not reachable at {settings.CHROMADB_HOST}:{settings.CHROMADB_PORT}. "
                    "Falling back to local PersistentClient immediately."
                )
                import os
                os.makedirs("./chroma_data", exist_ok=True)
                self.client = chromadb.PersistentClient(path="./chroma_data")

        # Get or create our knowledge base collection
        self.collection = self.client.get_or_create_collection(
            name=settings.CHROMADB_COLLECTION_NAME
        )
        logger.info(f"ChromaDB collection '{settings.CHROMADB_COLLECTION_NAME}' loaded successfully.")

    def add_documents(
        self,
        document_id: str,
        filename: str,
        chunks: List[str],
        page_numbers: List[int],
        embeddings: List[List[float]]
    ) -> None:
        """
        Batches and inserts text chunks, embeddings, and metadata parameters.
        """
        if not chunks:
            logger.warning(f"No chunks provided to insert for document: {document_id}")
            return

        # Prepare payload listings
        ids = [f"{document_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "document_id": document_id,
                "filename": filename,
                "page_number": page_numbers[i]
            }
            for i in range(len(chunks))
        ]

        try:
            logger.info(f"Writing {len(chunks)} chunks for document {document_id} into ChromaDB collection.")
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=chunks
            )
            logger.info("ChromaDB insert complete.")
        except Exception as e:
            logger.error(f"Failed to add documents to ChromaDB: {e}", exc_info=True)
            raise ValueError(f"ChromaDB insert error: {e}")

    def search(
        self,
        query_embedding: List[float],
        limit: int = 5,
        where_filter: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Resolves semantic query matching over embeddings.
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
                where=where_filter
            )

            formatted = []
            if results["ids"] and results["ids"][0]:
                for i in range(len(results["ids"][0])):
                    formatted.append({
                        "id": results["ids"][0][i],
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "distance": results["distances"][0][i] if results["distances"] else 0.0
                    })
            return formatted
        except Exception as e:
            logger.error(f"Semantic vector search failed: {e}", exc_info=True)
            raise ValueError(f"Vector search failed: {e}")

    def delete_document(self, document_id: str) -> None:
        """
        Removes all metadata and vector entries related to the document ID.
        """
        try:
            logger.info(f"Deleting vector documents for id: {document_id}")
            self.collection.delete(where={"document_id": document_id})
            logger.info(f"Successfully deleted ChromaDB entries for document {document_id}")
        except Exception as e:
            logger.error(f"Failed to delete ChromaDB elements for document {document_id}: {e}", exc_info=True)
            raise ValueError(f"Vector deletion failed: {e}")

    def get_all_chunks(self, document_id: str = None) -> List[Dict[str, Any]]:
        """
        Retrieves all text chunks and metadatas, optionally filtering by document ID.
        """
        try:
            where_filter = {"document_id": document_id} if document_id else None
            # Retrieve all document details from Chroma
            results = self.collection.get(where=where_filter)
            
            formatted = []
            if results["ids"]:
                for i in range(len(results["ids"])):
                    formatted.append({
                        "id": results["ids"][i],
                        "text": results["documents"][i],
                        "metadata": results["metadatas"][i]
                    })
            return formatted
        except Exception as e:
            logger.error(f"Failed to retrieve chunks from Chroma: {e}", exc_info=True)
            raise ValueError(f"Failed to fetch chunks: {e}")

    def health_check(self) -> bool:
        """
        Validates client heartbeat connection.
        """
        try:
            self.client.heartbeat()
            return True
        except Exception as e:
            logger.error(f"ChromaDB health validation failed: {e}")
            return False
