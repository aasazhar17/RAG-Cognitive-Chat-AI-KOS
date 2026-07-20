import logging
from typing import List
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document as LlamaDocument, BaseNode

logger = logging.getLogger(__name__)


class ChunkingService:
    """
    Service wrapping LlamaIndex SentenceSplitter to partition documents
    into logical, overlapping text chunks.
    """
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 80):
        self.splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        logger.info(f"ChunkingService initialized with chunk_size={chunk_size}, overlap={chunk_overlap}")

    def split_documents(self, documents: List[LlamaDocument]) -> List[BaseNode]:
        """
        Splits parsed LlamaIndex Document pages into chunks.
        """
        try:
            nodes = self.splitter.get_nodes_from_documents(documents)
            logger.info(f"Split {len(documents)} document pages into {len(nodes)} text chunks.")
            return nodes
        except Exception as e:
            logger.error(f"Error executing text splitting: {e}", exc_info=True)
            raise ValueError(f"Failed to chunk documents: {e}")
