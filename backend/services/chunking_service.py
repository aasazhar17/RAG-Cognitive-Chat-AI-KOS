import logging
import re
from typing import List
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document as LlamaDocument, BaseNode

from backend.utils.text_cleaner import clean_pdf_text, remove_duplicate_sentences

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
        Splits parsed LlamaIndex Document pages into chunks, filters low-quality content,
        and preserves metadata for downstream retrieval.
        """
        try:
            cleaned_docs = []
            for document in documents:
                text = getattr(document, "text", "") or ""
                cleaned_text = clean_pdf_text(text)
                cleaned_text = remove_duplicate_sentences(cleaned_text)
                if not cleaned_text:
                    continue

                try:
                    from copy import deepcopy
                    doc_copy = deepcopy(document)
                    doc_copy.text = cleaned_text
                    cleaned_docs.append(doc_copy)
                except Exception:
                    cleaned_docs.append(document)

            if not cleaned_docs:
                return []

            nodes = self.splitter.get_nodes_from_documents(cleaned_docs)
            filtered_nodes = []
            seen_texts = set()
            for node in nodes:
                text = getattr(node, "text", "") or ""
                cleaned_text = clean_pdf_text(text)
                cleaned_text = remove_duplicate_sentences(cleaned_text)
                if not cleaned_text:
                    continue
                if len(cleaned_text.split()) < 4:
                    continue
                normalized = re.sub(r"\s+", " ", cleaned_text.lower()).strip()
                if normalized in seen_texts:
                    continue
                seen_texts.add(normalized)
                node.text = cleaned_text
                filtered_nodes.append(node)

            logger.info(f"Split {len(cleaned_docs)} document pages into {len(filtered_nodes)} quality text chunks.")
            return filtered_nodes
        except Exception as e:
            logger.error(f"Error executing text splitting: {e}", exc_info=True)
            raise ValueError(f"Failed to chunk documents: {e}")
