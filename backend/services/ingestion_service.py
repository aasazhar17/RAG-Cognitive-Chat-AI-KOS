import os
import logging
from typing import List
from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document as LlamaDocument

logger = logging.getLogger(__name__)


class IngestionService:
    """
    Service wrapping LlamaIndex readers to ingest and parse PDF files page-by-page.
    Extracts text contents and default layout metadata.
    """
    def __init__(self):
        pass

    def parse_pdf(self, file_path: str) -> List[LlamaDocument]:
        """
        Parses a PDF file from the local file system.
        Returns:
            List[LlamaDocument]: List of LlamaIndex Document instances (one per page).
        """
        if not os.path.exists(file_path):
            logger.error(f"Target PDF file not found at path: {file_path}")
            raise FileNotFoundError(f"File not found at path: {file_path}")

        try:
            logger.info(f"Loading document data using LlamaIndex SimpleDirectoryReader for: {file_path}")
            # SimpleDirectoryReader automatically detects file type and delegates to PDFReader
            reader = SimpleDirectoryReader(input_files=[file_path])
            documents = reader.load_data()
            
            if not documents:
                raise ValueError("Parsed document returned empty page listing.")
                
            logger.info(f"Successfully parsed PDF: {len(documents)} pages extracted.")
            return documents

        except Exception as e:
            logger.error(f"Failed to parse PDF document {file_path}. Error: {e}", exc_info=True)
            raise ValueError(f"Failed to parse PDF: {str(e)}")
