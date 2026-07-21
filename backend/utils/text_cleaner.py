import re
import unicodedata
import string

def clean_pdf_text(text: str) -> str:
    """
    Cleans raw text extracted from PDFs:
    - Normalizes unicode using NFKC composition.
    - Decodes/encodes into standard UTF-8 to drop corrupted characters.
    - Removes HTML elements and XML tag wrappers.
    - Filters out non-printable control codes.
    - Collapses duplicate whitespace.
    """
    if not text:
        return ""

    # 1. Normalise compatibility forms
    text = unicodedata.normalize("NFKC", text)

    # 2. Strict UTF-8 verification
    text = text.encode("utf-8", errors="ignore").decode("utf-8")

    # 3. Strip XML and HTML remnants
    text = re.sub(r"<[^>]*>", "", text)

    # 4. Strip non-printable / control codes (preserve tabs and newlines)
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\r\t ")

    # 5. Normalise spaces and newlines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


def remove_duplicate_sentences(text: str) -> str:
    """
    Splits text into sentences and filters out duplicates,
    preserving order. Ensures responses do not contain duplicate sentences.
    """
    if not text:
        return ""

    # Simple sentence boundaries splitter
    sentences = re.split(r"(?<=[.!?])\s+", text)
    
    seen = set()
    deduplicated = []
    
    for s in sentences:
        s_stripped = s.strip()
        if not s_stripped:
            continue
        
        # Norm key is lowercase without punctuation/whitespace
        norm_key = re.sub(r"[^\w]", "", s_stripped.lower())
        
        if norm_key not in seen:
            seen.add(norm_key)
            deduplicated.append(s_stripped)
            
    return " ".join(deduplicated)
