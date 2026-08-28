import re
import unicodedata
from typing import List, Dict, Any


def normalize_devanagari(text: str) -> str:
    """
    Applies Unicode NFC normalization to Devanagari text and strips zero-width/control characters.
    """
    if not text:
        return ""
    
    # Apply NFC Unicode normalization as per assignment instructions
    norm = unicodedata.normalize("NFC", text)
    
    # Clean zero-width non-joiner, joiner, byte-order mark, and control characters
    norm = re.sub(r'[\u200b\u200c\u200d\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]', '', norm)
    
    return norm.strip()


def clean_extracted_text(text: str) -> str:
    """
    Cleans extraction artifacts without corrupting Hindi words or sentence boundaries.
    Preserves Devanagari danda (।) and paragraph structure.
    """
    norm = normalize_devanagari(text)
    
    # Fix broken title splits across newlines (e.g., 'अग्नि\n की उड़ान')
    norm = re.sub(r'अग्नि\s*\n\s*की\s*उड़ाान', 'अग्नि की उड़ान', norm)
    norm = re.sub(r'अग्नि\s*\n\s*की\s*उड़ान', 'अग्नि की उड़ान', norm)
    
    # Clean multiple spaces while preserving newlines
    lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in norm.splitlines()]
    cleaned = '\n'.join(lines)
    
    # Remove excessive blank lines (> 2 newlines)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    
    return cleaned


def format_citations(retrieved_chunks: List[Dict[str, Any]]) -> str:
    """
    Automatically formats source citations from chunk metadata.
    Does NOT hallucinate citations; uses exact page, section, chunk_id, and score.
    """
    if not retrieved_chunks:
        return "No sources available."

    formatted_sources = ["Sources:"]
    for idx, item in enumerate(retrieved_chunks, start=1):
        meta = item.get("metadata", {})
        page = meta.get("page", "N/A")
        section = meta.get("section", "N/A")
        chunk_id = meta.get("chunk_id", item.get("id", "N/A"))
        score = item.get("score", None)

        score_str = f"{score:.4f}" if isinstance(score, float) else "N/A"
        formatted_sources.append(
            f"[{idx}] page: {page} | section: \"{section}\" | chunk_id: {chunk_id} | score: {score_str}"
        )

    return "\n".join(formatted_sources)
