import re
import unicodedata
from typing import List, Dict, Any


def normalize_devanagari(text: str) -> str:
    """
    Applies Unicode NFC normalization to Devanagari text and removes extraction controls while preserving meaningful joiners.
    """
    if not text:
        return ""
    
    # Apply NFC Unicode normalization as per assignment instructions
    norm = unicodedata.normalize("NFC", text)
    
    # Preserve ZWNJ/ZWJ, which can affect Devanagari shaping.
    norm = re.sub(r'[\u200b\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]', '', norm)
    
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


def format_citations(retrieved_chunks: List[Dict[str, Any]], cited_indices=()) -> str:
    """List retrieved sources; label which source numbers the answer referenced."""
    if not retrieved_chunks:
        return "No sources available."
    formatted_sources = ["Retrieved sources (cosine similarity; not confidence):"]
    for idx, item in enumerate(retrieved_chunks, start=1):
        meta = item["metadata"]
        status = "referenced" if idx in cited_indices else "retrieved only"
        formatted_sources.append(
            f"[{idx}] page: {meta['page']} | section: {meta['section']} | "
            f"chunk_id: {meta['chunk_id']} | score: {item['score']:.4f} | {status}"
        )
    return "\n".join(formatted_sources)
