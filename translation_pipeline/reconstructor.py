"""Reconstruct a complete translated document from ordered chunk results."""
from pathlib import Path
from typing import Iterable
from .translator import ChunkTranslation

def reconstruct_document(translations: Iterable[ChunkTranslation]) -> str:
    ordered = sorted(translations, key=lambda item: item.unit_index)
    if not ordered:
        raise ValueError("Cannot reconstruct a document with no translations")
    seen = set()
    for item in ordered:
        if item.unit_index in seen:
            raise ValueError(f"Duplicate chunk unitIndex: {item.unit_index}")
        seen.add(item.unit_index)
        if not item.translated_text.strip():
            raise ValueError(f"Chunk {item.chunk_id} has empty translated text")
    return "\n\n".join(item.translated_text.strip() for item in ordered) + "\n"

def save_document(translations: Iterable[ChunkTranslation], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(reconstruct_document(translations), encoding="utf-8")
    return path
