"""Sequential, provider-independent translation orchestration."""
from typing import Iterable, List
from .models import TranslationChunk
from .translator import ChunkTranslation, ChunkTranslator

def translate_chunks(chunks: Iterable[TranslationChunk], translator: ChunkTranslator) -> List[ChunkTranslation]:
    """Translate chunks in unitIndex order, passing neighbour context separately."""
    ordered_chunks = sorted(chunks, key=lambda chunk: chunk.unitIndex)
    results: List[ChunkTranslation] = []
    for chunk in ordered_chunks:
        if not chunk.srcText or not chunk.srcText.strip():
            raise ValueError(f"Chunk {chunk.chunkId} has empty srcText")
        translated_text = translator.translate(
            source_text=chunk.srcText,
            preceding_context=chunk.precedingContext,
            following_context=chunk.followingContext,
        )
        if not isinstance(translated_text, str) or not translated_text.strip():
            raise ValueError(f"Translator returned empty output for chunk {chunk.chunkId}")
        chunk.status = "translated"
        results.append(ChunkTranslation(chunk.chunkId, chunk.unitIndex, chunk.srcText, translated_text.strip(), translator.model_name))
    return results
