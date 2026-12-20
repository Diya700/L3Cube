from translation_pipeline.models import TranslationChunk
from translation_pipeline.reconstructor import reconstruct_document
from translation_pipeline.translation_orchestrator import translate_chunks
from translation_pipeline.translator import MockTranslator

def make_chunk(index, text, previous=None, following=None):
    return TranslationChunk(chunkId=f"chunk-{index}", documentId="doc-test", sectionId="section-1", paragraphId=f"paragraph-{index}", unitIndex=index, srcText=text, precedingContext=previous, followingContext=following)

def test_chunks_are_translated_in_order_and_reconstructed():
    chunks = [make_chunk(2, "Second central chunk", "First chunk", "Third chunk"), make_chunk(1, "First central chunk", None, "Second chunk")]
    results = translate_chunks(chunks, MockTranslator())
    assert [item.unit_index for item in results] == [1, 2]
    document = reconstruct_document(results)
    assert document.index("First central chunk") < document.index("Second central chunk")
    assert "Third chunk" not in document

def test_context_is_not_included_in_reconstructed_output():
    results = translate_chunks([make_chunk(1, "Translate only this", "Previous context", "Following context")], MockTranslator())
    document = reconstruct_document(results)
    assert "Translate only this" in document
    assert "Previous context" not in document
    assert "Following context" not in document

def test_duplicate_indices_are_rejected():
    results = translate_chunks([make_chunk(1, "First"), make_chunk(1, "Duplicate")], MockTranslator())
    try:
        reconstruct_document(results)
    except ValueError as exc:
        assert "Duplicate chunk unitIndex" in str(exc)
    else:
        raise AssertionError("Expected duplicate unitIndex to fail")
