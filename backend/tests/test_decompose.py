from app.rag.nodes import decompose_to_sentences


def test_decompose_filters_short_fragments_and_normalizes_whitespace():
    text = "First sentence has enough words to matter.  Tiny.\nSecond sentence also has enough words to matter!"
    result = decompose_to_sentences(text)
    assert len(result) == 2
    assert result[0] == "First sentence has enough words to matter."
    assert result[1] == "Second sentence also has enough words to matter!"


def test_decompose_empty():
    assert decompose_to_sentences("   ") == []
