from rag.rag import get_chunks


def test_get_chunks():
    text = 'abcde'
    chunk_size = 1
    overlap = 0
    chunked_text = get_chunks(text,chunk_size,overlap)
    assert chunked_text == ['a','b','c','d','e']