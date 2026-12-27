import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.text_splitter import split_pages
from backend.rag_pipeline import answer_question

def test_splitter_preserves_metadata():
    chunks = split_pages([{"text": "A" * 2000, "source": "sample.pdf", "page": 2}], chunk_size=500, overlap=50)
    assert len(chunks) > 1
    assert all(c["source"] == "sample.pdf" and c["page"] == 2 for c in chunks)

def test_no_retrieval_message():
    result = answer_question("question", [])
    assert "could not find" in result["answer"].lower()
    assert result["sources"] == []
