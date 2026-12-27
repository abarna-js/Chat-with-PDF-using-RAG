"""Split extracted PDF text into overlapping chunks while preserving metadata."""

def split_pages(pages, chunk_size=900, overlap=150):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Use chunk_size > overlap >= 0.")
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append({"text": piece, "source": page["source"], "page": page["page"]})
            if end == len(text):
                break
            start = end - overlap
    return chunks
