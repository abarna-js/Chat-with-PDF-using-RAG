"""Persistent ChromaDB vector store."""
import chromadb
import uuid

class VectorStore:
    def __init__(self, path="data/vector_db"):
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection("pdf_chunks", metadata={"hnsw:space": "cosine"})

    def add(self, chunks, vectors):
        if not chunks:
            return
        ids = [str(uuid.uuid4()) for _ in chunks]
        self.collection.add(
            ids=ids,
            documents=[c["text"] for c in chunks],
            embeddings=vectors.tolist(),
            metadatas=[{"source": c["source"], "page": int(c["page"])} for c in chunks],
        )

    def search(self, query_vector, top_k=5):
        if self.count() == 0:
            return []
        result = self.collection.query(query_embeddings=[query_vector.tolist()], n_results=min(top_k, self.count()))
        matches = []
        for text, metadata, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
            matches.append({"text": text, "source": metadata["source"], "page": metadata["page"], "distance": float(distance)})
        return matches

    def count(self):
        return self.collection.count()

    def clear(self):
        self.client.delete_collection("pdf_chunks")
        self.collection = self.client.get_or_create_collection("pdf_chunks", metadata={"hnsw:space": "cosine"})
