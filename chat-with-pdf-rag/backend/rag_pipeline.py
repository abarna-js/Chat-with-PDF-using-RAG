"""Retrieve relevant chunks and generate a document-grounded answer."""
from backend.llm_handler import generate_answer

def answer_question(question, retrieved, history=None):
    if not retrieved:
        return {"answer": "I could not find relevant information in the indexed PDF documents.", "sources": []}
    context_parts = []
    seen = set()
    sources = []
    for item in retrieved:
        tag = (item["source"], item["page"])
        if tag not in seen:
            sources.append({"source": item["source"], "page": item["page"]})
            seen.add(tag)
        context_parts.append(f"[Source: {item['source']}, page {item['page']}]\n{item['text']}")
    context = "\n\n".join(context_parts)
    answer = generate_answer(question, context, history)
    if not answer:
        excerpts = "\n\n".join(f"**{s['source']} — page {s['page']}**\n{next(x['text'] for x in retrieved if x['source']==s['source'] and x['page']==s['page'])[:700]}" for s in sources[:3])
        answer = "No OpenAI API key is configured, so here are the most relevant excerpts retrieved from your documents. Add OPENAI_API_KEY to `.env` to enable generated answers.\n\n" + excerpts
    return {"answer": answer, "sources": sources}
