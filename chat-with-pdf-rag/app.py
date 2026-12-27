"""Chat with PDF Using RAG - Streamlit entry point."""
import streamlit as st
from backend.pdf_processor import extract_pages
from backend.text_splitter import split_pages
from backend.embeddings import EmbeddingModel
from backend.vector_store import VectorStore
from backend.rag_pipeline import answer_question
from backend.llm_handler import get_llm_status

st.set_page_config(page_title="Chat with PDF using RAG", page_icon="📚", layout="wide")
st.title("📚 Chat with PDF Using RAG")
st.caption("Upload PDF documents and ask questions. Answers are grounded in the uploaded files.")

@st.cache_resource
def get_embedder():
    return EmbeddingModel()

@st.cache_resource
def get_store():
    return VectorStore()

with st.sidebar:
    st.header("📄 Your documents")
    uploads = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)
    process = st.button("Process PDFs", type="primary", use_container_width=True, disabled=not uploads)
    if st.button("Clear documents and chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.processed_files = []
        get_store().clear()
        st.success("Chat and indexed documents cleared.")
        st.rerun()
    st.divider()
    st.caption(get_llm_status())
    st.caption("Tip: Add OPENAI_API_KEY to your .env file for AI-generated answers. Without it, the app returns relevant excerpts from your PDFs.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if process and uploads:
    store = get_store()
    all_chunks = []
    progress = st.progress(0, text="Reading PDF documents...")
    for index, uploaded in enumerate(uploads):
        try:
            raw = uploaded.getvalue()
            if not raw:
                st.warning(f"{uploaded.name}: file is empty and was skipped.")
                continue
            pages = extract_pages(raw, uploaded.name)
            chunks = split_pages(pages)
            all_chunks.extend(chunks)
            progress.progress((index + 1) / len(uploads), text=f"Processed {uploaded.name}")
        except Exception as exc:
            st.error(f"Could not process {uploaded.name}: {exc}")
    if all_chunks:
        with st.spinner("Creating embeddings and updating the vector database..."):
            vectors = get_embedder().encode([c["text"] for c in all_chunks])
            store.add(all_chunks, vectors)
        st.session_state.processed_files = list(dict.fromkeys(st.session_state.processed_files + [u.name for u in uploads]))
        st.success(f"Indexed {len(all_chunks)} text chunks from your PDF upload(s).")
    else:
        st.warning("No readable text was found. Scanned PDFs may need OCR before upload.")

store = get_store()
if store.count() > 0:
    st.success(f"Ready to chat — {store.count()} text chunks indexed.")
else:
    st.info("Upload PDF documents in the sidebar, then select **Process PDFs** to begin.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources used"):
                for src in message["sources"]:
                    st.write(f"• {src['source']} — page {src['page']}")

question = st.chat_input("Ask a question about your uploaded PDF documents...", disabled=store.count() == 0)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents and preparing an answer..."):
            try:
                q_vector = get_embedder().encode([question])[0]
                retrieved = store.search(q_vector, top_k=5)
                history = st.session_state.messages[-7:-1]
                result = answer_question(question, retrieved, history)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Sources used"):
                        for src in result["sources"]:
                            st.write(f"• {src['source']} — page {src['page']}")
                st.session_state.messages.append({"role": "assistant", "content": result["answer"], "sources": result["sources"]})
            except Exception as exc:
                st.error(f"An error occurred while answering: {exc}")
