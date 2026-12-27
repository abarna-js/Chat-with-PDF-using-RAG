# Chat with PDF Using RAG

A Python + Streamlit application that lets users upload PDF files, retrieve relevant passages using semantic vector search, and ask questions about those documents.

## Features
- Upload one or multiple PDFs.
- Extract text page-by-page and retain page numbers.
- Split text into overlapping chunks.
- Generate embeddings with Sentence Transformers (`all-MiniLM-L6-v2`).
- Store and search vectors in persistent ChromaDB.
- Ask questions and retrieve the most relevant PDF sections.
- Optional OpenAI answer generation with document-only grounding.
- Display source filenames and page numbers.
- Keep recent chat context for follow-up questions.
- Clear the indexed documents and chat.
- Handle empty, unreadable, and password-protected PDFs with user-facing errors.

## Requirements
- Python 3.10 or newer
- Internet connection for installing packages and downloading the embedding model the first time
- Optional OpenAI API key for generated answers

## Installation

```bash
# 1. Open this project folder in a terminal
cd chat-with-pdf-rag

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Optional: configure the LLM API
# Windows PowerShell:
Copy-Item .env.example .env
# macOS/Linux:
cp .env.example .env
# Edit .env and set OPENAI_API_KEY to your own key.

# 5. Run the application
streamlit run app.py
```

Streamlit will print a local address (normally `http://localhost:8501`). Open it in your browser.

## How it works
1. The user uploads one or more PDF files.
2. `pdf_processor.py` extracts text from each page and preserves the page number.
3. `text_splitter.py` divides page text into overlapping chunks and keeps source metadata.
4. `embeddings.py` converts each chunk into a numerical vector.
5. `vector_store.py` stores vectors, text, filenames, and page numbers in ChromaDB.
6. The user's question is embedded using the same model.
7. ChromaDB retrieves the closest matching chunks.
8. `rag_pipeline.py` sends retrieved context to the LLM. If no API key is configured, it displays the retrieved excerpts instead.
9. The app displays the answer and source pages.

## Project structure

```text
chat-with-pdf-rag/
├── app.py
├── frontend/
│   └── style.css
├── backend/
│   ├── __init__.py
│   ├── pdf_processor.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── rag_pipeline.py
│   └── llm_handler.py
├── data/
│   ├── uploaded_pdfs/
│   └── vector_db/
├── tests/
│   └── test_core.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Testing
Run:

```bash
pytest -q
```

Manual test checklist:
- Upload a normal text-based PDF and ask for its main topic.
- Ask for a fact from a particular chapter.
- Ask a follow-up question that refers to the previous answer.
- Ask which page contains a conclusion and verify the cited page.
- Ask a question whose answer is not in the PDF; the app should not invent an answer when using the LLM.
- Upload two PDFs and ask a question that compares their contents.
- Try an empty, corrupted, or password-protected PDF.
- Clear the chat and indexed documents, then upload a new file.

## Limitations and notes
- Scanned/image-only PDFs may not contain extractable text. OCR is not included in this starter version; OCR can be added as an extension.
- The first run downloads the embedding model and may take time.
- OpenAI-generated answers require a valid API key and may incur API charges. Never share your key or commit `.env` to GitHub.
- Without an API key, semantic retrieval still works and the app shows matching excerpts instead of generated prose.
- The included local ChromaDB database persists between runs. Use **Clear documents and chat** to reset it.
